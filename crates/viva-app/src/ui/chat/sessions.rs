//! Per-project multi-session persistence (`.viva/sessions/<id>.json`), resume preamble builder,
//! session switching / renaming / deletion, and searchable "All Sessions" drawer UI.

use anyhow::{Context as _, Result};
use gpui::{
    AppContext, ClickEvent, Context, Entity, Focusable, InteractiveElement, IntoElement,
    KeyDownEvent, MouseButton, ParentElement, SharedString, StatefulInteractiveElement, Styled,
    Window, div, prelude::FluentBuilder as _, px,
};
use gpui_component::input::{Input, InputEvent, InputState};
use rust_i18n::t;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::chat_composer::{ChatMessage, ChatMessageRole};
use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonSize, ButtonVariant, Icon, IconButton, IconName, IconSize,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::VivaWorkbench;

use super::changes::{
    ChangeCardEntry, ChangeKind, TimelineChangeHighlight, TimelineChangeRegion,
    TimelineChangeSummary,
};
use super::state::ComposerVariant;

/// Schema version for persisted per-project chat sessions.
pub const SAVED_SESSION_VERSION: u32 = 1;

/// Maximum Unicode character length for auto-derived session titles.
const MAX_DERIVED_TITLE_CHARS: usize = 28;
/// Default character budget for `<conversation_history>` fallback preambles on session switch.
pub const HISTORY_PREAMBLE_MAX_CHARS: usize = 6000;
/// Maximum height of the expandable searchable sessions list panel.
const SESSIONS_DRAWER_MAX_HEIGHT_PX: f32 = 280.0;

static SESSION_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

fn default_session_version() -> u32 {
    SAVED_SESSION_VERSION
}

/// Returns current UNIX epoch seconds (monotonic fallback `0` if clock precedes epoch).
pub fn now_epoch_sec() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Generates a unique local session identifier (`sess-<epoch>-<counter>`).
pub fn new_local_session_id() -> String {
    let epoch = now_epoch_sec();
    let seq = SESSION_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("sess-{epoch}-{seq}")
}

/// Lossless serde mirror for [`ChangeKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PersistedChangeKind {
    Added,
    Removed,
    Changed,
}

impl From<ChangeKind> for PersistedChangeKind {
    fn from(kind: ChangeKind) -> Self {
        match kind {
            ChangeKind::Added => Self::Added,
            ChangeKind::Removed => Self::Removed,
            ChangeKind::Changed => Self::Changed,
        }
    }
}

impl From<PersistedChangeKind> for ChangeKind {
    fn from(kind: PersistedChangeKind) -> Self {
        match kind {
            PersistedChangeKind::Added => Self::Added,
            PersistedChangeKind::Removed => Self::Removed,
            PersistedChangeKind::Changed => Self::Changed,
        }
    }
}

/// Lossless serde mirror for [`TimelineChangeRegion`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedChangeRegion {
    pub start_sec: f64,
    pub end_sec: f64,
    pub kind: PersistedChangeKind,
    #[serde(default)]
    pub track_id: Option<String>,
    #[serde(default)]
    pub clip_id: Option<String>,
}

impl From<&TimelineChangeRegion> for PersistedChangeRegion {
    fn from(region: &TimelineChangeRegion) -> Self {
        Self {
            start_sec: region.start_sec,
            end_sec: region.end_sec,
            kind: region.kind.into(),
            track_id: region.track_id.clone(),
            clip_id: region.clip_id.clone(),
        }
    }
}

impl From<PersistedChangeRegion> for TimelineChangeRegion {
    fn from(region: PersistedChangeRegion) -> Self {
        Self {
            start_sec: region.start_sec,
            end_sec: region.end_sec,
            kind: region.kind.into(),
            track_id: region.track_id,
            clip_id: region.clip_id,
        }
    }
}

/// Lossless serde mirror for [`TimelineChangeHighlight`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PersistedChangeHighlight {
    #[serde(default)]
    pub revision_id: Option<String>,
    #[serde(default)]
    pub regions: Vec<PersistedChangeRegion>,
}

impl From<&TimelineChangeHighlight> for PersistedChangeHighlight {
    fn from(hl: &TimelineChangeHighlight) -> Self {
        Self {
            revision_id: hl.revision_id.clone(),
            regions: hl.regions.iter().map(PersistedChangeRegion::from).collect(),
        }
    }
}

impl From<PersistedChangeHighlight> for TimelineChangeHighlight {
    fn from(hl: PersistedChangeHighlight) -> Self {
        Self {
            revision_id: hl.revision_id,
            regions: hl
                .regions
                .into_iter()
                .map(TimelineChangeRegion::from)
                .collect(),
        }
    }
}

/// Lossless serde mirror for [`TimelineChangeSummary`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PersistedChangeSummary {
    #[serde(default)]
    pub added_clips: usize,
    #[serde(default)]
    pub removed_clips: usize,
    #[serde(default)]
    pub modified_clips: usize,
    #[serde(default)]
    pub effects_added: usize,
    #[serde(default)]
    pub effects_removed: usize,
    #[serde(default)]
    pub effects_modified: usize,
    #[serde(default)]
    pub transitions_changed: usize,
    #[serde(default)]
    pub markers_changed: usize,
    #[serde(default)]
    pub captions_added: usize,
    #[serde(default)]
    pub duration_delta_sec: f64,
    #[serde(default)]
    pub regions: Vec<PersistedChangeRegion>,
}

impl From<&TimelineChangeSummary> for PersistedChangeSummary {
    fn from(summary: &TimelineChangeSummary) -> Self {
        Self {
            added_clips: summary.added_clips,
            removed_clips: summary.removed_clips,
            modified_clips: summary.modified_clips,
            effects_added: summary.effects_added,
            effects_removed: summary.effects_removed,
            effects_modified: summary.effects_modified,
            transitions_changed: summary.transitions_changed,
            markers_changed: summary.markers_changed,
            captions_added: summary.captions_added,
            duration_delta_sec: summary.duration_delta_sec,
            regions: summary
                .regions
                .iter()
                .map(PersistedChangeRegion::from)
                .collect(),
        }
    }
}

impl From<PersistedChangeSummary> for TimelineChangeSummary {
    fn from(summary: PersistedChangeSummary) -> Self {
        Self {
            added_clips: summary.added_clips,
            removed_clips: summary.removed_clips,
            modified_clips: summary.modified_clips,
            effects_added: summary.effects_added,
            effects_removed: summary.effects_removed,
            effects_modified: summary.effects_modified,
            transitions_changed: summary.transitions_changed,
            markers_changed: summary.markers_changed,
            captions_added: summary.captions_added,
            duration_delta_sec: summary.duration_delta_sec,
            regions: summary
                .regions
                .into_iter()
                .map(TimelineChangeRegion::from)
                .collect(),
        }
    }
}

/// Lossless serde mirror for [`ChangeCardEntry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedChangeCard {
    pub id: usize,
    pub anchor_msg_id: usize,
    #[serde(default)]
    pub pre_revision_id: Option<String>,
    #[serde(default)]
    pub post_revision_id: Option<String>,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub summary: PersistedChangeSummary,
    #[serde(default)]
    pub highlight: PersistedChangeHighlight,
    #[serde(default)]
    pub restored: bool,
}

impl From<&ChangeCardEntry> for PersistedChangeCard {
    fn from(entry: &ChangeCardEntry) -> Self {
        Self {
            id: entry.id,
            anchor_msg_id: entry.anchor_msg_id,
            pre_revision_id: entry.pre_revision_id.clone(),
            post_revision_id: entry.post_revision_id.clone(),
            title: entry.title.clone(),
            summary: PersistedChangeSummary::from(&entry.summary),
            highlight: PersistedChangeHighlight::from(&entry.highlight),
            restored: entry.restored,
        }
    }
}

impl PersistedChangeCard {
    pub fn into_entry(self) -> ChangeCardEntry {
        ChangeCardEntry {
            id: self.id,
            anchor_msg_id: self.anchor_msg_id,
            pre_revision_id: self.pre_revision_id,
            post_revision_id: self.post_revision_id,
            title: self.title,
            summary: TimelineChangeSummary::from(self.summary),
            highlight: TimelineChangeHighlight::from(self.highlight),
            restored: self.restored,
        }
    }
}

impl From<PersistedChangeCard> for ChangeCardEntry {
    fn from(card: PersistedChangeCard) -> Self {
        card.into_entry()
    }
}

/// Serializable queued follow-up prompt preserved alongside an interrupted turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedQueuedPrompt {
    pub full_prompt: String,
    pub display_prompt: String,
}

/// Checkpoint of an in-flight ACP turn persisted inside `.viva/sessions/<id>.json` so that if
/// Viva closes or crashes mid-turn, reopening the app detects the interrupted turn and resumes it
/// automatically without losing queued follow-ups or lossless steers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedInFlightTurn {
    pub full_prompt: String,
    pub display_prompt: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub injected_steers: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queued_followups: Vec<PersistedQueuedPrompt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_revision_id: Option<String>,
    #[serde(default)]
    pub started_at_epoch_sec: u64,
    #[serde(default)]
    pub auto_resume_count: u8,
}

/// Persisted chat session stored at `<project_root>/.viva/sessions/<session_id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedChatSession {
    #[serde(default = "default_session_version")]
    pub version: u32,
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub title_is_custom: bool,
    #[serde(default)]
    pub created_at_epoch_sec: u64,
    #[serde(default)]
    pub updated_at_epoch_sec: u64,
    #[serde(default)]
    pub agent_id: String,
    #[serde(default)]
    pub agent_display_name: String,
    #[serde(default)]
    pub acp_remote_session_id: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub change_cards: Vec<PersistedChangeCard>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_flight_turn: Option<PersistedInFlightTurn>,
}

impl SavedChatSession {
    /// Number of user and assistant turns in this session.
    pub fn conversation_message_count(&self) -> usize {
        self.messages
            .iter()
            .filter(|m| matches!(m.role, ChatMessageRole::User | ChatMessageRole::Assistant))
            .count()
    }

    /// Returns `true` when the session title or any message body matches `query` (case-insensitive).
    pub fn matches_query(&self, query: &str) -> bool {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return true;
        }
        if self.title.to_lowercase().contains(&q)
            || self.agent_display_name.to_lowercase().contains(&q)
        {
            return true;
        }
        self.messages
            .iter()
            .any(|m| m.body.to_lowercase().contains(&q))
    }
}

/// Directory containing saved per-project chat sessions (`<project_root>/.viva/sessions`).
pub fn sessions_dir(project_root: &Path) -> PathBuf {
    project_root.join(".viva").join("sessions")
}

/// Sanitizes an arbitrary session ID into a safe single-component filename stem.
pub fn sanitize_session_id(session_id: &str) -> String {
    let mut out = String::with_capacity(session_id.len());
    for ch in session_id.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "session".to_string()
    } else {
        trimmed.chars().take(96).collect()
    }
}

/// Resolves the JSON file path for a specific session ID inside `project_root`.
pub fn session_file_path(project_root: &Path, session_id: &str) -> PathBuf {
    sessions_dir(project_root).join(format!("{}.json", sanitize_session_id(session_id)))
}

/// Loads all valid saved sessions from `<project_root>/.viva/sessions`, sorted by
/// `updated_at_epoch_sec` descending. Corrupted or non-JSON files are ignored gracefully.
pub fn load_project_sessions(project_root: &Path) -> Vec<SavedChatSession> {
    let dir = sessions_dir(project_root);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };

    let mut sessions = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(mut parsed) = serde_json::from_str::<SavedChatSession>(&raw) else {
            continue;
        };
        for msg in &mut parsed.messages {
            msg.streaming = false;
        }
        sessions.push(parsed);
    }

    sort_sessions_desc(&mut sessions);
    sessions
}

fn sort_sessions_desc(sessions: &mut [SavedChatSession]) {
    sessions.sort_by(|a, b| {
        b.updated_at_epoch_sec
            .cmp(&a.updated_at_epoch_sec)
            .then_with(|| b.created_at_epoch_sec.cmp(&a.created_at_epoch_sec))
            .then_with(|| b.id.cmp(&a.id))
    });
}

/// Atomically persists `session` to `<project_root>/.viva/sessions/<sanitized_id>.json`
/// via a sibling `.json.tmp` write + `rename`.
pub fn save_project_session(project_root: &Path, session: &SavedChatSession) -> Result<()> {
    let dir = sessions_dir(project_root);
    std::fs::create_dir_all(&dir).with_context(|| {
        format!(
            "Failed to create Viva chat sessions directory {}",
            dir.display()
        )
    })?;

    let target = session_file_path(project_root, &session.id);
    let tmp_path = dir.join(format!("{}.json.tmp", sanitize_session_id(&session.id)));

    let mut json =
        serde_json::to_string_pretty(session).context("Failed to serialize saved chat session")?;
    json.push('\n');

    std::fs::write(&tmp_path, json.as_bytes()).with_context(|| {
        format!(
            "Failed to write temporary session file {}",
            tmp_path.display()
        )
    })?;
    std::fs::rename(&tmp_path, &target).with_context(|| {
        format!(
            "Failed to atomically move {} to {}",
            tmp_path.display(),
            target.display()
        )
    })?;
    Ok(())
}

/// Deletes a persisted session file from `<project_root>/.viva/sessions/`.
pub fn delete_project_session(project_root: &Path, session_id: &str) -> Result<()> {
    let target = session_file_path(project_root, session_id);
    match std::fs::remove_file(&target) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err).with_context(|| {
            format!(
                "Failed to delete saved chat session file {}",
                target.display()
            )
        }),
    }
}

fn is_leading_mention_token(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    lower.starts_with("@clip:")
        || lower.starts_with("@asset:")
        || lower.starts_with("@effect:")
        || lower.starts_with("@time:")
        || lower.starts_with("@doc:")
}

/// Derives a concise session title from the user's opening prompt:
/// strips leading `@clip:`/`@asset:`/`@effect:`/`@time:` tokens, collapses whitespace,
/// and truncates cleanly at 28 Unicode characters with `…`.
pub fn derive_session_title_from_prompt(prompt: &str) -> String {
    let tokens: Vec<&str> = prompt.split_whitespace().collect();
    let stripped: Vec<&str> = tokens
        .iter()
        .copied()
        .skip_while(|tok| is_leading_mention_token(tok))
        .collect();

    let collapsed = if stripped.is_empty() {
        tokens.join(" ")
    } else {
        stripped.join(" ")
    };

    let char_count = collapsed.chars().count();
    if char_count <= MAX_DERIVED_TITLE_CHARS {
        return collapsed;
    }

    let prefix: String = collapsed
        .chars()
        .take(MAX_DERIVED_TITLE_CHARS.saturating_sub(1))
        .collect();
    format!("{}…", prefix.trim_end())
}

/// Builds a compact `<conversation_history>...</conversation_history>` preamble from prior
/// `User` and `Assistant` messages capped at `max_chars` (preserving the newest turns).
/// Returns `None` when there are no prior User/Assistant messages.
pub fn build_history_preamble(messages: &[ChatMessage], max_chars: usize) -> Option<String> {
    if max_chars == 0 {
        return None;
    }

    let turns: Vec<String> = messages
        .iter()
        .filter_map(|m| {
            let role_label = match m.role {
                ChatMessageRole::User => "User",
                ChatMessageRole::Assistant => "Assistant",
                ChatMessageRole::System | ChatMessageRole::Tool | ChatMessageRole::Thought => {
                    return None;
                }
            };
            let body = m.body.trim();
            if body.is_empty() {
                return None;
            }
            Some(format!("{role_label}: {body}"))
        })
        .collect();

    if turns.is_empty() {
        return None;
    }

    const OPEN_TAG: &str = "<conversation_history>\n";
    const CLOSE_TAG: &str = "\n</conversation_history>";
    let wrapper_chars = OPEN_TAG.chars().count() + CLOSE_TAG.chars().count();
    let inner_budget = max_chars.saturating_sub(wrapper_chars);

    let mut selected_rev: Vec<String> = Vec::new();
    let mut used_chars = 0_usize;

    for turn in turns.iter().rev() {
        let sep_chars = usize::from(!selected_rev.is_empty()); // '\n'
        let turn_chars = turn.chars().count();
        if used_chars + sep_chars + turn_chars <= inner_budget {
            selected_rev.push(turn.clone());
            used_chars += sep_chars + turn_chars;
        } else if selected_rev.is_empty() && inner_budget > 0 {
            // Keep a cleanly truncated tail of the single newest turn when it alone exceeds budget.
            let keep = inner_budget.saturating_sub(1);
            let truncated: String = turn.chars().take(keep).collect();
            selected_rev.push(format!("{truncated}…"));
            break;
        } else {
            break;
        }
    }

    if selected_rev.is_empty() {
        if inner_budget == 0 {
            return Some(
                format!("{OPEN_TAG}{CLOSE_TAG}")
                    .chars()
                    .take(max_chars)
                    .collect(),
            );
        }
        return None;
    }

    selected_rev.reverse();
    Some(format!("{OPEN_TAG}{}{CLOSE_TAG}", selected_rev.join("\n")))
}

/// Formats a compact localized relative timestamp for a session row.
pub fn format_relative_time(epoch_sec: u64, now_sec: u64) -> String {
    let delta = now_sec.saturating_sub(epoch_sec);
    if delta < 60 {
        t!("chat.sessions.time_just_now").into_owned()
    } else if delta < 3600 {
        t!("chat.sessions.time_minutes_ago", count = delta / 60).into_owned()
    } else if delta < 86_400 {
        t!("chat.sessions.time_hours_ago", count = delta / 3600).into_owned()
    } else {
        t!("chat.sessions.time_days_ago", count = delta / 86_400).into_owned()
    }
}

impl VivaWorkbench {
    /// Lazily loads the persistent ACP agents registry (`agents.json`) on first run and loads
    /// saved per-project chat sessions whenever the active project root changes.
    pub(crate) fn ensure_chat_registry_and_sessions_loaded(&mut self) {
        if !self.chat_ui.agents_registry_initialized {
            self.reload_acp_agents_from_registry();
            self.chat_ui.agents_registry_initialized = true;
        }

        if self.chat_ui.loaded_project_root.as_deref() != Some(self.workspace.root.as_path()) {
            let root = self.workspace.root.clone();
            self.chat_ui.saved_sessions = load_project_sessions(&root);
            self.chat_ui.loaded_project_root = Some(root);

            let has_conv = self
                .chat
                .messages
                .iter()
                .any(|m| matches!(m.role, ChatMessageRole::User | ChatMessageRole::Assistant));
            if !has_conv {
                self.chat_ui.active_session_id = new_local_session_id();
                self.chat_ui.active_session_title.clear();
                self.chat_ui.active_session_title_is_custom = false;
                self.chat_ui.active_session_created_at = now_epoch_sec();
                self.chat_ui.needs_remote_resume = false;
            }
            self.chat_ui.open_tab_ids.clear();
        }
        self.chat_ui.ensure_active_tab_open();
    }

    /// Returns the display title for the active chat session (falling back to localized "New conversation").
    pub(crate) fn active_session_display_title(&self) -> String {
        if self.chat_ui.active_session_title.trim().is_empty() {
            t!("chat.sessions.untitled").into_owned()
        } else {
            self.chat_ui.active_session_title.clone()
        }
    }

    /// Returns the display title for any open session tab ID.
    pub(crate) fn session_tab_title(&self, session_id: &str) -> String {
        if self.chat_ui.active_session_id == session_id {
            return self.active_session_display_title();
        }
        if let Some(slot) = self.chat_ui.detached_sessions.get(session_id)
            && !slot.title.trim().is_empty()
        {
            return slot.title.clone();
        }
        self.chat_ui
            .saved_sessions
            .iter()
            .find(|s| s.id == session_id)
            .map(|s| s.title.clone())
            .filter(|t_str| !t_str.trim().is_empty())
            .unwrap_or_else(|| t!("chat.sessions.untitled").into_owned())
    }

    /// Persists a parked background [`super::state::DetachedSessionSlot`] to disk and refreshes
    /// `self.chat_ui.saved_sessions`.
    pub(crate) fn persist_detached_session_slot(&mut self, session_id: &str) {
        let Some(slot) = self.chat_ui.detached_sessions.get_mut(session_id) else {
            return;
        };
        let has_conversation = slot
            .chat
            .messages
            .iter()
            .any(|m| matches!(m.role, ChatMessageRole::User | ChatMessageRole::Assistant));
        if !has_conversation {
            return;
        }
        if !slot.title_is_custom
            && slot.title.trim().is_empty()
            && let Some(first_user) = slot
                .chat
                .messages
                .iter()
                .find(|m| m.role == ChatMessageRole::User)
        {
            let derived = derive_session_title_from_prompt(&first_user.body);
            if !derived.is_empty() {
                slot.title = derived;
            }
        }
        let title = if slot.title.trim().is_empty() {
            t!("chat.sessions.untitled").into_owned()
        } else {
            slot.title.clone()
        };
        let (agent_id, agent_display_name) = self
            .acp_agents
            .get(slot.selected_acp_idx)
            .map(|a| (a.id.clone(), a.display_name.clone()))
            .unwrap_or_default();
        let messages: Vec<ChatMessage> = slot
            .chat
            .messages
            .iter()
            .cloned()
            .map(|mut m| {
                m.streaming = false;
                m
            })
            .collect();
        let change_cards: Vec<PersistedChangeCard> = slot
            .change_cards
            .iter()
            .map(PersistedChangeCard::from)
            .collect();
        let in_flight_turn = if slot.acp_busy {
            if let Some(ref mut turn) = slot.active_in_flight_turn {
                turn.queued_followups = slot
                    .queued_prompts
                    .iter()
                    .map(|q| PersistedQueuedPrompt {
                        full_prompt: q.full_prompt.clone(),
                        display_prompt: q.display_prompt.clone(),
                    })
                    .collect();
            }
            slot.active_in_flight_turn.clone()
        } else {
            None
        };

        let saved = SavedChatSession {
            version: SAVED_SESSION_VERSION,
            id: slot.session_id.clone(),
            title,
            title_is_custom: slot.title_is_custom,
            created_at_epoch_sec: slot.created_at,
            updated_at_epoch_sec: now_epoch_sec(),
            agent_id,
            agent_display_name,
            acp_remote_session_id: slot.active_acp_session_id.clone(),
            messages,
            change_cards,
            in_flight_turn,
        };
        let _ = save_project_session(&self.workspace.root, &saved);

        if let Some(existing) = self
            .chat_ui
            .saved_sessions
            .iter_mut()
            .find(|s| s.id == saved.id)
        {
            *existing = saved;
        } else {
            self.chat_ui.saved_sessions.push(saved);
        }
        sort_sessions_desc(&mut self.chat_ui.saved_sessions);
    }

    /// Parks the currently active session into `chat_ui.detached_sessions` if it is running an
    /// ACP turn (`self.acp_busy`), moving its live `PersistentAcpBridge` and stream state into
    /// the background slot and giving the foreground tab a clean idle bridge.
    pub(crate) fn park_active_session_if_busy(&mut self) -> bool {
        if !self.acp_busy {
            return false;
        }
        self.persist_active_chat_session();
        let session_id = self.chat_ui.active_session_id.clone();
        let slot = super::state::DetachedSessionSlot {
            session_id: session_id.clone(),
            title: self.chat_ui.active_session_title.clone(),
            title_is_custom: self.chat_ui.active_session_title_is_custom,
            created_at: self.chat_ui.active_session_created_at,
            selected_acp_idx: self.selected_acp_idx,
            chat: std::mem::replace(
                &mut self.chat,
                crate::chat_composer::ChatComposerState::new(Vec::new()),
            ),
            change_cards: std::mem::take(&mut self.chat_ui.change_cards),
            active_highlight_card_id: self.chat_ui.active_highlight_card_id.take(),
            acp_bridge: std::mem::take(&mut self.acp_bridge),
            acp_busy: self.acp_busy,
            active_acp_session_id: self.active_acp_session_id.take(),
            active_cancel_handle: self.active_cancel_handle.take(),
            active_connect_abort: self.chat_ui.active_connect_abort.take(),
            acp_config_options: self.chat_ui.acp_config_options.clone(),
            active_steer_protocol: self.chat_ui.active_steer_protocol,
            pending_early_steers: std::mem::take(&mut self.chat_ui.pending_early_steers),
            queued_prompts: std::mem::take(&mut self.chat_ui.queued_prompts),
            pending_steer_cancel: std::mem::take(&mut self.chat_ui.pending_steer_cancel),
            pending_config_updates: std::mem::take(&mut self.chat_ui.pending_config_updates),
            pending_turn: self.chat_ui.pending_turn.take(),
            thinking_stage: std::mem::take(&mut self.chat_ui.thinking_stage),
            active_in_flight_turn: self.chat_ui.active_in_flight_turn.take(),
            last_stream_persist_at: self.chat_ui.last_stream_persist_at.take(),
            needs_remote_resume: self.chat_ui.needs_remote_resume,
        };
        self.acp_busy = false;
        self.chat_ui.clear_thread_ui();
        self.chat_ui.detached_sessions.insert(session_id, slot);
        true
    }

    /// Restores a parked background session slot into the foreground tab if present.
    pub(crate) fn unpark_detached_session(&mut self, session_id: &str) -> bool {
        let Some(slot) = self.chat_ui.detached_sessions.remove(session_id) else {
            return false;
        };
        self.chat_ui.unread_completed_sessions.remove(session_id);
        self.chat_ui.clear_thread_ui();
        self.chat = slot.chat;
        self.acp_bridge = slot.acp_bridge;
        self.acp_busy = slot.acp_busy;
        self.active_acp_session_id = slot.active_acp_session_id;
        self.active_cancel_handle = slot.active_cancel_handle;
        if slot.selected_acp_idx < self.acp_agents.len() {
            self.selected_acp_idx = slot.selected_acp_idx;
        }
        self.chat_ui.active_session_id = slot.session_id.clone();
        self.chat_ui.active_session_title = slot.title;
        self.chat_ui.active_session_title_is_custom = slot.title_is_custom;
        self.chat_ui.active_session_created_at = slot.created_at;
        self.chat_ui.set_change_cards(slot.change_cards);
        self.chat_ui.active_highlight_card_id = slot.active_highlight_card_id;
        self.chat_ui.active_connect_abort = slot.active_connect_abort;
        self.chat_ui.acp_config_options = slot.acp_config_options;
        self.chat_ui.active_steer_protocol = slot.active_steer_protocol;
        self.chat_ui.pending_early_steers = slot.pending_early_steers;
        self.chat_ui.queued_prompts = slot.queued_prompts;
        self.chat_ui.pending_steer_cancel = slot.pending_steer_cancel;
        self.chat_ui.pending_config_updates = slot.pending_config_updates;
        self.chat_ui.pending_turn = slot.pending_turn;
        self.chat_ui.thinking_stage = slot.thinking_stage;
        self.chat_ui.active_in_flight_turn = slot.active_in_flight_turn;
        self.chat_ui.last_stream_persist_at = slot.last_stream_persist_at;
        self.chat_ui.needs_remote_resume = slot.needs_remote_resume;
        self.chat_ui.show_session_list = false;
        self.chat_ui.renaming_session_id = None;
        self.chat_ui.open_session_tab(slot.session_id);
        self.chat_ui.pin_thread_to_bottom();
        true
    }

    /// Persists, cancels, and tears down all parked background sessions (called before switching
    /// to a different project workspace).
    pub(crate) fn shutdown_all_detached_sessions(&mut self) {
        let ids: Vec<String> = self.chat_ui.detached_sessions.keys().cloned().collect();
        for id in ids {
            self.persist_detached_session_slot(&id);
            if let Some(mut slot) = self.chat_ui.detached_sessions.remove(&id) {
                if let Some(abort) = slot.active_connect_abort.take() {
                    abort.abort();
                }
                if let Some(handle) = slot.active_cancel_handle.take() {
                    slot.acp_bridge.cancel_with_handle(handle);
                }
                drop(slot.acp_bridge.reset_session());
            }
        }
        self.chat_ui.unread_completed_sessions.clear();
    }

    /// Persists the active session to `<project_root>/.viva/sessions/<id>.json` when it contains
    /// at least one `User` or `Assistant` message, and refreshes `chat_ui.saved_sessions`.
    pub(crate) fn persist_active_chat_session(&mut self) {
        let has_conversation = self
            .chat
            .messages
            .iter()
            .any(|m| matches!(m.role, ChatMessageRole::User | ChatMessageRole::Assistant));
        if !has_conversation {
            return;
        }

        if !self.chat_ui.active_session_title_is_custom
            && self.chat_ui.active_session_title.trim().is_empty()
            && let Some(first_user) = self
                .chat
                .messages
                .iter()
                .find(|m| m.role == ChatMessageRole::User)
        {
            let derived = derive_session_title_from_prompt(&first_user.body);
            if !derived.is_empty() {
                self.chat_ui.active_session_title = derived;
            }
        }

        let title = self.active_session_display_title();
        let (agent_id, agent_display_name) = self
            .acp_agents
            .get(self.selected_acp_idx)
            .map(|a| (a.id.clone(), a.display_name.clone()))
            .unwrap_or_default();

        let messages: Vec<ChatMessage> = self
            .chat
            .messages
            .iter()
            .cloned()
            .map(|mut m| {
                m.streaming = false;
                m
            })
            .collect();

        let change_cards: Vec<PersistedChangeCard> = self
            .chat_ui
            .change_cards
            .iter()
            .map(PersistedChangeCard::from)
            .collect();

        let in_flight_turn = if self.acp_busy {
            if let Some(ref mut turn) = self.chat_ui.active_in_flight_turn {
                turn.queued_followups = self
                    .chat_ui
                    .queued_prompts
                    .iter()
                    .map(|q| PersistedQueuedPrompt {
                        full_prompt: q.full_prompt.clone(),
                        display_prompt: q.display_prompt.clone(),
                    })
                    .collect();
            }
            self.chat_ui.active_in_flight_turn.clone()
        } else {
            None
        };

        let saved = SavedChatSession {
            version: SAVED_SESSION_VERSION,
            id: self.chat_ui.active_session_id.clone(),
            title,
            title_is_custom: self.chat_ui.active_session_title_is_custom,
            created_at_epoch_sec: self.chat_ui.active_session_created_at,
            updated_at_epoch_sec: now_epoch_sec(),
            agent_id,
            agent_display_name,
            acp_remote_session_id: self.active_acp_session_id.clone(),
            messages,
            change_cards,
            in_flight_turn,
        };

        let _ = save_project_session(&self.workspace.root, &saved);

        if let Some(existing) = self
            .chat_ui
            .saved_sessions
            .iter_mut()
            .find(|s| s.id == saved.id)
        {
            *existing = saved;
        } else {
            self.chat_ui.saved_sessions.push(saved);
        }
        sort_sessions_desc(&mut self.chat_ui.saved_sessions);
    }

    /// Starts a fresh chat session in a new tab. If the current tab has an active turn running,
    /// parks it in `chat_ui.detached_sessions` so it continues executing in the background instead
    /// of cancelling it!
    pub fn start_new_chat_session(&mut self, window: Option<&mut Window>, cx: &mut Context<Self>) {
        self.ensure_chat_registry_and_sessions_loaded();
        let prev_id = self.chat_ui.active_session_id.clone();
        let prev_has_conv = self
            .chat
            .messages
            .iter()
            .any(|m| matches!(m.role, ChatMessageRole::User | ChatMessageRole::Assistant));
        let prev_is_custom = self.chat_ui.active_session_title_is_custom;
        let prev_was_busy = self.acp_busy;

        if self.acp_busy {
            self.park_active_session_if_busy();
        } else {
            self.persist_active_chat_session();
            if !prev_has_conv && !prev_is_custom {
                self.chat_ui.open_tab_ids.retain(|id| id != &prev_id);
            }
            if let Some(abort) = self.chat_ui.active_connect_abort.take() {
                abort.abort();
            }
            if let Some(handle) = self.active_cancel_handle.take() {
                self.acp_bridge.cancel_with_handle(handle);
            }
            drop(self.acp_bridge.reset_session());
            self.active_acp_session_id = None;
            self.acp_busy = false;
            self.chat.replace_messages(Vec::new());
            self.chat_ui.clear_thread_ui();
        }

        let next_id = new_local_session_id();
        self.chat_ui.active_session_id = next_id.clone();
        self.chat_ui.active_session_title.clear();
        self.chat_ui.active_session_title_is_custom = false;
        self.chat_ui.active_session_created_at = now_epoch_sec();
        self.chat_ui.needs_remote_resume = false;
        self.chat_ui.show_session_list = false;
        self.chat_ui.renaming_session_id = None;
        self.chat_ui.open_session_tab(next_id);

        if let Some(window) = window {
            self.ensure_composer_state(ComposerVariant::Compact, window, cx);
            if let Some(ref state) = self.chat_ui.composer_state {
                let fh = state.read(cx).focus_handle(cx);
                window.focus(&fh, cx);
            }
        }

        self.status_banner = if prev_was_busy {
            t!("chat.tabs.running_in_background").into_owned()
        } else {
            t!("chat.status.session_reset").into_owned()
        };
        self.persist_project_workbench_state(cx);
        self.warm_active_agent_config(cx);
        cx.notify();
    }

    /// Switches to an open tab by session ID, parking any running foreground turn in the
    /// background and restoring either a live parked slot, a saved session, or a clean draft tab.
    pub fn switch_to_chat_tab(&mut self, session_id: &str, cx: &mut Context<Self>) {
        self.ensure_chat_registry_and_sessions_loaded();
        self.chat_ui.unread_completed_sessions.remove(session_id);
        if self.chat_ui.active_session_id == session_id {
            self.chat_ui.show_session_list = false;
            self.chat_ui.renaming_session_id = None;
            self.chat_ui.ensure_active_tab_open();
            cx.notify();
            return;
        }
        if self.chat_ui.detached_sessions.contains_key(session_id) {
            if self.acp_busy {
                self.park_active_session_if_busy();
            } else {
                self.persist_active_chat_session();
                drop(self.acp_bridge.reset_session());
            }
            if self.unpark_detached_session(session_id) {
                let title = self.active_session_display_title();
                self.status_banner =
                    t!("chat.sessions.switched", title = title.as_str()).into_owned();
                self.persist_project_workbench_state(cx);
                cx.notify();
                return;
            }
        }
        if self
            .chat_ui
            .saved_sessions
            .iter()
            .any(|s| s.id == session_id)
        {
            self.switch_to_saved_session(session_id, cx);
            return;
        }

        if self.acp_busy {
            self.park_active_session_if_busy();
        } else {
            self.persist_active_chat_session();
            drop(self.acp_bridge.reset_session());
            self.chat.replace_messages(Vec::new());
            self.chat_ui.clear_thread_ui();
        }
        self.chat_ui.active_session_id = session_id.to_string();
        self.chat_ui.active_session_title.clear();
        self.chat_ui.active_session_title_is_custom = false;
        self.chat_ui.active_session_created_at = now_epoch_sec();
        self.active_acp_session_id = None;
        self.chat_ui.needs_remote_resume = false;
        self.chat_ui.show_session_list = false;
        self.chat_ui.renaming_session_id = None;
        self.chat_ui.open_session_tab(session_id.to_string());
        self.persist_project_workbench_state(cx);
        cx.notify();
    }

    /// Closes a tab in the horizontal multi-session tab strip without deleting the persisted
    /// session from History. If the closed tab is currently executing a turn, parks it so the
    /// turn finishes safely in the background and remains accessible from History.
    pub fn close_chat_session_tab(
        &mut self,
        session_id: &str,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        self.ensure_chat_registry_and_sessions_loaded();
        let was_active = self.chat_ui.active_session_id == session_id;
        self.chat_ui.unread_completed_sessions.remove(session_id);
        if was_active {
            if self.acp_busy {
                self.park_active_session_if_busy();
            } else {
                self.persist_active_chat_session();
            }
        }
        if self.chat_ui.renaming_session_id.as_deref() == Some(session_id) {
            self.chat_ui.renaming_session_id = None;
        }

        let next_tab = self.chat_ui.close_session_tab(session_id);
        if was_active {
            if let Some(next_id) = next_tab {
                self.switch_to_chat_tab(&next_id, cx);
            } else {
                self.start_new_chat_session(window, cx);
            }
        } else {
            self.persist_project_workbench_state(cx);
            cx.notify();
        }
    }

    /// Closes every open session tab except `keep_session_id` (activating `keep_session_id` if needed).
    pub fn close_other_chat_tabs(&mut self, keep_session_id: &str, cx: &mut Context<Self>) {
        self.ensure_chat_registry_and_sessions_loaded();
        let active_closed = self.chat_ui.active_session_id != keep_session_id;
        let closed = self.chat_ui.close_other_tabs(keep_session_id);
        for id in &closed {
            self.chat_ui.unread_completed_sessions.remove(id);
        }
        if active_closed {
            self.switch_to_chat_tab(keep_session_id, cx);
        } else {
            self.persist_project_workbench_state(cx);
            cx.notify();
        }
    }

    /// Closes all open tabs strictly to the right of `anchor_session_id`.
    pub fn close_chat_tabs_to_right(&mut self, anchor_session_id: &str, cx: &mut Context<Self>) {
        self.ensure_chat_registry_and_sessions_loaded();
        let closed = self.chat_ui.close_tabs_to_right(anchor_session_id);
        let active_was_closed = closed
            .iter()
            .any(|id| id == &self.chat_ui.active_session_id);
        for id in &closed {
            self.chat_ui.unread_completed_sessions.remove(id);
        }
        if active_was_closed {
            self.switch_to_chat_tab(anchor_session_id, cx);
        } else {
            self.persist_project_workbench_state(cx);
            cx.notify();
        }
    }

    /// Reorders `dragged_id` onto `target_id`'s slot in the horizontal tab strip.
    pub fn reorder_chat_session_tab(
        &mut self,
        dragged_id: &str,
        target_id: &str,
        cx: &mut Context<Self>,
    ) {
        if self.chat_ui.reorder_open_tab(dragged_id, target_id) {
            self.persist_project_workbench_state(cx);
            cx.notify();
        }
    }

    /// Cycles the active open chat tab forward (`delta > 0`) or backward (`delta < 0`).
    pub fn cycle_open_chat_tab(&mut self, delta: isize, cx: &mut Context<Self>) {
        self.ensure_chat_registry_and_sessions_loaded();
        if let Some(target_id) = self.chat_ui.cycle_tab_target(delta) {
            self.switch_to_chat_tab(&target_id, cx);
        }
    }

    /// Copies a session's conversation transcript (User + Assistant turns) as clean Markdown.
    pub fn copy_session_transcript(&mut self, session_id: &str, cx: &mut Context<Self>) {
        let messages: Vec<ChatMessage> = if self.chat_ui.active_session_id == session_id {
            self.chat.messages.clone()
        } else if let Some(slot) = self.chat_ui.detached_sessions.get(session_id) {
            slot.chat.messages.clone()
        } else if let Some(saved) = self
            .chat_ui
            .saved_sessions
            .iter()
            .find(|s| s.id == session_id)
        {
            saved.messages.clone()
        } else {
            Vec::new()
        };

        let sections: Vec<String> = messages
            .iter()
            .filter_map(|m| match m.role {
                ChatMessageRole::User if !m.body.trim().is_empty() => {
                    Some(format!("## {}\n\n{}", m.localized_header(), m.body.trim()))
                }
                ChatMessageRole::Assistant if !m.body.trim().is_empty() => {
                    Some(format!("## {}\n\n{}", m.localized_header(), m.body.trim()))
                }
                _ => None,
            })
            .collect();

        if sections.is_empty() {
            return;
        }
        let transcript = sections.join("\n\n---\n\n");
        cx.write_to_clipboard(gpui::ClipboardItem::new_string(transcript));
        self.push_toast(1, t!("chat.tabs.transcript_copied").into_owned());
        cx.notify();
    }

    /// Applies a persisted [`SavedChatSession`] onto the active chat thread, ChangeCards,
    /// selected agent, and interrupted-turn checkpoint without touching `self.doc`.
    pub(crate) fn apply_saved_session_to_active(&mut self, target: &SavedChatSession) {
        self.chat_ui.clear_thread_ui();
        self.chat.replace_messages(target.messages.clone());

        let mut cards: Vec<ChangeCardEntry> = target
            .change_cards
            .iter()
            .cloned()
            .map(PersistedChangeCard::into_entry)
            .collect();
        if let Ok(revs) = self.workspace.list_revisions()
            && !revs.is_empty()
        {
            let cursor = self
                .revision_cursor
                .unwrap_or(revs.len() - 1)
                .min(revs.len() - 1);
            crate::workbench::sync_change_cards_restored_for_cursor(&mut cards, &revs, cursor);
        }
        self.chat_ui.set_change_cards(cards);

        self.chat_ui.active_session_id = target.id.clone();
        self.chat_ui.active_session_title = target.title.clone();
        self.chat_ui.active_session_title_is_custom = target.title_is_custom;
        self.chat_ui.active_session_created_at = target.created_at_epoch_sec;
        self.active_acp_session_id = target.acp_remote_session_id.clone();
        self.chat_ui.needs_remote_resume = true;
        self.chat_ui.show_session_list = false;
        self.chat_ui.renaming_session_id = None;
        self.chat_ui.open_session_tab(target.id.clone());

        if !target.agent_id.is_empty()
            && let Some(idx) = self.acp_agents.iter().position(|a| a.id == target.agent_id)
        {
            if self.selected_acp_idx != idx {
                self.chat_ui.acp_config_options.clear();
                self.chat_ui.active_steer_protocol = viva_acp::AcpSteerProtocol::None;
                self.chat_ui.pending_config_updates.clear();
            }
            self.selected_acp_idx = idx;
        }

        self.chat_ui.active_in_flight_turn = target.in_flight_turn.clone();
        self.chat_ui.pin_thread_to_bottom();
    }

    /// Switches the chat panel to a previously saved session without ever auto-rewinding `self.doc`.
    /// If the foreground tab is currently running an ACP turn, parks it in `detached_sessions` so
    /// switching never blocks.
    pub(crate) fn switch_to_saved_session(&mut self, session_id: &str, cx: &mut Context<Self>) {
        self.ensure_chat_registry_and_sessions_loaded();
        self.chat_ui.unread_completed_sessions.remove(session_id);
        if self.chat_ui.active_session_id == session_id {
            self.chat_ui.show_session_list = false;
            self.chat_ui.renaming_session_id = None;
            self.chat_ui.ensure_active_tab_open();
            cx.notify();
            return;
        }

        if self.acp_busy {
            self.park_active_session_if_busy();
        } else {
            self.persist_active_chat_session();
            drop(self.acp_bridge.reset_session());
        }

        if self.unpark_detached_session(session_id) {
            let title = self.active_session_display_title();
            self.status_banner = t!("chat.sessions.switched", title = title.as_str()).into_owned();
            self.persist_project_workbench_state(cx);
            cx.notify();
            return;
        }

        let Some(target) = self
            .chat_ui
            .saved_sessions
            .iter()
            .find(|s| s.id == session_id)
            .cloned()
        else {
            return;
        };

        self.apply_saved_session_to_active(&target);
        self.status_banner =
            t!("chat.sessions.switched", title = target.title.as_str()).into_owned();
        self.persist_project_workbench_state(cx);
        if !self.maybe_auto_resume_interrupted_turn(cx) {
            self.warm_active_agent_config(cx);
        }
        cx.notify();
    }

    /// Renames a saved or active chat session and persists the updated title immediately.
    pub(crate) fn rename_chat_session(
        &mut self,
        session_id: &str,
        new_title: String,
        cx: &mut Context<Self>,
    ) {
        let trimmed = new_title.trim().to_string();
        self.chat_ui.renaming_session_id = None;
        if trimmed.is_empty() {
            cx.notify();
            return;
        }

        if self.chat_ui.active_session_id == session_id {
            self.chat_ui.active_session_title = trimmed.clone();
            self.chat_ui.active_session_title_is_custom = true;
            self.persist_active_chat_session();
        } else if let Some(slot) = self.chat_ui.detached_sessions.get_mut(session_id) {
            slot.title = trimmed.clone();
            slot.title_is_custom = true;
            self.persist_detached_session_slot(session_id);
        } else if let Some(entry) = self
            .chat_ui
            .saved_sessions
            .iter_mut()
            .find(|s| s.id == session_id)
        {
            entry.title = trimmed.clone();
            entry.title_is_custom = true;
            entry.updated_at_epoch_sec = now_epoch_sec();
            let snapshot = entry.clone();
            let _ = save_project_session(&self.workspace.root, &snapshot);
            sort_sessions_desc(&mut self.chat_ui.saved_sessions);
        }

        self.status_banner = t!("chat.sessions.renamed", title = trimmed.as_str()).into_owned();
        cx.notify();
    }

    /// Deletes a persisted session from disk and updates in-memory state and open tabs.
    pub(crate) fn delete_saved_chat_session(&mut self, session_id: &str, cx: &mut Context<Self>) {
        let _ = delete_project_session(&self.workspace.root, session_id);
        self.chat_ui.saved_sessions.retain(|s| s.id != session_id);
        self.chat_ui.unread_completed_sessions.remove(session_id);
        if let Some(mut slot) = self.chat_ui.detached_sessions.remove(session_id) {
            if let Some(abort) = slot.active_connect_abort.take() {
                abort.abort();
            }
            if let Some(handle) = slot.active_cancel_handle.take() {
                slot.acp_bridge.cancel_with_handle(handle);
            }
            drop(slot.acp_bridge.reset_session());
        }
        if self.chat_ui.renaming_session_id.as_deref() == Some(session_id) {
            self.chat_ui.renaming_session_id = None;
        }

        let was_active = self.chat_ui.active_session_id == session_id;
        let next_tab = self.chat_ui.close_session_tab(session_id);

        if was_active {
            if let Some(handle) = self.active_cancel_handle.take() {
                self.acp_bridge.cancel_with_handle(handle);
            }
            drop(self.acp_bridge.reset_session());
            self.active_acp_session_id = None;
            self.acp_busy = false;
            self.chat.replace_messages(Vec::new());
            self.chat_ui.clear_thread_ui();
            if let Some(next_id) = next_tab.filter(|id| id != session_id) {
                self.chat_ui.active_session_id = String::new();
                self.switch_to_chat_tab(&next_id, cx);
            } else {
                self.chat_ui.active_session_id = new_local_session_id();
                self.chat_ui.active_session_title.clear();
                self.chat_ui.active_session_title_is_custom = false;
                self.chat_ui.active_session_created_at = now_epoch_sec();
                self.chat_ui.needs_remote_resume = false;
                self.chat_ui.ensure_active_tab_open();
            }
        }

        self.status_banner = t!("chat.sessions.deleted").into_owned();
        self.persist_project_workbench_state(cx);
        cx.notify();
    }

    pub(crate) fn begin_inline_rename_session(
        &mut self,
        session_id: String,
        current_title: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let input = self.ensure_session_rename_input(window, cx);
        input.update(cx, |s, cx| {
            s.set_value(current_title, window, cx);
        });
        let fh = input.read(cx).focus_handle(cx);
        window.focus(&fh, cx);
        self.chat_ui.renaming_session_id = Some(session_id);
        cx.notify();
    }

    pub(crate) fn commit_inline_rename_session(&mut self, cx: &mut Context<Self>) {
        let Some(session_id) = self.chat_ui.renaming_session_id.clone() else {
            return;
        };
        let next_title = self
            .chat_ui
            .rename_input
            .as_ref()
            .map(|s| s.read(cx).value().to_string())
            .unwrap_or_default();
        self.rename_chat_session(&session_id, next_title, cx);
    }

    pub(crate) fn cancel_inline_rename_session(&mut self, cx: &mut Context<Self>) {
        self.chat_ui.renaming_session_id = None;
        cx.notify();
    }

    pub(crate) fn ensure_session_rename_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<InputState> {
        if let Some(existing) = self.chat_ui.rename_input.clone() {
            return existing;
        }
        let placeholder = t!("chat.sessions.rename_placeholder").into_owned();
        let input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
        let sub = cx.subscribe(&input, |this, _state, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::PressEnter { .. }) {
                this.commit_inline_rename_session(cx);
            }
        });
        self.chat_ui.rename_input = Some(input.clone());
        self.chat_ui.rename_sub = Some(sub);
        input
    }

    fn ensure_session_search_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<InputState> {
        if let Some(existing) = self.chat_ui.session_search_input.clone() {
            return existing;
        }
        let placeholder = t!("chat.sessions.search_placeholder").into_owned();
        let input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
        let sub = cx.subscribe(&input, |this, state, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                this.chat_ui.session_search_query = state.read(cx).value().to_string();
                cx.notify();
            }
        });
        self.chat_ui.session_search_input = Some(input.clone());
        self.chat_ui.session_search_sub = Some(sub);
        input
    }

    /// Renders the inline rename input box (used both in the chat header and inside session rows).
    pub(crate) fn render_inline_rename_box(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let theme = cx.viva_theme().clone();
        let input = self.ensure_session_rename_input(window, cx);
        div()
            .id("chat-session-rename-box")
            .flex_1()
            .min_w_0()
            .flex()
            .items_center()
            .gap(theme.spacing.xs)
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, _, cx| {
                if ev.keystroke.key.as_str() == "escape" {
                    this.cancel_inline_rename_session(cx);
                }
                cx.stop_propagation();
            }))
            .child(div().flex_1().min_w_0().child(Input::new(&input)))
            .child(
                IconButton::new("chat-session-rename-ok", IconName::Check)
                    .sm()
                    .tooltip(t!("common.action.save").into_owned())
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.commit_inline_rename_session(cx);
                        cx.stop_propagation();
                    })),
            )
            .child(
                IconButton::new("chat-session-rename-cancel", IconName::Close)
                    .sm()
                    .tooltip(t!("common.action.cancel").into_owned())
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.cancel_inline_rename_session(cx);
                        cx.stop_propagation();
                    })),
            )
    }

    /// Renders the searchable "All Sessions" drawer mounted at the top of the chat column.
    pub(crate) fn render_sessions_list_panel(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let search_input = self.ensure_session_search_input(window, cx);
        let query = self.chat_ui.session_search_query.clone();
        let active_id = self.chat_ui.active_session_id.clone();
        let renaming_id = self.chat_ui.renaming_session_id.clone();
        let total_count = self.chat_ui.saved_sessions.len();
        let filtered: Vec<SavedChatSession> = self
            .chat_ui
            .saved_sessions
            .iter()
            .filter(|s| s.matches_query(&query))
            .cloned()
            .collect();
        let now_sec = now_epoch_sec();

        let mut list = div()
            .id("chat-sessions-scroll")
            .track_scroll(&self.chat_ui.session_list_scroll)
            .flex()
            .flex_col()
            .gap(theme.spacing.xs)
            .max_h(px(SESSIONS_DRAWER_MAX_HEIGHT_PX))
            .overflow_y_scroll();

        if filtered.is_empty() {
            let empty_text = if total_count == 0 {
                t!("chat.sessions.empty_list").into_owned()
            } else {
                t!("chat.sessions.no_matches").into_owned()
            };
            list = list.child(
                div()
                    .px(theme.spacing.sm)
                    .py(theme.spacing.md)
                    .text_size(theme.typography.label)
                    .text_color(theme.colors.text.tertiary)
                    .child(SharedString::from(empty_text)),
            );
        } else {
            for sess in filtered {
                let is_active = sess.id == active_id;
                let is_renaming = renaming_id.as_deref() == Some(sess.id.as_str());
                let row = if is_renaming {
                    self.render_session_renaming_row(&sess, &theme, window, cx)
                        .into_any_element()
                } else {
                    self.render_session_row(&sess, is_active, now_sec, &theme, cx)
                        .into_any_element()
                };
                list = list.child(row);
            }
        }

        div()
            .id("chat-sessions-drawer")
            .flex_shrink_0()
            .flex()
            .flex_col()
            .gap(theme.spacing.sm)
            .px(theme.spacing.md)
            .py(theme.spacing.sm)
            .bg(theme.colors.bg.elevated)
            .border_b_1()
            .border_color(theme.colors.border.strong)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(theme.spacing.xs)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(
                                Icon::new(IconName::MessageSquare)
                                    .size(IconSize::Sm)
                                    .color(theme.colors.accent_text),
                            )
                            .child(
                                div()
                                    .text_size(theme.typography.label)
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(theme.colors.text.primary)
                                    .child(t!("chat.sessions.all_sessions").into_owned()),
                            )
                            .when(total_count > 0, |row| {
                                row.child(
                                    Badge::new(SharedString::from(total_count.to_string()))
                                        .variant(BadgeVariant::Neutral),
                                )
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(
                                Button::new("chat-sessions-new-btn")
                                    .label(t!("chat.sessions.new_session").into_owned())
                                    .icon(IconName::Plus)
                                    .variant(ButtonVariant::Secondary)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                        this.start_new_chat_session(Some(window), cx);
                                    })),
                            )
                            .child(
                                IconButton::new("chat-sessions-close-btn", IconName::Close)
                                    .sm()
                                    .tooltip(t!("common.action.close").into_owned())
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.chat_ui.show_session_list = false;
                                        this.chat_ui.renaming_session_id = None;
                                        cx.notify();
                                    })),
                            ),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .on_key_down(|ev: &KeyDownEvent, _, cx| {
                        let mods = ev.keystroke.modifiers;
                        if !(mods.platform && matches!(ev.keystroke.key.as_str(), "k" | "q")) {
                            cx.stop_propagation();
                        }
                    })
                    .child(
                        Input::new(&search_input)
                            .prefix(
                                Icon::new(IconName::Search)
                                    .size(IconSize::Sm)
                                    .color(theme.colors.text.tertiary)
                                    .into_gpui_icon(&theme),
                            )
                            .cleanable(true),
                    ),
            )
            .child(list)
    }

    fn render_session_renaming_row(
        &mut self,
        sess: &SavedChatSession,
        theme: &VivaTheme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id(SharedString::from(format!("chat-sess-rename-{}", sess.id)))
            .px(theme.spacing.sm)
            .py(theme.spacing.xs)
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.selected)
            .border_1()
            .border_color(theme.colors.border.focus)
            .child(self.render_inline_rename_box(window, cx))
    }

    fn render_session_row(
        &self,
        sess: &SavedChatSession,
        is_active: bool,
        now_sec: u64,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let sess_id_switch = sess.id.clone();
        let sess_id_rename = sess.id.clone();
        let sess_title_rename = sess.title.clone();
        let sess_id_delete = sess.id.clone();

        let msg_count = sess.conversation_message_count();
        let msg_label = if msg_count == 1 {
            t!("chat.sessions.msg_count_one", count = msg_count).into_owned()
        } else {
            t!("chat.sessions.msg_count_other", count = msg_count).into_owned()
        };
        let edit_count = sess.change_cards.len();
        let edit_label = if edit_count == 1 {
            t!("chat.sessions.edit_count_one", count = edit_count).into_owned()
        } else {
            t!("chat.sessions.edit_count_other", count = edit_count).into_owned()
        };
        let is_running = self.chat_ui.is_session_busy(&sess.id, self.acp_busy);
        let rel_time = format_relative_time(sess.updated_at_epoch_sec, now_sec);

        div()
            .id(SharedString::from(format!("chat-sess-row-{}", sess.id)))
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.sm)
            .px(theme.spacing.sm)
            .py(theme.spacing.xs)
            .rounded(theme.radii.md)
            .cursor_pointer()
            .bg(if is_active {
                theme.colors.bg.selected
            } else {
                theme.colors.bg.panel
            })
            .border_1()
            .border_color(if is_active {
                theme.colors.border.focus
            } else {
                theme.colors.border.subtle
            })
            .hover(|s| s.bg(theme.colors.bg.hover))
            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                this.switch_to_saved_session(&sess_id_switch, cx);
            }))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .min_w_0()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .text_size(theme.typography.label)
                                    .font_weight(if is_active {
                                        gpui::FontWeight::SEMIBOLD
                                    } else {
                                        gpui::FontWeight::MEDIUM
                                    })
                                    .text_color(theme.colors.text.primary)
                                    .child(SharedString::from(sess.title.clone())),
                            )
                            .when(is_running, |row| {
                                row.child(
                                    Badge::new(t!("chat.tabs.running_badge").into_owned())
                                        .variant(BadgeVariant::Accent),
                                )
                            })
                            .when(edit_count > 0, |row| {
                                row.child(
                                    Badge::new(SharedString::from(edit_label.clone()))
                                        .variant(BadgeVariant::Accent),
                                )
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .when(!sess.agent_display_name.is_empty(), |row| {
                                row.child(
                                    Badge::new(SharedString::from(sess.agent_display_name.clone()))
                                        .variant(BadgeVariant::Neutral),
                                )
                            })
                            .child(
                                div()
                                    .text_size(theme.typography.caption)
                                    .text_color(theme.colors.text.tertiary)
                                    .child(SharedString::from(msg_label)),
                            )
                            .child(
                                div()
                                    .text_size(theme.typography.caption)
                                    .text_color(theme.colors.text.tertiary)
                                    .child(SharedString::from(rel_time)),
                            ),
                    ),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        IconButton::new(
                            SharedString::from(format!("chat-sess-edit-{}", sess.id)),
                            IconName::Pencil,
                        )
                        .sm()
                        .tooltip(t!("chat.sessions.rename_tooltip").into_owned())
                        .on_click(cx.listener(
                            move |this, _: &ClickEvent, window, cx| {
                                cx.stop_propagation();
                                this.begin_inline_rename_session(
                                    sess_id_rename.clone(),
                                    sess_title_rename.clone(),
                                    window,
                                    cx,
                                );
                            },
                        )),
                    )
                    .child(
                        IconButton::new(
                            SharedString::from(format!("chat-sess-del-{}", sess.id)),
                            IconName::Trash,
                        )
                        .sm()
                        .tooltip(t!("chat.sessions.delete_tooltip").into_owned())
                        .on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                cx.stop_propagation();
                                this.delete_saved_chat_session(&sess_id_delete, cx);
                            },
                        )),
                    ),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_composer::ChatMessageMeta;

    static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);

    fn temp_project_root(tag: &str) -> PathBuf {
        let seq = NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "viva-chat-sessions-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp project dir");
        dir
    }

    fn make_msg(id: usize, role: ChatMessageRole, body: &str) -> ChatMessage {
        ChatMessage {
            id,
            role,
            header: String::new(),
            body: body.to_string(),
            streaming: false,
            meta: ChatMessageMeta::None,
        }
    }

    fn make_sample_session(id: &str, title: &str, updated_at: u64) -> SavedChatSession {
        let summary = TimelineChangeSummary {
            added_clips: 1,
            effects_added: 2,
            regions: vec![TimelineChangeRegion {
                start_sec: 1.5,
                end_sec: 4.0,
                kind: ChangeKind::Added,
                track_id: Some("video-1".into()),
                clip_id: Some("clip-1".into()),
            }],
            ..Default::default()
        };
        let highlight = summary.to_highlight(Some("rev-2".into()));
        let card = ChangeCardEntry {
            id: 1,
            anchor_msg_id: 2,
            pre_revision_id: Some("rev-1".into()),
            post_revision_id: Some("rev-2".into()),
            title: title.to_string(),
            summary,
            highlight,
            restored: false,
        };

        SavedChatSession {
            version: SAVED_SESSION_VERSION,
            id: id.to_string(),
            title: title.to_string(),
            title_is_custom: false,
            created_at_epoch_sec: updated_at.saturating_sub(10),
            updated_at_epoch_sec: updated_at,
            agent_id: "codex".to_string(),
            agent_display_name: "Codex CLI".to_string(),
            acp_remote_session_id: Some("remote-sess-99".to_string()),
            messages: vec![
                make_msg(1, ChatMessageRole::User, "Trim pauses"),
                make_msg(2, ChatMessageRole::Assistant, "Trimmed 3 pauses."),
            ],
            change_cards: vec![PersistedChangeCard::from(&card)],
            in_flight_turn: None,
        }
    }

    #[test]
    fn save_load_sort_and_delete_sessions_roundtrip() {
        let root = temp_project_root("roundtrip");
        assert!(load_project_sessions(&root).is_empty());

        let s1 = make_sample_session("sess-old", "Older session", 100);
        let s2 = make_sample_session("sess-new", "Newer session", 300);
        let s3 = make_sample_session("sess-mid", "Middle session", 200);

        save_project_session(&root, &s1).expect("save s1");
        save_project_session(&root, &s2).expect("save s2");
        save_project_session(&root, &s3).expect("save s3");

        // Write a corrupted file and a non-json file to verify graceful skipping
        std::fs::write(sessions_dir(&root).join("corrupt.json"), "{bad json").unwrap();
        std::fs::write(sessions_dir(&root).join("ignore.txt"), "hello").unwrap();

        let loaded = load_project_sessions(&root);
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded[0].id, "sess-new");
        assert_eq!(loaded[1].id, "sess-mid");
        assert_eq!(loaded[2].id, "sess-old");
        assert_eq!(loaded[0], s2);

        // Lossless ChangeCard roundtrip
        let roundtripped_card = loaded[0].change_cards[0].clone().into_entry();
        assert_eq!(roundtripped_card.pre_revision_id.as_deref(), Some("rev-1"));
        assert_eq!(roundtripped_card.post_revision_id.as_deref(), Some("rev-2"));
        assert_eq!(roundtripped_card.summary.added_clips, 1);
        assert_eq!(roundtripped_card.summary.effects_added, 2);
        assert_eq!(roundtripped_card.highlight.regions.len(), 1);

        // Delete one session and verify missing delete is idempotent
        delete_project_session(&root, "sess-mid").expect("delete mid");
        delete_project_session(&root, "sess-does-not-exist").expect("delete missing ok");
        let after_delete = load_project_sessions(&root);
        assert_eq!(after_delete.len(), 2);
        assert_eq!(after_delete[0].id, "sess-new");
        assert_eq!(after_delete[1].id, "sess-old");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn sanitize_session_id_prevents_path_traversal() {
        assert_eq!(sanitize_session_id("sess-123_abc"), "sess-123_abc");
        assert_eq!(sanitize_session_id("../evil/path"), "evil_path");
        assert_eq!(sanitize_session_id("///..."), "session");

        let root = temp_project_root("sanitize");
        let path = session_file_path(&root, "../../escape");
        assert_eq!(path.parent(), Some(sessions_dir(&root).as_path()));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn derive_session_title_strips_mentions_collapses_spaces_and_truncates_unicode() {
        assert_eq!(
            derive_session_title_from_prompt(
                "@clip:shot-a   @time:00:05.00  Trim   pauses\non track 1"
            ),
            "Trim pauses on track 1"
        );
        assert_eq!(
            derive_session_title_from_prompt("@asset:a1 @effect:grain"),
            "@asset:a1 @effect:grain"
        );

        let long_cjk =
            "请帮我把主轨道里所有超过一秒钟的静音停顿都平滑剪掉并且同步添加双语字幕和胶片颗粒";
        let derived = derive_session_title_from_prompt(long_cjk);
        assert!(derived.ends_with('…'));
        assert!(derived.chars().count() <= MAX_DERIVED_TITLE_CHARS);
        assert!(derived.starts_with("请帮我把主轨道里"));
    }

    #[test]
    fn build_history_preamble_keeps_newest_turns_and_skips_system_or_tool() {
        let only_system = vec![
            make_msg(1, ChatMessageRole::System, "Ready"),
            make_msg(2, ChatMessageRole::Tool, "trim_silences"),
        ];
        assert!(build_history_preamble(&only_system, 1000).is_none());

        let msgs = vec![
            make_msg(1, ChatMessageRole::System, "Init"),
            make_msg(2, ChatMessageRole::User, "First request about color"),
            make_msg(3, ChatMessageRole::Tool, "inspect_timeline"),
            make_msg(4, ChatMessageRole::Assistant, "Balanced color on shot A."),
            make_msg(5, ChatMessageRole::User, "Second request about captions"),
            make_msg(6, ChatMessageRole::Assistant, "Added 12 synced captions."),
        ];

        let full = build_history_preamble(&msgs, 2000).expect("preamble");
        assert!(full.starts_with("<conversation_history>\n"));
        assert!(full.ends_with("\n</conversation_history>"));
        assert!(full.contains("User: First request about color"));
        assert!(full.contains("Assistant: Added 12 synced captions."));
        assert!(!full.contains("inspect_timeline"));
        assert!(!full.contains("Init"));

        // Tight budget keeps newest turns and drops oldest turns first
        let tight = build_history_preamble(&msgs, 130).expect("tight preamble");
        assert!(tight.chars().count() <= 130);
        assert!(tight.contains("Added 12 synced captions."));
        assert!(!tight.contains("First request about color"));
    }

    #[test]
    fn empty_session_has_zero_conversation_messages() {
        let mut s = make_sample_session("sess-empty", "Empty", 10);
        s.messages = vec![make_msg(1, ChatMessageRole::System, "Ready")];
        assert_eq!(s.conversation_message_count(), 0);
    }
}
