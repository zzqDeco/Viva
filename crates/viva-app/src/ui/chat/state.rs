//! Mutable UI state owned by the chat column and centered empty-project composer.

use gpui::{Entity, ScrollHandle, Subscription};
use gpui_component::input::{InputState, TextareaState};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use viva_acp::{AcpCancelHandle, AcpConfigOption, AcpSteerProtocol};
use viva_timeline::TimelineDocument;

use crate::chat_composer::{
    AcpConnectAbortHandle, ChatComposerState, ChatMessage, ChatMessageRole, PersistentAcpBridge,
    QuickChatMessage,
};

use super::changes::{ChangeCardEntry, TimelineChangeHighlight};
use super::mentions::{ActiveTrigger, ContextChipItem};
use super::sessions::{
    PersistedInFlightTurn, SavedChatSession, new_local_session_id, now_epoch_sec,
};
use super::thread::{TurnTickItem, extract_turn_ticks};

/// Maximum number of open session tabs kept simultaneously in the horizontal tab strip.
pub const MAX_OPEN_SESSION_TABS: usize = 8;

/// Default maximum number of newest chat messages rendered in the thread viewport before
/// collapsing earlier messages behind a `"Show N earlier messages"` button.
pub const DEFAULT_VISIBLE_CHAT_MESSAGES: usize = 80;

/// Pixel distance threshold from the bottom of a scrollable chat viewport within which the
/// thread is considered pinned to the bottom (auto-follows live streaming output).
pub const STICKY_BOTTOM_THRESHOLD_PX: f32 = 32.0;

/// Computes vertical pixel distance from the bottom of a GPUI `ScrollHandle`
/// (`offset_y <= 0.0`, `max_offset_y >= 0.0`; bottom is `offset_y == -max_offset_y`).
#[inline]
pub fn scroll_distance_from_bottom_px(offset_y: f32, max_offset_y: f32) -> f32 {
    if !offset_y.is_finite() || !max_offset_y.is_finite() || max_offset_y <= 0.5 {
        return 0.0;
    }
    (max_offset_y + offset_y).max(0.0)
}

/// Returns `true` when the chat scroll viewport is within [`STICKY_BOTTOM_THRESHOLD_PX`] of the bottom.
#[inline]
pub fn is_scroll_near_bottom(offset_y: f32, max_offset_y: f32) -> bool {
    scroll_distance_from_bottom_px(offset_y, max_offset_y) <= STICKY_BOTTOM_THRESHOLD_PX
}

/// Computes the next sticky-to-bottom state after a GPUI `ScrollEvent` vertical wheel delta (`delta_y`):
/// - `delta_y > 0.5` scrolls UP toward earlier messages (disengages stickiness once beyond threshold).
/// - `delta_y < -0.5` scrolls DOWN toward latest messages (re-engages stickiness near bottom).
///
/// Evaluates both `offset_y` and `projected_y` so behavior is identical regardless of listener order.
pub fn next_sticky_bottom_after_wheel(
    was_pinned: bool,
    offset_y: f32,
    max_offset_y: f32,
    delta_y: f32,
) -> bool {
    if !max_offset_y.is_finite() || max_offset_y <= 1.0 {
        return true;
    }
    let projected_y = (offset_y + delta_y).clamp(-max_offset_y, 0.0);
    if delta_y > 0.5 {
        is_scroll_near_bottom(offset_y, max_offset_y)
            && is_scroll_near_bottom(projected_y, max_offset_y)
    } else if delta_y < -0.5 {
        is_scroll_near_bottom(offset_y, max_offset_y)
            || is_scroll_near_bottom(projected_y, max_offset_y)
    } else {
        was_pinned
    }
}

/// Computes the starting message index for rendering the newest `visible_limit` messages.
#[inline]
pub fn compute_visible_window_start(total_messages: usize, visible_limit: usize) -> usize {
    total_messages.saturating_sub(visible_limit)
}

/// Computes the starting message index for rendering the newest `visible_logical_limit` logical
/// thread items, counting each consecutive run of `Tool`, `System`, or `Thought` messages as a
/// single logical item, and snapping backward to include the owning `ChatMessageRole::User`
/// message so a turn is never split in half.
pub fn compute_visible_window_start_turn_aware(
    messages: &[ChatMessage],
    visible_logical_limit: usize,
) -> usize {
    if messages.is_empty() {
        return 0;
    }
    if visible_logical_limit == 0 {
        return messages.len();
    }

    let mut idx = messages.len();
    let mut logical_count = 0_usize;

    while idx > 0 && logical_count < visible_logical_limit {
        idx -= 1;
        let role = messages[idx].role;
        if matches!(
            role,
            ChatMessageRole::Tool | ChatMessageRole::System | ChatMessageRole::Thought
        ) {
            while idx > 0 && messages[idx - 1].role == role {
                idx -= 1;
            }
        }
        logical_count += 1;
    }

    if idx > 0
        && messages[idx].role != ChatMessageRole::User
        && let Some(user_pos) = messages[..idx]
            .iter()
            .rposition(|m| m.role == ChatMessageRole::User)
    {
        let only_system_between = messages[user_pos + 1..=idx]
            .iter()
            .all(|m| m.role == ChatMessageRole::System);
        if !only_system_between {
            idx = user_pos;
        }
    }

    idx
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
/// Maximum prefix bytes hashed per user prompt body (strictly exceeds the 42-char tick summary).
const TURN_TICK_FINGERPRINT_PREFIX_BYTES: usize = 168;

#[inline]
fn fnv_mix_u64(mut hash: u64, value: u64) -> u64 {
    for byte in value.to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[inline]
fn fnv_mix_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Lightweight fingerprint identifying the exact inputs to [`extract_turn_ticks`].
///
/// During assistant `TextDelta` streaming, user messages and `change_cards` remain unchanged,
/// so `TurnTickCacheKey` stays identical on every streaming token frame and [`TurnTickCache`]
/// returns the cached `Arc<Vec<TurnTickItem>>` in O(1) with zero string summarization or heap
/// allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnTickCacheKey {
    pub user_msg_count: usize,
    pub last_user_msg_id: Option<usize>,
    pub user_fingerprint: u64,
    pub change_cards_len: usize,
    pub restored_count: usize,
    pub cards_fingerprint: u64,
    pub active_highlight_card_id: Option<usize>,
}

impl TurnTickCacheKey {
    /// Computes the cache key from the full chat message slice, change cards, and active highlight.
    pub fn compute(
        messages: &[ChatMessage],
        change_cards: &[ChangeCardEntry],
        active_highlight_card_id: Option<usize>,
    ) -> Self {
        let mut user_msg_count = 0_usize;
        let mut last_user_msg_id = None;
        let mut user_fingerprint = FNV_OFFSET_BASIS;

        for (idx, msg) in messages.iter().enumerate() {
            if msg.role == ChatMessageRole::User {
                user_msg_count += 1;
                last_user_msg_id = Some(msg.id);
                user_fingerprint = fnv_mix_u64(user_fingerprint, idx as u64);
                user_fingerprint = fnv_mix_u64(user_fingerprint, msg.id as u64);
                user_fingerprint = fnv_mix_u64(user_fingerprint, msg.body.len() as u64);
                let trimmed = msg.body.trim_start().as_bytes();
                let prefix_len = trimmed.len().min(TURN_TICK_FINGERPRINT_PREFIX_BYTES);
                user_fingerprint = fnv_mix_bytes(user_fingerprint, &trimmed[..prefix_len]);
            }
        }

        let mut restored_count = 0_usize;
        let mut cards_fingerprint = FNV_OFFSET_BASIS;
        for card in change_cards {
            if card.restored {
                restored_count += 1;
            }
            cards_fingerprint = fnv_mix_u64(cards_fingerprint, card.id as u64);
            cards_fingerprint = fnv_mix_u64(cards_fingerprint, card.anchor_msg_id as u64);
            let flags =
                (u64::from(card.restored) << 1) | u64::from(!card.highlight.regions.is_empty());
            cards_fingerprint = fnv_mix_u64(cards_fingerprint, flags);
        }

        Self {
            user_msg_count,
            last_user_msg_id,
            user_fingerprint,
            change_cards_len: change_cards.len(),
            restored_count,
            cards_fingerprint,
            active_highlight_card_id,
        }
    }
}

/// Cached [`TurnTickItem`] extraction result stored inside [`ChatUiState`].
#[derive(Debug, Clone)]
pub struct TurnTickCache {
    key: Option<TurnTickCacheKey>,
    ticks: Arc<Vec<TurnTickItem>>,
    hits: usize,
    rebuilds: usize,
}

impl Default for TurnTickCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TurnTickCache {
    pub fn new() -> Self {
        Self {
            key: None,
            ticks: Arc::new(Vec::new()),
            hits: 0,
            rebuilds: 0,
        }
    }

    /// Invalidates the cached key so the next lookup recomputes turn ticks.
    pub fn invalidate(&mut self) {
        self.key = None;
    }

    /// Returns the currently valid cache key, if populated.
    pub fn cached_key(&self) -> Option<TurnTickCacheKey> {
        self.key
    }

    /// Number of O(1) cache hits observed by this cache instance.
    pub fn hit_count(&self) -> usize {
        self.hits
    }

    /// Number of full [`extract_turn_ticks`] rebuilds observed by this cache instance.
    pub fn rebuild_count(&self) -> usize {
        self.rebuilds
    }

    /// Returns cached [`TurnTickItem`]s when inputs match (O(1) `Arc::clone` with zero string
    /// summarization or heap allocation), or extracts and caches them on a miss.
    pub fn get_or_extract(
        &mut self,
        messages: &[ChatMessage],
        change_cards: &[ChangeCardEntry],
        active_highlight_card_id: Option<usize>,
    ) -> Arc<Vec<TurnTickItem>> {
        let key = TurnTickCacheKey::compute(messages, change_cards, active_highlight_card_id);
        if self.key == Some(key) {
            self.hits += 1;
            return Arc::clone(&self.ticks);
        }
        let extracted = Arc::new(extract_turn_ticks(
            messages,
            change_cards,
            active_highlight_card_id,
        ));
        self.key = Some(key);
        self.ticks = Arc::clone(&extracted);
        self.rebuilds += 1;
        extracted
    }
}

/// Live handshake test status displayed inside the Agent Manager modal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentProbeStatus {
    Probing,
    Connected {
        agent_name: String,
        agent_version: String,
        latency_ms: u64,
        supports_load_session: bool,
    },
    Failed(String),
}

/// Active composer layout variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComposerVariant {
    /// Pinned bottom composer inside the right chat column.
    #[default]
    Compact,
    /// Large centered hero composer for the empty / new-project state.
    Centered,
}

/// Live stage shown inside the `TaskProgress` thinking indicator while an ACP turn runs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ThinkingStage {
    #[default]
    Thinking,
    Connecting,
    RunningTool(String),
    ApplyingChanges,
}

/// Snapshot captured immediately before dispatching an agent turn so the completed turn can
/// diff the resulting timeline and bind a `ChangeCard` to the pre-turn revision.
#[derive(Debug, Clone)]
pub struct PendingTurnSnapshot {
    pub anchor_msg_id: usize,
    pub pre_revision_id: Option<String>,
    pub before_doc: TimelineDocument,
    pub prompt_summary: String,
}

/// Active autocomplete popup state anchored to the composer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposerPopupState {
    pub trigger: ActiveTrigger,
    pub selected_idx: usize,
}

/// A prompt submitted while an ACP turn is actively executing, queued either for explicit
/// hard-interrupt steering (`steer_now = true`) or lossless non-interrupting follow-up (`steer_now = false`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueuedChatPrompt {
    pub id: usize,
    pub full_prompt: String,
    pub display_prompt: String,
    pub steer_now: bool,
    /// `true` when this prompt was already rendered as a chronological `User` bubble during an
    /// in-flight lossless steer that arrived at the exact turn-completion boundary (`unconsumed_steers`).
    pub user_bubble_already_rendered: bool,
}

/// Background runtime state for an in-flight ACP session parked when the user switches tabs
/// or opens a new session tab (`+`) so multiple conversations execute in parallel without blocking.
pub struct DetachedSessionSlot {
    pub session_id: String,
    pub title: String,
    pub title_is_custom: bool,
    pub created_at: u64,
    pub selected_acp_idx: usize,
    pub chat: ChatComposerState,
    pub change_cards: Vec<ChangeCardEntry>,
    pub active_highlight_card_id: Option<usize>,
    pub acp_bridge: PersistentAcpBridge,
    pub acp_busy: bool,
    pub active_acp_session_id: Option<String>,
    pub active_cancel_handle: Option<AcpCancelHandle>,
    pub active_connect_abort: Option<AcpConnectAbortHandle>,
    pub acp_config_options: Vec<AcpConfigOption>,
    pub active_steer_protocol: AcpSteerProtocol,
    pub pending_early_steers: Vec<(String, String)>,
    pub queued_prompts: Vec<QueuedChatPrompt>,
    pub pending_steer_cancel: bool,
    pub pending_config_updates: Vec<(String, String)>,
    pub pending_turn: Option<PendingTurnSnapshot>,
    pub thinking_stage: ThinkingStage,
    pub active_in_flight_turn: Option<PersistedInFlightTurn>,
    pub last_stream_persist_at: Option<std::time::Instant>,
    pub needs_remote_resume: bool,
}

/// Persistent UI state for Viva's chat column and centered composer (`VivaWorkbench::chat_ui`).
pub struct ChatUiState {
    /// Multiline `gpui-component` input state shared by compact and centered composers.
    pub composer_state: Option<Entity<TextareaState>>,
    /// Subscriptions wired to `composer_state` (`Change`, `PressEnter`, `Focus`, `Blur`).
    pub composer_subscriptions: Vec<Subscription>,
    /// Tracks whether the composer input is currently focused (for visible focus ring).
    pub composer_focused: bool,
    /// Tracks the last localized placeholder set on `composer_state`.
    pub last_placeholder_key: Option<(ComposerVariant, String)>,
    /// Active `/` command or `@` mention popup state.
    pub popup: Option<ComposerPopupState>,
    /// Suppresses popup reopening until the user edits the trigger token again.
    pub popup_dismissed_at: Option<String>,
    /// User-attached context chips (from `@` mentions or manual selection).
    pub attached_chips: Vec<ContextChipItem>,
    /// If the user dismisses the auto-attached selection chip for a clip, remember its ID so it
    /// stays hidden until the canvas selection changes to a different clip.
    pub dismissed_auto_clip_id: Option<String>,
    /// Inline ChangeCards linked to timeline revisions.
    pub change_cards: Vec<ChangeCardEntry>,
    /// Explicitly selected ChangeCard whose regions drive timeline highlights.
    /// When `None` (or pointing at a restored/empty card), falls back to the latest non-restored card.
    pub active_highlight_card_id: Option<usize>,
    /// Whether the inline clear-chat confirmation banner is currently displayed.
    pub confirming_clear_chat: bool,
    /// Snapshot captured when the active ACP turn was dispatched.
    pub pending_turn: Option<PendingTurnSnapshot>,
    /// Live stage label for the active thinking indicator.
    pub thinking_stage: ThinkingStage,
    /// Anchor message IDs whose unified reasoning/tool activity groups are expanded by the user.
    pub expanded_tool_groups: HashSet<usize>,
    /// System/diagnostic message group IDs that are expanded (collapsed by default).
    pub expanded_system_groups: HashSet<usize>,
    /// Whether the inline agent picker popover/row is expanded.
    pub show_agent_picker: bool,
    /// Scroll handle for auto-scrolling the chat thread.
    pub thread_scroll: ScrollHandle,
    /// Whether the main chat thread is currently pinned to the bottom and auto-follows new output.
    pub thread_stick_to_bottom: bool,
    /// Maximum number of newest messages rendered in the chat thread before collapsing earlier
    /// history behind a `"Show N earlier messages"` button.
    pub visible_message_limit: usize,
    /// Cached Turn-Tick rail items avoiding per-frame re-extraction during token streaming.
    pub turn_tick_cache: TurnTickCache,
    /// Tracks whether `reload_acp_agents_from_registry()` has executed on startup.
    pub agents_registry_initialized: bool,
    /// Project root whose `.viva/sessions/` directory is currently loaded into `saved_sessions`.
    pub loaded_project_root: Option<PathBuf>,
    /// Cached saved chat sessions for the active project (sorted by `updated_at_epoch_sec` desc).
    pub saved_sessions: Vec<SavedChatSession>,
    /// Local session identifier for the currently displayed conversation.
    pub active_session_id: String,
    /// Browser-style open session tab IDs displayed in the horizontal tab strip.
    pub open_tab_ids: Vec<String>,
    /// Horizontal scroll handle for the multi-session tab strip.
    pub tab_strip_scroll: ScrollHandle,
    /// Display title for the currently active session (empty until derived or customized).
    pub active_session_title: String,
    /// Whether the user explicitly customized `active_session_title`.
    pub active_session_title_is_custom: bool,
    /// Creation timestamp (UNIX epoch seconds) for the active session.
    pub active_session_created_at: u64,
    /// Set to `true` after switching to a saved session so the next turn attempts `session/load`
    /// and passes a `<conversation_history>` preamble fallback.
    pub needs_remote_resume: bool,
    /// Whether the searchable "All sessions" drawer is expanded above the chat thread.
    pub show_session_list: bool,
    /// Active search filter text for the sessions drawer.
    pub session_search_query: String,
    /// Input state for the sessions drawer search box.
    pub session_search_input: Option<Entity<InputState>>,
    /// Change subscription for `session_search_input`.
    pub session_search_sub: Option<Subscription>,
    /// Session ID currently being renamed inline (in header or sessions drawer).
    pub renaming_session_id: Option<String>,
    /// Input state for inline session renaming.
    pub rename_input: Option<Entity<InputState>>,
    /// Event subscription for `rename_input`.
    pub rename_sub: Option<Subscription>,
    /// Scroll handle for the sessions list drawer.
    pub session_list_scroll: ScrollHandle,
    /// Set to `true` by the root shell once `render_agent_manager_modal` is mounted at window root;
    /// when `false`, `render_chat_column` and `render_empty_composer` mount the modal standalone.
    pub mounted_agent_modal_at_root: bool,
    /// Whether the visual "Manage ACP Agents" modal is open.
    pub agent_manager_open: bool,
    /// Scroll handle for the Agent Manager modal body.
    pub agent_manager_scroll: ScrollHandle,
    /// Existing custom agent ID currently being edited in the Agent Manager form (`None` = add new).
    pub agent_editing_id: Option<String>,
    /// Display Name input in the Agent Manager form.
    pub agent_form_name_input: Option<Entity<InputState>>,
    /// Command / Binary Path input in the Agent Manager form.
    pub agent_form_cmd_input: Option<Entity<InputState>>,
    /// Arguments input in the Agent Manager form.
    pub agent_form_args_input: Option<Entity<InputState>>,
    /// Multiline `KEY=VALUE` environment variables textarea in the Agent Manager form.
    pub agent_form_env_input: Option<Entity<TextareaState>>,
    /// Subscriptions for Agent Manager form inputs.
    pub agent_form_subs: Vec<Subscription>,
    /// Validation or persistence error displayed inside the Agent Manager form.
    pub agent_form_error: Option<String>,
    /// Handshake test status for the current Agent Manager form values.
    pub agent_form_probe: Option<AgentProbeStatus>,
    /// Per-agent handshake probe results keyed by `agent.id`.
    pub agent_probe_statuses: HashMap<String, AgentProbeStatus>,
    /// Resolved path to Viva's `agents.json` file for display in the Agent Manager modal.
    pub agent_manager_config_path: Option<PathBuf>,
    /// Whether the read-only Quick Chat collapsible sub-panel is currently open.
    pub quick_chat_open: bool,
    /// Messages belonging strictly to the read-only Quick Chat panel.
    pub quick_chat_messages: Vec<QuickChatMessage>,
    /// True while a Quick Chat read-only turn is streaming.
    pub quick_chat_busy: bool,
    /// Single-line input state for Quick Chat questions.
    pub quick_chat_input: Option<Entity<InputState>>,
    /// Event subscription for `quick_chat_input`.
    pub quick_chat_input_sub: Option<Subscription>,
    /// Scroll handle for the Quick Chat message list.
    pub quick_chat_scroll: ScrollHandle,
    /// Whether Quick Chat is currently pinned to the bottom and auto-follows streaming output.
    pub quick_chat_stick_to_bottom: bool,
    /// Isolated ACP worker bridge dedicated solely to Quick Chat (`PermissionMode::ReadOnly`).
    pub quick_chat_bridge: Option<PersistentAcpBridge>,
    /// Live cancellation handle for an in-flight Quick Chat turn.
    pub quick_chat_cancel: Option<AcpCancelHandle>,
    /// Optional playhead frame capture `(png_path, frame_sec)` attached to the next Quick Chat question.
    pub quick_chat_attached_frame: Option<(PathBuf, f64)>,
    /// Pre-session abort handle allowing instant `[Stop]` / steer cancellation while connecting.
    pub active_connect_abort: Option<AcpConnectAbortHandle>,
    /// Live ACP session configuration options advertised by the active agent (models, providers, effort).
    pub acp_config_options: Vec<AcpConfigOption>,
    /// Protocol-level mid-turn steering capability negotiated with the active ACP agent during `initialize`.
    pub active_steer_protocol: AcpSteerProtocol,
    /// Lossless steers submitted during the brief connect window before `cancel_handle_rx` resolves.
    pub pending_early_steers: Vec<(String, String)>,
    /// Prompts submitted while `acp_busy == true` (steering items ordered ahead of queued items).
    pub queued_prompts: Vec<QueuedChatPrompt>,
    /// `true` once a mid-turn steer prompt has requested cancellation of the active ACP turn.
    pub pending_steer_cancel: bool,
    /// Model/config selections made while `acp_busy == true`, applied as soon as the turn finishes.
    pub pending_config_updates: Vec<(String, String)>,
    /// Active turn checkpoint persisted to disk while `acp_busy` (or loaded from an interrupted
    /// session before `maybe_auto_resume_interrupted_turn` dispatches its continuation).
    pub active_in_flight_turn: Option<PersistedInFlightTurn>,
    /// Last wall-clock timestamp when streaming progress was flushed to `.viva/sessions/<id>.json`.
    pub last_stream_persist_at: Option<std::time::Instant>,
    /// Restored unsent composer draft text waiting to be injected when `composer_state` mounts.
    pub pending_restored_composer_draft: Option<String>,
    /// Live background sessions parked while another tab is displayed in the foreground.
    pub detached_sessions: HashMap<String, DetachedSessionSlot>,
    /// Background session IDs that finished streaming while inactive (cleared on switch-back).
    pub unread_completed_sessions: HashSet<String>,
    next_queued_prompt_id: usize,
    next_quick_msg_id: usize,
    next_card_id: usize,
}

impl Default for ChatUiState {
    fn default() -> Self {
        Self::new()
    }
}

impl ChatUiState {
    pub fn new() -> Self {
        let active_session_id = new_local_session_id();
        Self {
            composer_state: None,
            composer_subscriptions: Vec::new(),
            composer_focused: false,
            last_placeholder_key: None,
            popup: None,
            popup_dismissed_at: None,
            attached_chips: Vec::new(),
            dismissed_auto_clip_id: None,
            change_cards: Vec::new(),
            active_highlight_card_id: None,
            confirming_clear_chat: false,
            pending_turn: None,
            thinking_stage: ThinkingStage::default(),
            expanded_tool_groups: HashSet::new(),
            expanded_system_groups: HashSet::new(),
            show_agent_picker: false,
            thread_scroll: ScrollHandle::new(),
            thread_stick_to_bottom: true,
            visible_message_limit: DEFAULT_VISIBLE_CHAT_MESSAGES,
            turn_tick_cache: TurnTickCache::new(),
            agents_registry_initialized: false,
            loaded_project_root: None,
            saved_sessions: Vec::new(),
            open_tab_ids: vec![active_session_id.clone()],
            tab_strip_scroll: ScrollHandle::new(),
            active_session_id,
            active_session_title: String::new(),
            active_session_title_is_custom: false,
            active_session_created_at: now_epoch_sec(),
            needs_remote_resume: false,
            show_session_list: false,
            session_search_query: String::new(),
            session_search_input: None,
            session_search_sub: None,
            renaming_session_id: None,
            rename_input: None,
            rename_sub: None,
            session_list_scroll: ScrollHandle::new(),
            mounted_agent_modal_at_root: false,
            agent_manager_open: false,
            agent_manager_scroll: ScrollHandle::new(),
            agent_editing_id: None,
            agent_form_name_input: None,
            agent_form_cmd_input: None,
            agent_form_args_input: None,
            agent_form_env_input: None,
            agent_form_subs: Vec::new(),
            agent_form_error: None,
            agent_form_probe: None,
            agent_probe_statuses: HashMap::new(),
            agent_manager_config_path: None,
            quick_chat_open: false,
            quick_chat_messages: Vec::new(),
            quick_chat_busy: false,
            quick_chat_input: None,
            quick_chat_input_sub: None,
            quick_chat_scroll: ScrollHandle::new(),
            quick_chat_stick_to_bottom: true,
            quick_chat_bridge: None,
            quick_chat_cancel: None,
            quick_chat_attached_frame: None,
            active_connect_abort: None,
            acp_config_options: Vec::new(),
            active_steer_protocol: AcpSteerProtocol::None,
            pending_early_steers: Vec::new(),
            queued_prompts: Vec::new(),
            pending_steer_cancel: false,
            pending_config_updates: Vec::new(),
            active_in_flight_turn: None,
            last_stream_persist_at: None,
            pending_restored_composer_draft: None,
            detached_sessions: HashMap::new(),
            unread_completed_sessions: HashSet::new(),
            next_queued_prompt_id: 1,
            next_quick_msg_id: 1,
            next_card_id: 1,
        }
    }

    pub fn alloc_card_id(&mut self) -> usize {
        let id = self.next_card_id;
        self.next_card_id += 1;
        id
    }

    pub fn alloc_quick_msg_id(&mut self) -> usize {
        let id = self.next_quick_msg_id;
        self.next_quick_msg_id += 1;
        id
    }

    /// Ensures `active_session_id` is present in `open_tab_ids`, removes duplicate entries while
    /// preserving order, and trims the oldest non-active tabs if the strip exceeds
    /// [`MAX_OPEN_SESSION_TABS`].
    pub fn ensure_active_tab_open(&mut self) {
        let mut seen = HashSet::with_capacity(self.open_tab_ids.len() + 1);
        self.open_tab_ids
            .retain(|id| !id.trim().is_empty() && seen.insert(id.clone()));

        if !self.active_session_id.trim().is_empty()
            && !self
                .open_tab_ids
                .iter()
                .any(|id| id == &self.active_session_id)
        {
            self.open_tab_ids.push(self.active_session_id.clone());
        }

        while self.open_tab_ids.len() > MAX_OPEN_SESSION_TABS {
            if let Some(evict_pos) = self.open_tab_ids.iter().position(|id| {
                id != &self.active_session_id
                    && !self.detached_sessions.get(id).is_some_and(|s| s.acp_busy)
            }) {
                self.open_tab_ids.remove(evict_pos);
            } else if let Some(evict_pos) = self
                .open_tab_ids
                .iter()
                .position(|id| id != &self.active_session_id)
            {
                self.open_tab_ids.remove(evict_pos);
            } else {
                break;
            }
        }
    }

    /// Adds `session_id` to `open_tab_ids` if not already open, preserving tab order and capping
    /// the total open tabs at [`MAX_OPEN_SESSION_TABS`] without evicting `active_session_id` or
    /// the newly opened tab (and preferring to keep background running tabs open).
    pub fn open_session_tab(&mut self, session_id: String) {
        if session_id.trim().is_empty() {
            return;
        }
        if !self.open_tab_ids.iter().any(|id| id == &session_id) {
            self.open_tab_ids.push(session_id.clone());
        }
        while self.open_tab_ids.len() > MAX_OPEN_SESSION_TABS {
            if let Some(evict_pos) = self.open_tab_ids.iter().position(|id| {
                id != &self.active_session_id
                    && id != &session_id
                    && !self.detached_sessions.get(id).is_some_and(|s| s.acp_busy)
            }) {
                self.open_tab_ids.remove(evict_pos);
            } else if let Some(evict_pos) = self
                .open_tab_ids
                .iter()
                .position(|id| id != &self.active_session_id && id != &session_id)
            {
                self.open_tab_ids.remove(evict_pos);
            } else if let Some(evict_pos) =
                self.open_tab_ids.iter().position(|id| id != &session_id)
            {
                self.open_tab_ids.remove(evict_pos);
            } else {
                break;
            }
        }
    }

    /// Returns `true` when `session_id` is currently executing an ACP turn (either in the
    /// foreground or parked inside `detached_sessions`).
    pub fn is_session_busy(&self, session_id: &str, foreground_busy: bool) -> bool {
        if self.active_session_id == session_id {
            foreground_busy
        } else {
            self.detached_sessions
                .get(session_id)
                .is_some_and(|slot| slot.acp_busy)
        }
    }

    /// Returns `true` when `session_id` completed a background turn while inactive and has not
    /// been viewed yet.
    pub fn is_session_unread(&self, session_id: &str) -> bool {
        self.active_session_id != session_id && self.unread_completed_sessions.contains(session_id)
    }

    /// Reorders `dragged_id` onto the position of `target_id` inside `open_tab_ids`.
    /// Returns `true` if the tab order changed.
    pub fn reorder_open_tab(&mut self, dragged_id: &str, target_id: &str) -> bool {
        if dragged_id == target_id {
            return false;
        }
        let Some(from_idx) = self.open_tab_ids.iter().position(|id| id == dragged_id) else {
            return false;
        };
        let Some(to_idx) = self.open_tab_ids.iter().position(|id| id == target_id) else {
            return false;
        };
        let item = self.open_tab_ids.remove(from_idx);
        self.open_tab_ids.insert(to_idx, item);
        true
    }

    /// Closes every open tab except `keep_id`, returning the closed session IDs in order.
    pub fn close_other_tabs(&mut self, keep_id: &str) -> Vec<String> {
        if !self.open_tab_ids.iter().any(|id| id == keep_id) {
            return Vec::new();
        }
        let mut closed = Vec::new();
        self.open_tab_ids.retain(|id| {
            if id == keep_id {
                true
            } else {
                closed.push(id.clone());
                false
            }
        });
        closed
    }

    /// Closes all open tabs strictly to the right of `anchor_id`, returning their session IDs.
    pub fn close_tabs_to_right(&mut self, anchor_id: &str) -> Vec<String> {
        let Some(pos) = self.open_tab_ids.iter().position(|id| id == anchor_id) else {
            return Vec::new();
        };
        if pos + 1 >= self.open_tab_ids.len() {
            return Vec::new();
        }
        self.open_tab_ids.split_off(pos + 1)
    }

    /// Computes the target session ID when cycling open tabs by `delta` (`+1` next, `-1` prev).
    pub fn cycle_tab_target(&self, delta: isize) -> Option<String> {
        let len = self.open_tab_ids.len();
        if len <= 1 {
            return None;
        }
        let cur = self
            .open_tab_ids
            .iter()
            .position(|id| id == &self.active_session_id)
            .unwrap_or(0) as isize;
        let next = (cur + delta).rem_euclid(len as isize) as usize;
        let target = &self.open_tab_ids[next];
        (target != &self.active_session_id).then(|| target.clone())
    }

    /// Closes the tab matching `session_id`.
    ///
    /// - If the closed tab was the active tab and other tabs remain, returns `Some(next_id)`
    ///   (selecting the right neighbor, or the left neighbor when closing the rightmost tab).
    /// - If the closed tab was the active tab and no tabs remain, returns `None` to signal that
    ///   a brand-new session should be created.
    /// - If an inactive tab was closed, keeps `active_session_id` open and returns
    ///   `Some(active_session_id)`.
    pub fn close_session_tab(&mut self, session_id: &str) -> Option<String> {
        let pos = self.open_tab_ids.iter().position(|id| id == session_id)?;
        self.open_tab_ids.remove(pos);

        if self.active_session_id == session_id {
            if self.open_tab_ids.is_empty() {
                None
            } else {
                let next_idx = pos.min(self.open_tab_ids.len() - 1);
                Some(self.open_tab_ids[next_idx].clone())
            }
        } else if self.open_tab_ids.is_empty() {
            None
        } else {
            Some(self.active_session_id.clone())
        }
    }

    /// Replaces the ChangeCard list (e.g. when switching to a saved session) and recomputes
    /// `next_card_id` safely so future cards never collide with restored IDs.
    pub fn set_change_cards(&mut self, cards: Vec<ChangeCardEntry>) {
        self.next_card_id = cards.iter().map(|c| c.id).max().unwrap_or(0) + 1;
        self.change_cards = cards;
        self.active_highlight_card_id = None;
        self.turn_tick_cache.invalidate();
    }

    /// Invalidates the cached Turn-Tick rail entries.
    pub fn invalidate_turn_tick_cache(&mut self) {
        self.turn_tick_cache.invalidate();
    }

    /// Returns cached [`TurnTickItem`] entries computed over the full session `messages`.
    pub fn cached_turn_ticks(&mut self, messages: &[ChatMessage]) -> Arc<Vec<TurnTickItem>> {
        let active_id = self.active_change_highlight_card_id();
        self.turn_tick_cache
            .get_or_extract(messages, &self.change_cards, active_id)
    }

    /// Expands `visible_message_limit` when `anchor_msg_id` sits earlier than the current
    /// visible message window so that turn becomes immediately visible in the rendered slice.
    /// Returns `true` if `visible_message_limit` was increased.
    pub fn ensure_message_visible(
        &mut self,
        messages: &[ChatMessage],
        anchor_msg_id: usize,
    ) -> bool {
        let total = messages.len();
        let window_start =
            compute_visible_window_start_turn_aware(messages, self.visible_message_limit);
        let Some(msg_idx) = messages.iter().position(|m| m.id == anchor_msg_id) else {
            return false;
        };
        if msg_idx < window_start {
            let required_limit = total.saturating_sub(msg_idx);
            self.visible_message_limit = self.visible_message_limit.max(required_limit);
            true
        } else {
            false
        }
    }

    /// Returns the ID of the ChangeCard currently driving timeline highlights, if any.
    pub fn active_change_highlight_card_id(&self) -> Option<usize> {
        if let Some(active_id) = self.active_highlight_card_id
            && self.change_cards.iter().any(|card| {
                card.id == active_id && !card.restored && !card.highlight.regions.is_empty()
            })
        {
            return Some(active_id);
        }
        self.change_cards
            .iter()
            .rev()
            .find(|card| !card.restored && !card.highlight.regions.is_empty())
            .map(|card| card.id)
    }

    /// Returns the `TimelineChangeHighlight` for the explicitly active ChangeCard if valid
    /// (non-restored with non-empty regions), otherwise falling back to the latest non-restored card.
    pub fn latest_change_highlight(&self) -> Option<&TimelineChangeHighlight> {
        if let Some(active_id) = self.active_highlight_card_id
            && let Some(card) = self.change_cards.iter().find(|card| {
                card.id == active_id && !card.restored && !card.highlight.regions.is_empty()
            })
        {
            return Some(&card.highlight);
        }
        self.change_cards
            .iter()
            .rev()
            .find(|card| !card.restored && !card.highlight.regions.is_empty())
            .map(|card| &card.highlight)
    }

    /// Removes a context chip by ID. If it was the auto-attached selection chip, records it in
    /// `dismissed_auto_clip_id` so it does not immediately reappear on the next render frame.
    pub fn dismiss_chip(&mut self, chip_id: &str, selected_clip_id: Option<&str>) {
        if let Some(sel) = selected_clip_id
            && chip_id == format!("clip:{sel}")
        {
            self.dismissed_auto_clip_id = Some(sel.to_string());
        }
        self.attached_chips.retain(|c| c.id != chip_id);
    }

    /// Resets the dismissed auto-chip tracker if the canvas selection moved to a different clip.
    pub fn sync_selection_dismissal(&mut self, selected_clip_id: Option<&str>) {
        if self.dismissed_auto_clip_id.as_deref() != selected_clip_id {
            self.dismissed_auto_clip_id = None;
        }
    }

    /// Adds a manually attached chip unless an identical chip ID is already attached.
    pub fn attach_chip(&mut self, chip: ContextChipItem) {
        if !self.attached_chips.iter().any(|c| c.id == chip.id) {
            self.attached_chips.push(chip);
        }
    }

    /// Clears transient conversation UI state when the user clears chat history.
    pub fn clear_thread_ui(&mut self) {
        self.change_cards.clear();
        self.active_highlight_card_id = None;
        self.confirming_clear_chat = false;
        self.expanded_tool_groups.clear();
        self.expanded_system_groups.clear();
        self.pending_turn = None;
        self.thinking_stage = ThinkingStage::Thinking;
        self.queued_prompts.clear();
        self.pending_early_steers.clear();
        self.pending_steer_cancel = false;
        self.active_connect_abort = None;
        self.active_in_flight_turn = None;
        self.last_stream_persist_at = None;
        self.visible_message_limit = DEFAULT_VISIBLE_CHAT_MESSAGES;
        self.turn_tick_cache.invalidate();
        self.pin_thread_to_bottom();
    }

    /// Appends a prompt submitted mid-turn into `queued_prompts`.
    /// Steering prompts (`steer_now = true`) are ordered ahead of non-interrupting queued prompts
    /// while preserving FIFO ordering within each priority tier.
    pub fn enqueue_prompt(
        &mut self,
        full_prompt: String,
        display_prompt: String,
        steer_now: bool,
    ) -> usize {
        let id = self.next_queued_prompt_id;
        self.next_queued_prompt_id += 1;
        let item = QueuedChatPrompt {
            id,
            full_prompt,
            display_prompt,
            steer_now,
            user_bubble_already_rendered: false,
        };
        if steer_now {
            let insert_idx = self
                .queued_prompts
                .iter()
                .position(|q| !q.steer_now)
                .unwrap_or(self.queued_prompts.len());
            self.queued_prompts.insert(insert_idx, item);
        } else {
            self.queued_prompts.push(item);
        }
        id
    }

    /// Prepends an unconsumed lossless steer prompt returned by `AcpTurnResult::unconsumed_steers`
    /// so it dispatches immediately as the next turn without rendering a duplicate user bubble.
    pub fn prepend_unconsumed_steer_prompt(&mut self, prompt: String) -> usize {
        let id = self.next_queued_prompt_id;
        self.next_queued_prompt_id += 1;
        let item = QueuedChatPrompt {
            id,
            full_prompt: prompt.clone(),
            display_prompt: prompt,
            steer_now: false,
            user_bubble_already_rendered: true,
        };
        self.queued_prompts.insert(0, item);
        id
    }

    /// Removes and returns a queued prompt by its unique ID.
    pub fn take_queued_prompt(&mut self, id: usize) -> Option<QueuedChatPrompt> {
        let pos = self.queued_prompts.iter().position(|q| q.id == id)?;
        Some(self.queued_prompts.remove(pos))
    }

    /// Pops the next queued prompt in priority order (steering prompts first, then queued prompts).
    pub fn pop_next_queued_prompt(&mut self) -> Option<QueuedChatPrompt> {
        if self.queued_prompts.is_empty() {
            None
        } else {
            Some(self.queued_prompts.remove(0))
        }
    }

    /// Promotes an existing queued prompt to immediate steering priority (`steer_now = true`).
    pub fn promote_queued_prompt_to_steer(&mut self, id: usize) -> bool {
        let Some(pos) = self.queued_prompts.iter().position(|q| q.id == id) else {
            return false;
        };
        let mut item = self.queued_prompts.remove(pos);
        item.steer_now = true;
        let insert_idx = self
            .queued_prompts
            .iter()
            .position(|q| !q.steer_now)
            .unwrap_or(self.queued_prompts.len());
        self.queued_prompts.insert(insert_idx, item);
        true
    }

    /// Removes a pending queued or steering prompt by its unique ID.
    pub fn remove_queued_prompt(&mut self, id: usize) -> bool {
        let before = self.queued_prompts.len();
        self.queued_prompts.retain(|q| q.id != id);
        self.queued_prompts.len() != before
    }

    /// Returns `true` when at least one pending prompt is marked for immediate mid-turn steering.
    pub fn has_pending_steer_prompt(&self) -> bool {
        self.queued_prompts.iter().any(|q| q.steer_now)
    }

    /// Records or replaces a pending ACP session config update (e.g. model switch requested mid-turn).
    pub fn queue_pending_config_update(&mut self, config_id: String, value: String) {
        if let Some((_, existing_val)) = self
            .pending_config_updates
            .iter_mut()
            .find(|(id, _)| *id == config_id)
        {
            *existing_val = value;
        } else {
            self.pending_config_updates.push((config_id, value));
        }
    }

    /// Explicitly pins the main chat thread to the bottom and requests a frame-sync scroll.
    pub fn pin_thread_to_bottom(&mut self) {
        self.thread_stick_to_bottom = true;
        self.thread_scroll.scroll_to_bottom();
    }

    /// Follows the bottom of the main chat thread only when the user has not scrolled up.
    pub fn follow_thread_bottom_if_pinned(&self) {
        if self.thread_stick_to_bottom {
            self.thread_scroll.scroll_to_bottom();
        }
    }

    /// Explicitly pins Quick Chat to the bottom and requests a frame-sync scroll.
    pub fn pin_quick_chat_to_bottom(&mut self) {
        self.quick_chat_stick_to_bottom = true;
        self.quick_chat_scroll.scroll_to_bottom();
    }

    /// Follows the bottom of Quick Chat only when the user has not scrolled up.
    pub fn follow_quick_chat_bottom_if_pinned(&self) {
        if self.quick_chat_stick_to_bottom {
            self.quick_chat_scroll.scroll_to_bottom();
        }
    }

    /// Toggles expansion of a compact unified reasoning/tool activity group keyed by its anchor message ID.
    pub fn toggle_tool_group(&mut self, group_id: usize) {
        if !self.expanded_tool_groups.remove(&group_id) {
            self.expanded_tool_groups.insert(group_id);
        }
    }

    /// Toggles expansion of a collapsed system/diagnostic "Details" group.
    pub fn toggle_system_group(&mut self, group_id: usize) {
        if !self.expanded_system_groups.remove(&group_id) {
            self.expanded_system_groups.insert(group_id);
        }
    }

    /// Marks the ChangeCard with `card_id` AND every subsequent ChangeCard as restored
    /// (rewinding the timeline before an earlier turn invalidates later turns' highlights).
    /// Returns the target card's `pre_revision_id`, if present.
    pub fn mark_restored_from(&mut self, card_id: usize) -> Option<String> {
        let pos = self.change_cards.iter().position(|c| c.id == card_id)?;
        let pre_rev_id = self.change_cards[pos].pre_revision_id.clone()?;
        for card in &mut self.change_cards[pos..] {
            card.restored = true;
        }
        if let Some(active_id) = self.active_highlight_card_id
            && self.change_cards[pos..].iter().any(|c| c.id == active_id)
        {
            self.active_highlight_card_id = None;
        }
        self.turn_tick_cache.invalidate();
        Some(pre_rev_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::chat::changes::{ChangeKind, TimelineChangeRegion, TimelineChangeSummary};

    fn make_card(id: usize, pre_rev: &str, post_rev: &str, clip_id: &str) -> ChangeCardEntry {
        let summary = TimelineChangeSummary {
            modified_clips: 1,
            regions: vec![TimelineChangeRegion {
                start_sec: id as f64,
                end_sec: id as f64 + 1.0,
                kind: ChangeKind::Changed,
                track_id: Some("video-1".into()),
                clip_id: Some(clip_id.into()),
            }],
            ..Default::default()
        };
        let highlight = summary.to_highlight(Some(post_rev.into()));
        ChangeCardEntry {
            id,
            anchor_msg_id: id,
            pre_revision_id: Some(pre_rev.into()),
            post_revision_id: Some(post_rev.into()),
            title: format!("turn-{id}"),
            summary,
            highlight,
            restored: false,
        }
    }

    #[test]
    fn restoring_earlier_change_card_marks_subsequent_cards_restored_and_clears_highlight() {
        let mut st = ChatUiState::new();
        st.change_cards
            .push(make_card(1, "rev_0", "rev_1", "shot-a"));
        st.change_cards
            .push(make_card(2, "rev_1", "rev_2", "shot-b"));
        st.change_cards
            .push(make_card(3, "rev_2", "rev_3", "shot-c"));

        assert_eq!(
            st.latest_change_highlight()
                .and_then(|h| h.revision_id.as_deref()),
            Some("rev_3")
        );

        // Restoring card 2 marks cards 2 AND 3 restored, leaving card 1 active.
        assert_eq!(st.mark_restored_from(2).as_deref(), Some("rev_1"));
        assert!(!st.change_cards[0].restored);
        assert!(st.change_cards[1].restored);
        assert!(st.change_cards[2].restored);
        assert_eq!(
            st.latest_change_highlight()
                .and_then(|h| h.revision_id.as_deref()),
            Some("rev_1")
        );

        // Restoring card 1 marks all restored and clears highlight completely.
        assert_eq!(st.mark_restored_from(1).as_deref(), Some("rev_0"));
        assert!(st.latest_change_highlight().is_none());
    }

    #[test]
    fn active_highlight_card_id_switches_falls_back_and_resets_cleanly() {
        let mut st = ChatUiState::new();
        st.change_cards
            .push(make_card(1, "rev_0", "rev_1", "shot-a"));
        st.change_cards
            .push(make_card(2, "rev_1", "rev_2", "shot-b"));
        st.change_cards
            .push(make_card(3, "rev_2", "rev_3", "shot-c"));

        // Default falls back to latest non-restored card (#3)
        assert_eq!(st.active_change_highlight_card_id(), Some(3));
        assert_eq!(
            st.latest_change_highlight()
                .and_then(|h| h.revision_id.as_deref()),
            Some("rev_3")
        );

        // Selecting card #1 switches highlight to card #1
        st.active_highlight_card_id = Some(1);
        assert_eq!(st.active_change_highlight_card_id(), Some(1));
        assert_eq!(
            st.latest_change_highlight()
                .and_then(|h| h.revision_id.as_deref()),
            Some("rev_1")
        );

        // Restoring card #3 does NOT clear active_highlight_card_id pointing at card #1
        assert_eq!(st.mark_restored_from(3).as_deref(), Some("rev_2"));
        assert_eq!(st.active_highlight_card_id, Some(1));
        assert_eq!(
            st.latest_change_highlight()
                .and_then(|h| h.revision_id.as_deref()),
            Some("rev_1")
        );

        // Selecting card #2 then restoring card #2 resets active_highlight_card_id and falls back to #1
        st.active_highlight_card_id = Some(2);
        assert_eq!(st.mark_restored_from(2).as_deref(), Some("rev_1"));
        assert_eq!(st.active_highlight_card_id, None);
        assert_eq!(st.active_change_highlight_card_id(), Some(1));
        assert_eq!(
            st.latest_change_highlight()
                .and_then(|h| h.revision_id.as_deref()),
            Some("rev_1")
        );

        // Pointing at an unknown or restored card falls back to latest valid card (#1)
        st.active_highlight_card_id = Some(999);
        assert_eq!(st.active_change_highlight_card_id(), Some(1));
        assert_eq!(
            st.latest_change_highlight()
                .and_then(|h| h.revision_id.as_deref()),
            Some("rev_1")
        );

        // clear_thread_ui resets both active_highlight_card_id and confirming_clear_chat
        st.confirming_clear_chat = true;
        st.active_highlight_card_id = Some(1);
        st.clear_thread_ui();
        assert_eq!(st.active_highlight_card_id, None);
        assert!(!st.confirming_clear_chat);
        assert!(st.latest_change_highlight().is_none());
    }

    #[test]
    fn open_session_tabs_deduplicate_cap_and_close_with_browser_neighbor_fallback() {
        let mut st = ChatUiState::new();
        let initial = st.active_session_id.clone();
        assert_eq!(st.open_tab_ids, vec![initial.clone()]);

        // Opening the active tab again does not duplicate it
        st.open_session_tab(initial.clone());
        assert_eq!(st.open_tab_ids.len(), 1);

        // Open two additional tabs
        st.open_session_tab("sess-b".into());
        st.open_session_tab("sess-c".into());
        assert_eq!(
            st.open_tab_ids,
            vec![initial.clone(), "sess-b".into(), "sess-c".into()]
        );

        // Closing an inactive tab keeps active session unchanged
        assert_eq!(st.close_session_tab("sess-b"), Some(initial.clone()));
        assert_eq!(st.open_tab_ids, vec![initial.clone(), "sess-c".into()]);

        // Closing the active tab selects the next neighbor ("sess-c")
        assert_eq!(st.close_session_tab(&initial), Some("sess-c".into()));
        st.active_session_id = "sess-c".into();
        assert_eq!(st.open_tab_ids, vec!["sess-c".to_string()]);

        // Closing the final active tab returns None (caller must create a fresh session)
        assert_eq!(st.close_session_tab("sess-c"), None);
        assert!(st.open_tab_ids.is_empty());

        // ensure_active_tab_open restores active tab and enforces cap without evicting active tab
        st.active_session_id = "sess-active".into();
        st.ensure_active_tab_open();
        assert_eq!(st.open_tab_ids, vec!["sess-active".to_string()]);

        for idx in 0..(MAX_OPEN_SESSION_TABS + 4) {
            st.open_session_tab(format!("sess-extra-{idx}"));
        }
        assert_eq!(st.open_tab_ids.len(), MAX_OPEN_SESSION_TABS);
        assert!(st.open_tab_ids.iter().any(|id| id == "sess-active"));
    }

    #[test]
    fn turn_tick_cache_hits_across_100_text_deltas_and_invalidates_immediately() {
        use crate::chat_composer::ChatComposerState;
        use viva_acp::AcpStreamEvent;

        let mut chat = ChatComposerState::new(Vec::new());
        let mut st = ChatUiState::new();

        chat.push_user("fx", "Turn 1: trim pauses");
        chat.begin_assistant_stream("fx CLI");
        let first_asst_id = chat.active_stream_msg_id.expect("active stream id");
        chat.apply_stream_event(AcpStreamEvent::TextDelta("Trimmed 2 pauses.".into()));

        let mut first_card = make_card(1, "rev_0", "rev_1", "shot-a");
        first_card.anchor_msg_id = first_asst_id;
        st.set_change_cards(vec![first_card]);

        // Start a streaming turn #2.
        chat.push_user("fx", "Turn 2: analyze pacing");
        chat.begin_assistant_stream("fx CLI");
        let second_asst_id = chat.active_stream_msg_id.expect("second stream id");

        let baseline = st.cached_turn_ticks(&chat.messages);
        assert_eq!(baseline.len(), 2);
        assert_eq!(st.turn_tick_cache.rebuild_count(), 1);
        assert_eq!(st.turn_tick_cache.hit_count(), 0);
        assert!(baseline[0].has_timeline_edit);
        assert!(!baseline[1].has_timeline_edit);

        // 100 consecutive assistant TextDelta appends must produce 100 O(1) cache hits
        // returning the exact same Arc<Vec<TurnTickItem>> pointer.
        for i in 0..100 {
            chat.apply_stream_event(AcpStreamEvent::TextDelta(format!("token-{i} ")));
            let cached = st.cached_turn_ticks(&chat.messages);
            assert!(
                Arc::ptr_eq(&baseline, &cached),
                "expected O(1) TurnTickCache hit on TextDelta #{i}"
            );
        }
        assert_eq!(st.turn_tick_cache.rebuild_count(), 1);
        assert_eq!(st.turn_tick_cache.hit_count(), 100);

        // Pushing a new User message immediately invalidates & rebuilds the cache.
        chat.push_user("fx", "Turn 3: add film grain");
        let after_user = st.cached_turn_ticks(&chat.messages);
        assert!(!Arc::ptr_eq(&baseline, &after_user));
        assert_eq!(after_user.len(), 3);
        assert_eq!(st.turn_tick_cache.rebuild_count(), 2);

        // Adding a new ChangeCard immediately invalidates & flags turn #2 as edited.
        let mut second_card = make_card(2, "rev_1", "rev_2", "shot-b");
        second_card.anchor_msg_id = second_asst_id;
        st.change_cards.push(second_card);
        let after_card = st.cached_turn_ticks(&chat.messages);
        assert!(!Arc::ptr_eq(&after_user, &after_card));
        assert!(after_card[1].has_timeline_edit);
        assert!(after_card[1].is_active_highlight);
        assert_eq!(st.turn_tick_cache.rebuild_count(), 3);

        // mark_restored_from explicitly clears the cached key and updates edit/highlight flags.
        assert_eq!(st.mark_restored_from(2).as_deref(), Some("rev_1"));
        assert!(st.turn_tick_cache.cached_key().is_none());
        let after_restore = st.cached_turn_ticks(&chat.messages);
        assert!(!after_restore[1].has_timeline_edit);
        assert!(after_restore[0].is_active_highlight);
        assert_eq!(st.turn_tick_cache.rebuild_count(), 4);

        // clear_thread_ui resets visible_message_limit and invalidates the cache.
        st.visible_message_limit = DEFAULT_VISIBLE_CHAT_MESSAGES * 3;
        st.clear_thread_ui();
        assert!(st.turn_tick_cache.cached_key().is_none());
        assert_eq!(st.visible_message_limit, DEFAULT_VISIBLE_CHAT_MESSAGES);
        let after_clear = st.cached_turn_ticks(&[]);
        assert!(after_clear.is_empty());
        assert_eq!(st.turn_tick_cache.rebuild_count(), 5);
    }

    #[test]
    fn message_windowing_computes_start_and_expands_for_earlier_turn_tick() {
        use crate::chat_composer::ChatMessageMeta;

        assert_eq!(
            compute_visible_window_start(6, DEFAULT_VISIBLE_CHAT_MESSAGES),
            0
        );
        assert_eq!(
            compute_visible_window_start(80, DEFAULT_VISIBLE_CHAT_MESSAGES),
            0
        );
        assert_eq!(
            compute_visible_window_start(150, DEFAULT_VISIBLE_CHAT_MESSAGES),
            70
        );

        let messages: Vec<ChatMessage> = (1..=150)
            .map(|id| ChatMessage {
                id,
                role: if id % 2 == 1 {
                    ChatMessageRole::User
                } else {
                    ChatMessageRole::Assistant
                },
                header: String::new(),
                body: format!("message {id}"),
                streaming: false,
                meta: ChatMessageMeta::None,
            })
            .collect();

        let mut st = ChatUiState::new();
        assert_eq!(st.visible_message_limit, DEFAULT_VISIBLE_CHAT_MESSAGES);

        // Message #100 is already inside [70..150] -> no expansion needed.
        assert!(!st.ensure_message_visible(&messages, 100));
        assert_eq!(st.visible_message_limit, DEFAULT_VISIBLE_CHAT_MESSAGES);

        // Message #21 (index 20 < window_start 70) expands limit to 130 so window_start == 20.
        assert!(st.ensure_message_visible(&messages, 21));
        assert_eq!(st.visible_message_limit, 130);
        let new_start = compute_visible_window_start(messages.len(), st.visible_message_limit);
        assert_eq!(new_start, 20);
        assert_eq!(messages[new_start].id, 21);

        // Navigating to an even earlier message (#1, index 0) expands to full history.
        assert!(st.ensure_message_visible(&messages, 1));
        assert_eq!(st.visible_message_limit, 150);
        assert_eq!(
            compute_visible_window_start(messages.len(), st.visible_message_limit),
            0
        );
    }

    #[test]
    fn turn_aware_windowing_never_hides_user_prompt_behind_500_tool_rows() {
        use crate::chat_composer::ChatMessageMeta;

        let mut messages = Vec::new();
        messages.push(ChatMessage {
            id: 1,
            role: ChatMessageRole::User,
            header: String::new(),
            body: "Summarize singee".into(),
            streaming: false,
            meta: ChatMessageMeta::None,
        });
        for i in 0..500 {
            messages.push(ChatMessage {
                id: 2 + i,
                role: ChatMessageRole::Tool,
                header: String::new(),
                body: format!("Running step {i}"),
                streaming: false,
                meta: ChatMessageMeta::None,
            });
        }
        messages.push(ChatMessage {
            id: 502,
            role: ChatMessageRole::Assistant,
            header: String::new(),
            body: "Done!".into(),
            streaming: false,
            meta: ChatMessageMeta::None,
        });

        // Even with a tight limit of 2 logical items, all 500 tool rows count as 1 logical item
        // and the window snaps back to include the owning User prompt at index 0.
        assert_eq!(compute_visible_window_start_turn_aware(&messages, 2), 0);
        assert_eq!(
            compute_visible_window_start_turn_aware(&messages, DEFAULT_VISIBLE_CHAT_MESSAGES),
            0
        );
    }

    #[test]
    fn sticky_bottom_scroll_math_handles_upward_unpin_and_downward_repin() {
        // Non-scrollable content stays pinned.
        assert_eq!(scroll_distance_from_bottom_px(0.0, 0.0), 0.0);
        assert!(is_scroll_near_bottom(0.0, 0.0));
        assert!(next_sticky_bottom_after_wheel(true, 0.0, 0.0, 80.0));

        // Scrollable content (max_offset = 600px) pinned at bottom (offset = -600px).
        assert_eq!(scroll_distance_from_bottom_px(-600.0, 600.0), 0.0);
        assert!(is_scroll_near_bottom(-600.0, 600.0));

        // Tiny jitter within threshold keeps sticky bottom engaged.
        assert!(next_sticky_bottom_after_wheel(true, -600.0, 600.0, 12.0));

        // Scrolling UP past 32px threshold disengages sticky bottom (whether before or after offset mutation).
        assert!(!next_sticky_bottom_after_wheel(true, -600.0, 600.0, 64.0));
        assert!(!next_sticky_bottom_after_wheel(true, -536.0, 600.0, 64.0));

        // Scrolling DOWN while still far from bottom stays unpinned.
        assert!(!next_sticky_bottom_after_wheel(false, -300.0, 600.0, -50.0));

        // Scrolling DOWN into the bottom 32px band re-engages sticky bottom.
        assert!(next_sticky_bottom_after_wheel(false, -550.0, 600.0, -40.0));
        assert!(next_sticky_bottom_after_wheel(false, -590.0, 600.0, -40.0));
    }

    #[test]
    fn queued_prompts_prioritize_steer_promote_remove_and_clear_cleanly() {
        let mut st = ChatUiState::new();
        let q1 = st.enqueue_prompt("full-q1".into(), "Queue 1".into(), false);
        let q2 = st.enqueue_prompt("full-q2".into(), "Queue 2".into(), false);
        let s1 = st.enqueue_prompt("full-s1".into(), "Steer 1".into(), true);
        let s2 = st.enqueue_prompt("full-s2".into(), "Steer 2".into(), true);

        // Steer prompts run ahead of non-interrupting queued prompts while keeping FIFO order.
        let order: Vec<(usize, bool)> = st
            .queued_prompts
            .iter()
            .map(|q| (q.id, q.steer_now))
            .collect();
        assert_eq!(
            order,
            vec![(s1, true), (s2, true), (q1, false), (q2, false)]
        );
        assert!(st.has_pending_steer_prompt());

        // Promote q2 to steer -> moves right after existing steer items, ahead of q1.
        assert!(st.promote_queued_prompt_to_steer(q2));
        let order_after_promote: Vec<(usize, bool)> = st
            .queued_prompts
            .iter()
            .map(|q| (q.id, q.steer_now))
            .collect();
        assert_eq!(
            order_after_promote,
            vec![(s1, true), (s2, true), (q2, true), (q1, false)]
        );

        // Remove s2 and pop head -> s1 then q2.
        assert!(st.remove_queued_prompt(s2));
        assert!(!st.remove_queued_prompt(999));
        assert_eq!(st.pop_next_queued_prompt().map(|q| q.id), Some(s1));
        assert_eq!(st.pop_next_queued_prompt().map(|q| q.id), Some(q2));
        assert!(!st.has_pending_steer_prompt());

        // clear_thread_ui drains remaining queued prompts and pending_steer_cancel.
        st.pending_steer_cancel = true;
        st.clear_thread_ui();
        assert!(st.queued_prompts.is_empty());
        assert!(!st.pending_steer_cancel);

        // queue_pending_config_update deduplicates by config_id while preserving latest value.
        st.queue_pending_config_update("model".into(), "m1".into());
        st.queue_pending_config_update("effort".into(), "high".into());
        st.queue_pending_config_update("model".into(), "m2".into());
        assert_eq!(
            st.pending_config_updates,
            vec![
                ("model".into(), "m2".into()),
                ("effort".into(), "high".into()),
            ]
        );
    }

    #[test]
    fn tab_reorder_bulk_close_cycling_and_unread_status_work_cleanly() {
        let mut st = ChatUiState::new();
        st.active_session_id = "s1".into();
        st.open_tab_ids = vec!["s1".into(), "s2".into(), "s3".into(), "s4".into()];

        // Cycling wraps in both directions
        assert_eq!(st.cycle_tab_target(1).as_deref(), Some("s2"));
        assert_eq!(st.cycle_tab_target(-1).as_deref(), Some("s4"));

        // Reorder s4 onto s2 -> [s1, s4, s2, s3]
        assert!(st.reorder_open_tab("s4", "s2"));
        assert_eq!(st.open_tab_ids, vec!["s1", "s4", "s2", "s3"]);
        assert!(!st.reorder_open_tab("s2", "s2"));

        // Unread status ignores active session even if present in set
        st.unread_completed_sessions.insert("s1".into());
        st.unread_completed_sessions.insert("s4".into());
        assert!(!st.is_session_unread("s1"));
        assert!(st.is_session_unread("s4"));
        assert!(st.is_session_busy("s1", true));
        assert!(!st.is_session_busy("s4", true));

        // Close tabs to the right of s4 -> removes s2, s3
        let closed_right = st.close_tabs_to_right("s4");
        assert_eq!(closed_right, vec!["s2", "s3"]);
        assert_eq!(st.open_tab_ids, vec!["s1", "s4"]);

        // Close other tabs keeping s4 -> removes s1
        let closed_others = st.close_other_tabs("s4");
        assert_eq!(closed_others, vec!["s1"]);
        assert_eq!(st.open_tab_ids, vec!["s4"]);
        assert_eq!(st.cycle_tab_target(1), None);
    }
}
