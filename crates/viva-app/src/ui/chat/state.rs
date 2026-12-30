//! Mutable UI state owned by the chat column and centered empty-project composer.

use gpui::{Entity, ScrollHandle, Subscription};
use gpui_component::input::TextareaState;
use std::collections::HashSet;
use viva_timeline::TimelineDocument;

use super::changes::{ChangeCardEntry, TimelineChangeHighlight};
use super::mentions::{ActiveTrigger, ContextChipItem};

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
    /// Snapshot captured when the active ACP turn was dispatched.
    pub pending_turn: Option<PendingTurnSnapshot>,
    /// Live stage label for the active thinking indicator.
    pub thinking_stage: ThinkingStage,
    /// Turn anchor message IDs whose compact tool-step groups are expanded.
    pub expanded_tool_groups: HashSet<usize>,
    /// System/diagnostic message group IDs that are expanded (collapsed by default).
    pub expanded_system_groups: HashSet<usize>,
    /// Whether the inline agent picker popover/row is expanded.
    pub show_agent_picker: bool,
    /// Scroll handle for auto-scrolling the chat thread.
    pub thread_scroll: ScrollHandle,
    next_card_id: usize,
}

impl Default for ChatUiState {
    fn default() -> Self {
        Self::new()
    }
}

impl ChatUiState {
    pub fn new() -> Self {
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
            pending_turn: None,
            thinking_stage: ThinkingStage::default(),
            expanded_tool_groups: HashSet::new(),
            expanded_system_groups: HashSet::new(),
            show_agent_picker: false,
            thread_scroll: ScrollHandle::new(),
            next_card_id: 1,
        }
    }

    pub fn alloc_card_id(&mut self) -> usize {
        let id = self.next_card_id;
        self.next_card_id += 1;
        id
    }

    /// Returns the `TimelineChangeHighlight` for the latest non-restored ChangeCard, if any.
    pub fn latest_change_highlight(&self) -> Option<&TimelineChangeHighlight> {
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
        self.expanded_tool_groups.clear();
        self.expanded_system_groups.clear();
        self.pending_turn = None;
        self.thinking_stage = ThinkingStage::Thinking;
    }

    /// Toggles expansion of a compact tool-call group keyed by its anchor message ID.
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
}
