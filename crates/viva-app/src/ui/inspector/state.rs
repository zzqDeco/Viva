//! State types for the contextual clip Inspector.

use std::collections::{BTreeSet, HashMap};
use std::fmt;

use gpui::{Entity, Subscription};
use gpui_component::input::InputState;

/// Collapsible section identifiers inside the contextual Inspector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InspectorSection {
    QaReport,
    Transform,
    ColorLut,
    Audio,
    Effects,
    Captions,
    AiAnalysis,
}

impl InspectorSection {
    /// Stable ID suffix for GPUI element IDs.
    pub const fn id_key(self) -> &'static str {
        match self {
            Self::QaReport => "qa-report",
            Self::Transform => "transform",
            Self::ColorLut => "color-lut",
            Self::Audio => "audio",
            Self::Effects => "effects",
            Self::Captions => "captions",
            Self::AiAnalysis => "ai-analysis",
        }
    }
}

/// UI state stored on `VivaWorkbench` for the contextual Inspector panel.
pub struct InspectorUiState {
    /// When the user closes the Inspector, we remember which clip was dismissed so selecting
    /// a different clip automatically re-opens the panel.
    pub dismissed_for_clip_id: Option<String>,
    /// Tracks which sections are currently collapsed.
    pub collapsed_sections: BTreeSet<InspectorSection>,
    /// Remembers the last selected clip ID observed so dismissal resets cleanly on change.
    pub last_seen_clip_id: Option<String>,
    /// Optional per-effect card collapse set keyed by `"<clip_id>:<fx_idx>"`.
    pub collapsed_effects: BTreeSet<String>,
    /// Cached live-editable string inputs for `EffectParamKind::String` and `<component>` variables.
    pub string_inputs: HashMap<String, Entity<InputState>>,
    /// Subscriptions committing edits from `string_inputs` on Enter or Blur.
    pub string_input_subs: HashMap<String, Subscription>,
}

impl fmt::Debug for InspectorUiState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InspectorUiState")
            .field("dismissed_for_clip_id", &self.dismissed_for_clip_id)
            .field("collapsed_sections", &self.collapsed_sections)
            .field("last_seen_clip_id", &self.last_seen_clip_id)
            .field("collapsed_effects", &self.collapsed_effects)
            .field("string_inputs_count", &self.string_inputs.len())
            .field("string_input_subs_count", &self.string_input_subs.len())
            .finish()
    }
}

impl Default for InspectorUiState {
    fn default() -> Self {
        let mut collapsed_sections = BTreeSet::new();
        // Start less-frequently-edited metadata sections collapsed for progressive disclosure.
        collapsed_sections.insert(InspectorSection::Captions);
        collapsed_sections.insert(InspectorSection::AiAnalysis);
        Self {
            dismissed_for_clip_id: None,
            collapsed_sections,
            last_seen_clip_id: None,
            collapsed_effects: BTreeSet::new(),
            string_inputs: HashMap::new(),
            string_input_subs: HashMap::new(),
        }
    }
}

impl InspectorUiState {
    /// Updates dismissal tracking when the timeline selection changes.
    pub fn sync_selection(&mut self, selected_clip_id: Option<&str>) {
        if self.last_seen_clip_id.as_deref() != selected_clip_id {
            if selected_clip_id.is_some()
                && self.dismissed_for_clip_id.as_deref() != selected_clip_id
            {
                self.dismissed_for_clip_id = None;
            }
            self.string_inputs.clear();
            self.string_input_subs.clear();
            self.last_seen_clip_id = selected_clip_id.map(str::to_string);
        }
    }

    /// Returns whether the Inspector slot should be mounted in the layout shell.
    pub fn is_visible(&self, selected_clip_id: Option<&str>, has_qa: bool) -> bool {
        if has_qa {
            return true;
        }
        let Some(clip_id) = selected_clip_id else {
            return false;
        };
        self.dismissed_for_clip_id.as_deref() != Some(clip_id)
    }

    /// Dismisses the Inspector for the currently selected clip.
    pub fn dismiss_for(&mut self, selected_clip_id: Option<&str>) {
        self.dismissed_for_clip_id = selected_clip_id.map(str::to_string);
    }

    /// Clears any manual dismissal (e.g. when re-opening from a command palette action).
    pub fn reopen(&mut self) {
        self.dismissed_for_clip_id = None;
    }

    /// Returns `true` when `section` is expanded.
    pub fn is_section_open(&self, section: InspectorSection) -> bool {
        !self.collapsed_sections.contains(&section)
    }

    /// Sets the expanded state of `section`.
    pub fn set_section_open(&mut self, section: InspectorSection, open: bool) {
        if open {
            self.collapsed_sections.remove(&section);
        } else {
            self.collapsed_sections.insert(section);
        }
    }

    /// Returns `true` when the effect card at `(clip_id, fx_idx)` is expanded.
    pub fn is_effect_open(&self, clip_id: &str, fx_idx: usize) -> bool {
        !self
            .collapsed_effects
            .contains(&format!("{clip_id}:{fx_idx}"))
    }

    /// Toggles the expanded state of the effect card at `(clip_id, fx_idx)`.
    pub fn toggle_effect_open(&mut self, clip_id: &str, fx_idx: usize) {
        let key = format!("{clip_id}:{fx_idx}");
        if !self.collapsed_effects.remove(&key) {
            self.collapsed_effects.insert(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visibility_follows_selection_and_dismissal() {
        let mut state = InspectorUiState::default();
        assert!(!state.is_visible(None, false));
        assert!(state.is_visible(None, true));
        assert!(state.is_visible(Some("clip-1"), false));

        state.dismiss_for(Some("clip-1"));
        assert!(!state.is_visible(Some("clip-1"), false));
        // QA report keeps the panel visible even if clip inspector was dismissed.
        assert!(state.is_visible(Some("clip-1"), true));

        // Selecting a different clip clears dismissal.
        state.sync_selection(Some("clip-2"));
        assert!(state.is_visible(Some("clip-2"), false));
    }

    #[test]
    fn section_and_effect_collapse_toggles_persist() {
        let mut state = InspectorUiState::default();
        assert!(state.is_section_open(InspectorSection::Transform));
        assert!(!state.is_section_open(InspectorSection::Captions));

        state.set_section_open(InspectorSection::Transform, false);
        state.set_section_open(InspectorSection::Captions, true);
        assert!(!state.is_section_open(InspectorSection::Transform));
        assert!(state.is_section_open(InspectorSection::Captions));

        assert!(state.is_effect_open("clip-1", 0));
        state.toggle_effect_open("clip-1", 0);
        assert!(!state.is_effect_open("clip-1", 0));
        state.toggle_effect_open("clip-1", 0);
        assert!(state.is_effect_open("clip-1", 0));
    }
}
