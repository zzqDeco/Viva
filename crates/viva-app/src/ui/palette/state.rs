//! Pure state machine for the ⌘K Command Palette overlay (selection, filtering, recents, and
//! keyboard navigation). Headless and unit-testable.

use super::catalog::{
    AppActionId, CatalogEntry, CatalogLocale, CatalogPayload, PaletteFilter, ProjectContext,
    ScoredCatalogEntry, SlashCommandId, StaticCatalog,
};

use gpui::{Entity, Subscription};
use gpui_component::input::InputState;

const MAX_RECENT_IDS: usize = 12;
const DEFAULT_RESULT_LIMIT: usize = 60;

/// Action emitted when the user activates an entry or triggers "Send to Assistant".
#[derive(Debug, Clone, PartialEq)]
pub enum PaletteAction {
    RunAppAction(AppActionId),
    ApplyEffect(String),
    ApplyLutPreset(String),
    RunCoreAi(String),
    RunSlashCommand(SlashCommandId),
    JumpToTime(f64),
    SelectClip(String),
    SelectAsset(String),
    SendToAgent {
        entry_id: String,
        title: String,
        insert_text: String,
        prompt: String,
    },
}

/// Persistent UI state for the global ⌘K Command Palette (one field on `VivaWorkbench`).
pub struct PaletteState {
    pub is_open: bool,
    pub query: String,
    pub filter: PaletteFilter,
    pub selected_idx: usize,
    pub recent_ids: Vec<String>,
    pub locale: CatalogLocale,
    pub results: Vec<ScoredCatalogEntry>,
    /// Native `gpui-component` search input entity providing full CJK IME preedit/commit support.
    pub search_input: Option<Entity<InputState>>,
    /// Event subscription syncing `search_input` changes and Enter/Shift+Enter activation.
    pub search_input_sub: Option<Subscription>,
    /// Last placeholder text applied to `search_input` so runtime locale switches update live.
    pub last_placeholder: Option<String>,
    catalog: StaticCatalog,
}

impl Default for PaletteState {
    fn default() -> Self {
        Self::new(CatalogLocale::En)
    }
}

impl PaletteState {
    pub fn new(locale: CatalogLocale) -> Self {
        Self {
            is_open: false,
            query: String::new(),
            filter: PaletteFilter::All,
            selected_idx: 0,
            recent_ids: Vec::new(),
            locale,
            results: Vec::new(),
            search_input: None,
            search_input_sub: None,
            last_placeholder: None,
            catalog: StaticCatalog::build(locale),
        }
    }

    /// Rebuilds the cached static catalog if the active locale changed.
    pub fn sync_locale(&mut self, locale: CatalogLocale, project: &ProjectContext) {
        if self.locale != locale {
            self.locale = locale;
            self.catalog = StaticCatalog::build(locale);
            if self.is_open {
                self.refresh(project);
            }
        }
    }

    /// Provides read access to the underlying searchable catalog.
    pub const fn catalog(&self) -> &StaticCatalog {
        &self.catalog
    }

    /// Opens the palette, clears the query, and refreshes results against the live project.
    pub fn open(&mut self, project: &ProjectContext) {
        self.is_open = true;
        self.query.clear();
        self.filter = PaletteFilter::All;
        self.selected_idx = 0;
        self.refresh(project);
    }

    /// Closes the palette.
    pub fn close(&mut self) {
        self.is_open = false;
    }

    /// Toggles open/closed state.
    pub fn toggle(&mut self, project: &ProjectContext) {
        if self.is_open {
            self.close();
        } else {
            self.open(project);
        }
    }

    /// Replaces the search query and refreshes ranked results.
    pub fn set_query(&mut self, query: String, project: &ProjectContext) {
        self.query = query;
        self.selected_idx = 0;
        self.refresh(project);
    }

    /// Appends text to the search query (used by simple key input fallback).
    pub fn push_str(&mut self, text: &str, project: &ProjectContext) {
        self.query.push_str(text);
        self.selected_idx = 0;
        self.refresh(project);
    }

    /// Removes the last Unicode scalar from the search query.
    pub fn pop_char(&mut self, project: &ProjectContext) {
        self.query.pop();
        self.selected_idx = 0;
        self.refresh(project);
    }

    /// Selects a specific category filter pill and refreshes results.
    pub fn set_filter(&mut self, filter: PaletteFilter, project: &ProjectContext) {
        self.filter = filter;
        self.selected_idx = 0;
        self.refresh(project);
    }

    /// Cycles to the next (or previous) category filter tab.
    pub fn cycle_filter(&mut self, forward: bool, project: &ProjectContext) {
        let len = PaletteFilter::ALL.len();
        let cur = PaletteFilter::ALL
            .iter()
            .position(|f| *f == self.filter)
            .unwrap_or(0);
        let next = if forward {
            (cur + 1) % len
        } else {
            (cur + len - 1) % len
        };
        self.set_filter(PaletteFilter::ALL[next], project);
    }

    /// Recomputes ranked results from the current query, filter, recents, and project context.
    pub fn refresh(&mut self, project: &ProjectContext) {
        self.results = self.catalog.search(
            &self.query,
            self.filter,
            project,
            &self.recent_ids,
            DEFAULT_RESULT_LIMIT,
        );
        if self.results.is_empty() {
            self.selected_idx = 0;
        } else if self.selected_idx >= self.results.len() {
            self.selected_idx = self.results.len() - 1;
        }
    }

    /// Moves keyboard selection up or down with wrap-around.
    pub fn move_selection(&mut self, delta: isize) {
        let len = self.results.len();
        if len == 0 {
            self.selected_idx = 0;
            return;
        }
        let next = (self.selected_idx as isize + delta).rem_euclid(len as isize);
        self.selected_idx = next as usize;
    }

    /// Returns the currently highlighted result entry, if any.
    pub fn selected_entry(&self) -> Option<&CatalogEntry> {
        self.results.get(self.selected_idx).map(|s| &s.entry)
    }

    /// Activates the currently selected entry (primary action) and closes the palette.
    pub fn activate_selected(&mut self) -> Option<PaletteAction> {
        self.activate_index(self.selected_idx)
    }

    /// Activates the entry at `idx` (primary action) and closes the palette.
    pub fn activate_index(&mut self, idx: usize) -> Option<PaletteAction> {
        let entry = self.results.get(idx)?.entry.clone();
        self.record_recent(&entry.id);
        self.is_open = false;
        Some(primary_action_for(&entry))
    }

    /// Triggers the secondary "Send to Assistant" action on the currently selected entry.
    pub fn send_selected_to_agent(&mut self) -> Option<PaletteAction> {
        self.send_index_to_agent(self.selected_idx)
    }

    /// Triggers the secondary "Send to Assistant" action on the entry at `idx`.
    pub fn send_index_to_agent(&mut self, idx: usize) -> Option<PaletteAction> {
        let entry = self.results.get(idx)?.entry.clone();
        self.record_recent(&entry.id);
        self.is_open = false;
        let prompt = entry
            .prompt_template
            .clone()
            .unwrap_or_else(|| entry.insert_text.clone());
        Some(PaletteAction::SendToAgent {
            entry_id: entry.id,
            title: entry.title,
            insert_text: entry.insert_text,
            prompt,
        })
    }

    fn record_recent(&mut self, id: &str) {
        self.recent_ids.retain(|existing| existing != id);
        self.recent_ids.insert(0, id.to_string());
        if self.recent_ids.len() > MAX_RECENT_IDS {
            self.recent_ids.truncate(MAX_RECENT_IDS);
        }
    }
}

fn primary_action_for(entry: &CatalogEntry) -> PaletteAction {
    match &entry.payload {
        CatalogPayload::Action(id) => PaletteAction::RunAppAction(*id),
        CatalogPayload::Effect { effect_id } | CatalogPayload::Transition { effect_id } => {
            PaletteAction::ApplyEffect(effect_id.clone())
        }
        CatalogPayload::LutPreset(preset) => PaletteAction::ApplyLutPreset(preset.clone()),
        CatalogPayload::AiCapability { operator_id } => {
            PaletteAction::RunCoreAi(operator_id.clone())
        }
        CatalogPayload::SlashCommand(id) => PaletteAction::RunSlashCommand(*id),
        CatalogPayload::Clip { clip_id, .. } => PaletteAction::SelectClip(clip_id.clone()),
        CatalogPayload::Asset { asset_id, .. } => PaletteAction::SelectAsset(asset_id.clone()),
        CatalogPayload::Marker { time_sec, .. }
        | CatalogPayload::Transcript { time_sec, .. }
        | CatalogPayload::Time { time_sec } => PaletteAction::JumpToTime(*time_sec),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::palette::catalog::ProjectTranscriptRef;

    #[test]
    fn open_navigate_activate_and_recents() {
        let project = ProjectContext::default();
        let mut state = PaletteState::new(CatalogLocale::En);
        assert!(!state.is_open);

        state.open(&project);
        assert!(state.is_open);
        assert!(!state.results.is_empty());

        let total = state.results.len();
        state.move_selection(-1);
        assert_eq!(state.selected_idx, total - 1);
        state.move_selection(1);
        assert_eq!(state.selected_idx, 0);

        state.set_query("export".into(), &project);
        let action = state.activate_selected().expect("activates top result");
        assert!(!state.is_open);
        assert!(!state.recent_ids.is_empty());
        assert!(matches!(
            action,
            PaletteAction::RunSlashCommand(SlashCommandId::Export)
                | PaletteAction::RunAppAction(AppActionId::ExportMp4)
        ));
    }

    #[test]
    fn send_to_agent_returns_insert_text_and_prompt() {
        let project = ProjectContext::default();
        let mut state = PaletteState::new(CatalogLocale::En);
        state.open(&project);
        state.set_query("blur".into(), &project);
        state.set_filter(PaletteFilter::Effects, &project);
        let act = state.send_selected_to_agent().expect("send to agent works");
        match act {
            PaletteAction::SendToAgent {
                insert_text,
                prompt,
                ..
            } => {
                assert!(insert_text.starts_with("@effect:"));
                assert!(!prompt.is_empty());
            }
            other => panic!("unexpected action: {other:?}"),
        }
    }

    #[test]
    fn cycle_filter_wraps_both_directions() {
        let project = ProjectContext::default();
        let mut state = PaletteState::new(CatalogLocale::En);
        state.open(&project);
        state.cycle_filter(false, &project);
        assert_eq!(state.filter, PaletteFilter::Commands);
        state.cycle_filter(true, &project);
        assert_eq!(state.filter, PaletteFilter::All);
    }

    #[test]
    fn activating_transcript_jumps_to_spoken_timestamp() {
        let project = ProjectContext {
            transcripts: vec![ProjectTranscriptRef {
                id: "obs_42".into(),
                asset_id: "aroll-01".into(),
                asset_name: "opening-aroll.mp4".into(),
                text: "Release Metal 120Hz performance".into(),
                start_sec: 7.25,
                end_sec: 10.0,
                speaker: Some("S1".into()),
            }],
            ..ProjectContext::default()
        };
        let mut state = PaletteState::new(CatalogLocale::En);
        state.open(&project);
        state.set_query("120Hz".into(), &project);
        let action = state
            .activate_selected()
            .expect("activates matching transcript line");
        assert_eq!(action, PaletteAction::JumpToTime(7.25));
    }

    #[test]
    fn activating_lut_preset_emits_apply_lut_preset() {
        let project = ProjectContext::default();
        let mut state = PaletteState::new(CatalogLocale::En);
        state.open(&project);
        state.set_query("slog3".into(), &project);
        let action = state.activate_selected().expect("activates Sony S-Log3");
        assert_eq!(action, PaletteAction::ApplyLutPreset("sdr-sony".into()));

        state.open(&project);
        state.set_query("flog2".into(), &project);
        let action2 = state
            .activate_selected()
            .expect("activates Fujifilm F-Log2");
        assert_eq!(action2, PaletteAction::ApplyLutPreset("sdr-flog2".into()));
    }

    #[test]
    fn chinese_effect_query_activates_gaussian_blur() {
        let project = ProjectContext::default();
        let mut state = PaletteState::new(CatalogLocale::ZhCn);
        state.open(&project);
        state.set_filter(PaletteFilter::Effects, &project);
        state.set_query("高斯".into(), &project);
        let idx = state
            .results
            .iter()
            .position(|r| r.entry.id == "effect:builtin.gaussian-blur@1")
            .expect("gaussian blur appears for 高斯");
        let action = state.activate_index(idx).expect("activates gaussian blur");
        assert_eq!(
            action,
            PaletteAction::ApplyEffect("builtin.gaussian-blur@1".into())
        );
    }
}
