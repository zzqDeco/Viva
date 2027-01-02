//! Left-rail drawers (`Assets`, `Documents`, `Compositions`, `Effects & Transitions`, `AI Tools`),
//! Source Monitor surface, Markdown Document Editor surface, and Compact Effect Picker.

pub mod ai_models;
pub mod assets;
pub mod catalog;
pub mod compositions;
pub mod documents;
pub mod effects;

pub use assets::{
    AssetUiMeta, assets_meta_path, generate_asset_frame_at_time, generate_asset_thumbnail_frame,
    load_assets_meta, save_assets_meta,
};
pub use catalog::{
    AI_GROUP_FILTERS, AiToolAvailability, AssetKind, AssetViewMode, DrawerTab, EFFECT_FILTERS,
    EFFECT_QUICK_PRESETS, ai_capability_desc_i18n_key, ai_capability_i18n_key, ai_capability_icon,
    ai_group_i18n_key, ai_operator_i18n_keys, ai_operator_matches_query, asset_matches_query,
    check_operator_availability, classify_asset_kind, effect_category_i18n_key,
    effect_category_icon, effect_filter_i18n_key, effect_matches_query, format_duration_compact,
    is_supported_media_file, localized_effect_title, localized_operator_copy,
};
pub use compositions::{SequenceSummary, read_sequence_summary};
pub use documents::{
    ProjectDocCategory, ProjectDocEntry, create_project_document, normalize_doc_rel_path,
    save_project_document, scan_project_documents,
};

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use gpui::{
    Bounds, Context, Entity, FocusHandle, IntoElement, Pixels, RenderImage, Subscription, Window,
};
use gpui_component::VirtualListScrollHandle;
use gpui_component::input::{InputState, TextareaState};
use parking_lot::Mutex;

use crate::workbench::{CoreAiGroupFilter, EffectFilter, VivaWorkbench};

/// Active center workspace surface hosted inside the Koda workbench stage.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CenterSurface {
    #[default]
    Composition,
    AssetPreview {
        asset_id: String,
    },
    DocumentEditor {
        rel_path: String,
    },
}

/// Drag payload produced when dragging an asset from the Assets drawer onto the timeline.
#[derive(Debug, Clone)]
pub struct DraggedAsset {
    pub asset_id: String,
    pub display_name: String,
    pub media_path: String,
    pub duration_sec: f64,
}

/// Drag payload produced when dragging an effect from the Effects drawer onto a timeline clip.
#[derive(Debug, Clone)]
pub struct DraggedEffect {
    pub effect_id: String,
    pub name: String,
}

/// UI state owned by the drawers subsystem, stored as a single field on `VivaWorkbench`.
pub struct DrawersUiState {
    pub active_center_surface: CenterSurface,

    pub asset_view_mode: AssetViewMode,
    pub asset_drag_over: bool,
    pub assets_scroll_handle: VirtualListScrollHandle,
    pub assets_input: Option<Entity<InputState>>,
    pub assets_input_sub: Option<Subscription>,
    pub assets_input_focus: Option<FocusHandle>,
    pub assets_search_query: String,
    pub assets_meta_project_root: Option<PathBuf>,
    pub assets_meta: HashMap<String, AssetUiMeta>,
    pub assets_only_liked: bool,
    pub asset_thumbs: HashMap<String, Arc<RenderImage>>,
    pub asset_thumb_inflight: HashSet<String>,
    pub source_monitor_time_sec: f64,
    pub source_monitor_frame: Option<(String, i64, Arc<RenderImage>)>,
    pub source_monitor_inflight: Option<(String, i64)>,
    pub source_monitor_scrubbing: bool,
    pub source_monitor_scrub_bounds: Arc<Mutex<Option<Bounds<Pixels>>>>,

    pub doc_files: Vec<ProjectDocEntry>,
    pub doc_files_project_root: Option<PathBuf>,
    pub doc_scroll_handle: VirtualListScrollHandle,
    pub doc_editor_state: Option<Entity<TextareaState>>,
    pub doc_editor_sub: Option<Subscription>,
    pub doc_editor_focus: Option<FocusHandle>,
    pub doc_editor_loaded_path: Option<String>,
    pub doc_editor_saved_snapshot: String,
    pub doc_editor_dirty: bool,
    pub doc_editor_status: Option<String>,
    /// Deferred disk text loaded off-render when AI/external tools update the currently open doc
    /// while the user has no unsaved edits (applied with `&mut Window` on the next render pass).
    pub doc_editor_pending_reload_text: Option<String>,
    /// `true` when the open document changed on disk while the user has unsaved manual edits.
    pub doc_editor_disk_conflict: bool,
    pub doc_create_open: bool,
    pub doc_create_input: Option<Entity<InputState>>,
    pub doc_create_sub: Option<Subscription>,
    pub doc_create_focus: Option<FocusHandle>,

    pub comps_scroll_handle: VirtualListScrollHandle,

    pub effects_scroll_handle: VirtualListScrollHandle,
    pub effects_input: Option<Entity<InputState>>,
    pub effects_input_sub: Option<Subscription>,
    pub effects_input_focus: Option<FocusHandle>,
    pub effects_search_query: String,
    pub effects_filter: EffectFilter,
    pub effects_hovered_id: Option<String>,

    pub compact_effect_query: String,
    pub compact_effect_input: Option<Entity<InputState>>,
    pub compact_effect_sub: Option<Subscription>,
    pub compact_effect_focus: Option<FocusHandle>,
    pub compact_effect_filter: EffectFilter,
    pub compact_effect_scroll_handle: VirtualListScrollHandle,

    pub ai_scroll_handle: VirtualListScrollHandle,
    pub ai_input: Option<Entity<InputState>>,
    pub ai_input_sub: Option<Subscription>,
    pub ai_input_focus: Option<FocusHandle>,
    pub ai_search_query: String,
    pub ai_group_filter: CoreAiGroupFilter,
    pub ai_show_legacy_aliases: bool,
    pub ai_started_at: Option<Instant>,
    pub ai_cancelled_model_id: Option<String>,
}

impl Default for DrawersUiState {
    fn default() -> Self {
        Self {
            active_center_surface: CenterSurface::Composition,
            asset_view_mode: AssetViewMode::Grid,
            asset_drag_over: false,
            assets_scroll_handle: VirtualListScrollHandle::new(),
            assets_input: None,
            assets_input_sub: None,
            assets_input_focus: None,
            assets_search_query: String::new(),
            assets_meta_project_root: None,
            assets_meta: HashMap::new(),
            assets_only_liked: false,
            asset_thumbs: HashMap::new(),
            asset_thumb_inflight: HashSet::new(),
            source_monitor_time_sec: 0.0,
            source_monitor_frame: None,
            source_monitor_inflight: None,
            source_monitor_scrubbing: false,
            source_monitor_scrub_bounds: Arc::new(Mutex::new(None)),
            doc_files: Vec::new(),
            doc_files_project_root: None,
            doc_scroll_handle: VirtualListScrollHandle::new(),
            doc_editor_state: None,
            doc_editor_sub: None,
            doc_editor_focus: None,
            doc_editor_loaded_path: None,
            doc_editor_saved_snapshot: String::new(),
            doc_editor_dirty: false,
            doc_editor_status: None,
            doc_editor_pending_reload_text: None,
            doc_editor_disk_conflict: false,
            doc_create_open: false,
            doc_create_input: None,
            doc_create_sub: None,
            doc_create_focus: None,
            comps_scroll_handle: VirtualListScrollHandle::new(),
            effects_scroll_handle: VirtualListScrollHandle::new(),
            effects_input: None,
            effects_input_sub: None,
            effects_input_focus: None,
            effects_search_query: String::new(),
            effects_filter: EffectFilter::All,
            effects_hovered_id: None,
            compact_effect_query: String::new(),
            compact_effect_input: None,
            compact_effect_sub: None,
            compact_effect_focus: None,
            compact_effect_filter: EffectFilter::All,
            compact_effect_scroll_handle: VirtualListScrollHandle::new(),
            ai_scroll_handle: VirtualListScrollHandle::new(),
            ai_input: None,
            ai_input_sub: None,
            ai_input_focus: None,
            ai_search_query: String::new(),
            ai_group_filter: CoreAiGroupFilter::All,
            ai_show_legacy_aliases: false,
            ai_started_at: None,
            ai_cancelled_model_id: None,
        }
    }
}

impl VivaWorkbench {
    /// Returns `true` when any drawer search field, document editor, document creation input,
    /// or compact effect picker search input owns keyboard focus so global hotkeys never hijack typing.
    #[allow(dead_code)]
    pub(crate) fn is_drawer_or_doc_input_focused(&self, window: &Window) -> bool {
        self.drawers_ui
            .assets_input_focus
            .as_ref()
            .is_some_and(|fh| fh.is_focused(window))
            || self
                .drawers_ui
                .effects_input_focus
                .as_ref()
                .is_some_and(|fh| fh.is_focused(window))
            || self
                .drawers_ui
                .ai_input_focus
                .as_ref()
                .is_some_and(|fh| fh.is_focused(window))
            || self
                .drawers_ui
                .doc_editor_focus
                .as_ref()
                .is_some_and(|fh| fh.is_focused(window))
            || self
                .drawers_ui
                .doc_create_focus
                .as_ref()
                .is_some_and(|fh| fh.is_focused(window))
            || self
                .drawers_ui
                .compact_effect_focus
                .as_ref()
                .is_some_and(|fh| fh.is_focused(window))
    }

    /// Mount entrypoint used by `shell`'s `AppShell` slide-out drawer host.
    pub(crate) fn render_drawer(
        &mut self,
        tab: DrawerTab,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        match tab {
            DrawerTab::Assets => self.render_assets_drawer(window, cx).into_any_element(),
            DrawerTab::Documents => self.render_documents_drawer(window, cx).into_any_element(),
            DrawerTab::Compositions => self
                .render_compositions_drawer(window, cx)
                .into_any_element(),
            DrawerTab::Effects => self.render_effects_drawer(window, cx).into_any_element(),
            DrawerTab::AiModels => self.render_ai_models_drawer(window, cx).into_any_element(),
        }
    }
}
