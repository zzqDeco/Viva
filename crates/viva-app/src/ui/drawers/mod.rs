//! Left-rail drawers (`Assets`, `Effects & Transitions`, `AI Tools`).

pub mod ai_models;
pub mod assets;
pub mod catalog;
pub mod effects;

pub use catalog::{
    AI_GROUP_FILTERS, AiToolAvailability, AssetKind, AssetViewMode, DrawerTab, EFFECT_FILTERS,
    EFFECT_QUICK_PRESETS, ai_capability_desc_i18n_key, ai_capability_i18n_key, ai_capability_icon,
    ai_group_i18n_key, ai_operator_i18n_keys, ai_operator_matches_query, asset_matches_query,
    check_operator_availability, classify_asset_kind, effect_category_i18n_key,
    effect_category_icon, effect_filter_i18n_key, effect_matches_query, format_duration_compact,
    is_supported_media_file, localized_effect_title, localized_operator_copy,
};

use std::time::Instant;

use gpui::{Context, Entity, IntoElement, Subscription, Window};
use gpui_component::VirtualListScrollHandle;
use gpui_component::input::InputState;

use crate::workbench::{CoreAiGroupFilter, EffectFilter, VivaWorkbench};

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
    pub asset_view_mode: AssetViewMode,
    pub asset_drag_over: bool,
    pub assets_scroll_handle: VirtualListScrollHandle,
    pub assets_input: Option<Entity<InputState>>,
    pub assets_input_sub: Option<Subscription>,
    pub assets_search_query: String,

    pub effects_scroll_handle: VirtualListScrollHandle,
    pub effects_input: Option<Entity<InputState>>,
    pub effects_input_sub: Option<Subscription>,
    pub effects_search_query: String,
    pub effects_filter: EffectFilter,
    pub effects_hovered_id: Option<String>,

    pub ai_scroll_handle: VirtualListScrollHandle,
    pub ai_input: Option<Entity<InputState>>,
    pub ai_input_sub: Option<Subscription>,
    pub ai_search_query: String,
    pub ai_group_filter: CoreAiGroupFilter,
    pub ai_show_legacy_aliases: bool,
    pub ai_started_at: Option<Instant>,
    pub ai_cancelled_model_id: Option<String>,
}

impl Default for DrawersUiState {
    fn default() -> Self {
        Self {
            asset_view_mode: AssetViewMode::List,
            asset_drag_over: false,
            assets_scroll_handle: VirtualListScrollHandle::new(),
            assets_input: None,
            assets_input_sub: None,
            assets_search_query: String::new(),
            effects_scroll_handle: VirtualListScrollHandle::new(),
            effects_input: None,
            effects_input_sub: None,
            effects_search_query: String::new(),
            effects_filter: EffectFilter::All,
            effects_hovered_id: None,
            ai_scroll_handle: VirtualListScrollHandle::new(),
            ai_input: None,
            ai_input_sub: None,
            ai_search_query: String::new(),
            ai_group_filter: CoreAiGroupFilter::All,
            ai_show_legacy_aliases: false,
            ai_started_at: None,
            ai_cancelled_model_id: None,
        }
    }
}

impl VivaWorkbench {
    /// Mount entrypoint used by `shell`'s `AppShell` slide-out drawer host.
    pub(crate) fn render_drawer(
        &mut self,
        tab: DrawerTab,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        match tab {
            DrawerTab::Assets => self.render_assets_drawer(window, cx).into_any_element(),
            DrawerTab::Effects => self.render_effects_drawer(window, cx).into_any_element(),
            DrawerTab::AiModels => self.render_ai_models_drawer(window, cx).into_any_element(),
        }
    }
}
