//! `AppShell` — Flova Koda 3-Column Agent-First NLE Workbench frame:
//! - Left `40px` purified `IconRail` (`Assets` / `Documents` / `Compositions`) + collapsible drawer
//! - Multi-surface Center Stage (`Composition` interactive canvas + timeline, `AssetPreview` Source
//!   Monitor + timeline, or full-height Markdown `DocumentEditor`)
//! - Dedicated Right Agent Column (100% Koda Agent Workbench, no Inspector tab stealing space)

pub mod canvas_interaction;
pub mod empty_state;
pub mod footer;
pub mod header;
pub mod icon_rail;
pub mod layout_store;
pub mod preview_stage;
pub mod project_lifecycle;
pub mod project_state;
pub mod quick_hud;
pub mod settings_modal;

pub use canvas_interaction::{
    CanvasDragState, CanvasInteractionState, CanvasToolMode, FittedVideoRect, HudPopover,
    PointToFixPendingCard, ScaleCorner, apply_clip_canvas_transform, burn_point_to_fix_rect,
    clip_canvas_rect_norm, compute_fitted_video_rect, hit_test_visual_layers,
    load_compare_before_doc,
};
pub use layout_store::{
    DEFAULT_BOTTOM_HEIGHT_PX, DEFAULT_CHAT_WIDTH_PX, DEFAULT_DRAWER_WIDTH_PX,
    DEFAULT_INSPECTOR_WIDTH_PX, DEFAULT_RIGHT_DOCK_WIDTH_PX, DrawerKind, MAX_BOTTOM_HEIGHT_PX,
    MAX_CHAT_WIDTH_PX, MAX_DRAWER_WIDTH_PX, MAX_INSPECTOR_WIDTH_PX, MAX_RIGHT_DOCK_WIDTH_PX,
    MIN_BOTTOM_HEIGHT_PX, MIN_CANVAS_WIDTH_PX, MIN_CHAT_WIDTH_PX, MIN_DRAWER_WIDTH_PX,
    MIN_INSPECTOR_WIDTH_PX, MIN_PREVIEW_HEIGHT_PX, MIN_RIGHT_DOCK_WIDTH_PX, RightDockTab,
    SavedWindowMode, SavedWindowPlacement, ShellLayoutState, default_layout_path,
};
pub use project_lifecycle::{
    ProjectLifecycleState, clone_workspace_to_project_folder, format_shuttle_rate_badge,
    next_jkl_shuttle_rate, normalize_project_title, resolve_save_as_target_dir,
};
pub use project_state::{
    PersistedCenterSurface, PersistedWorkbenchState, WORKBENCH_STATE_VERSION,
    load_project_workbench_state, save_project_workbench_state, workbench_state_path,
};

use gpui::{Context, IntoElement, ParentElement, Styled, Window, div, px};
use gpui_component::resizable::{h_resizable, resizable_panel, v_resizable};

use crate::ui::drawers::{CenterSurface, DrawerTab};
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::{LeftTab, VivaWorkbench};

/// Collapsed height of the canvas bottom strip (`32px` control bar + `24px` simplified overview).
const COLLAPSED_BOTTOM_STRIP_PX: f32 = 56.0;

/// Runtime shell UI state held as a single field on `VivaWorkbench`.
#[derive(Default)]
pub struct ShellState {
    pub layout: ShellLayoutState,
    /// Developer/runtime startup diagnostics shown in the footer details popover rather than chat.
    pub diagnostics: Vec<String>,
    /// Whether the Stage 2 `276px` slide-over contextual Inspector overlay is open on `#preview-stage`.
    pub inspector_overlay_open: bool,
    /// Whether the native `Settings… (⌘,)` modal is currently open.
    pub settings_open: bool,
    /// Whether layout/preference updates should persist to `~/Library/Application Support/Viva/shell_layout.json`.
    /// Disabled in isolated snapshot/E2E tests so test runs never overwrite the user's preferences.
    pub persist_to_disk: bool,
    /// Interactive canvas mode, drag gestures, Point-to-Fix card, HUD popovers, and Hold-V compare.
    pub canvas: CanvasInteractionState,
    /// Inline titlebar project rename & Pro NLE J/K/L shuttle playback state.
    pub project: ProjectLifecycleState,
}

impl ShellState {
    /// Loads persisted pane sizes/collapsed states from the user's app support directory.
    #[allow(dead_code)]
    pub fn load() -> Self {
        Self {
            layout: ShellLayoutState::load_default(),
            diagnostics: Vec::new(),
            inspector_overlay_open: false,
            settings_open: false,
            persist_to_disk: true,
            canvas: CanvasInteractionState::default(),
            project: ProjectLifecycleState::default(),
        }
    }

    /// Loads persisted layout and attaches startup diagnostics for the footer details popover.
    pub fn load_with_diagnostics(diagnostics: Vec<String>) -> Self {
        Self {
            layout: ShellLayoutState::load_default(),
            diagnostics,
            inspector_overlay_open: false,
            settings_open: false,
            persist_to_disk: true,
            canvas: CanvasInteractionState::default(),
            project: ProjectLifecycleState::default(),
        }
    }

    /// Persists `self.layout` to disk when `self.persist_to_disk` is enabled.
    pub fn save_layout(&self) {
        if self.persist_to_disk {
            self.layout.save_default();
        }
    }

    /// Pure drawer-toggle logic for `IconRail`: clicking the active open drawer closes it;
    /// clicking another drawer selects and opens it.
    pub fn toggle_drawer(&mut self, kind: DrawerKind) {
        if self.layout.drawer_open && self.layout.active_drawer == kind {
            self.layout.drawer_open = false;
        } else {
            self.layout.active_drawer = kind;
            self.layout.drawer_open = true;
        }
    }

    pub fn open_drawer(&mut self, kind: DrawerKind) {
        self.layout.active_drawer = kind;
        self.layout.drawer_open = true;
    }

    pub fn toggle_bottom_panel(&mut self) {
        self.layout.bottom_expanded = !self.layout.bottom_expanded;
    }
}

impl From<DrawerKind> for LeftTab {
    fn from(kind: DrawerKind) -> Self {
        match kind {
            DrawerKind::Assets => Self::Assets,
            DrawerKind::Documents => Self::Documents,
            DrawerKind::Compositions => Self::Compositions,
        }
    }
}

impl From<LeftTab> for DrawerKind {
    fn from(tab: LeftTab) -> Self {
        match tab {
            LeftTab::Assets => Self::Assets,
            LeftTab::Documents => Self::Documents,
            LeftTab::Compositions => Self::Compositions,
            LeftTab::Transcript => Self::Assets,
        }
    }
}

impl VivaWorkbench {
    pub(crate) fn toggle_drawer(&mut self, kind: DrawerKind) {
        self.shell.toggle_drawer(kind);
        self.left_tab = LeftTab::from(self.shell.layout.active_drawer);
        self.shell.save_layout();
    }

    pub(crate) fn open_drawer(&mut self, tab: LeftTab) {
        self.left_tab = tab;
        self.shell.open_drawer(DrawerKind::from(tab));
        self.shell.save_layout();
    }

    pub(crate) fn toggle_bottom_panel(&mut self) {
        self.shell.toggle_bottom_panel();
        self.timeline_ui.expanded = self.shell.layout.bottom_expanded;
        self.shell.save_layout();
    }

    /// Toggles visibility of the dedicated Right Agent Column (`⌘L`).
    pub(crate) fn toggle_right_dock(&mut self, cx: &mut Context<Self>) {
        self.shell.layout.right_dock_open = !self.shell.layout.right_dock_open;
        self.shell.save_layout();
        cx.notify();
    }

    /// Toggles the Stage 2 `276px` slide-over contextual Inspector overlay (`⌘I`).
    pub(crate) fn toggle_inspector_overlay(&mut self, cx: &mut Context<Self>) {
        if self.shell.inspector_overlay_open {
            self.close_inspector_overlay(cx);
        } else {
            self.open_inspector_overlay(cx);
        }
    }

    /// Opens the Stage 2 `276px` slide-over contextual Inspector overlay on `#preview-stage`
    /// without disturbing the dedicated Right Agent Column.
    pub(crate) fn open_inspector_overlay(&mut self, cx: &mut Context<Self>) {
        if self.drawers_ui.active_center_surface != CenterSurface::Composition {
            self.drawers_ui.active_center_surface = CenterSurface::Composition;
        }
        self.inspector_ui.reopen();
        self.shell.inspector_overlay_open = true;
        self.shell.canvas.hud_popover = None;
        cx.notify();
    }

    /// Closes the Stage 2 slide-over contextual Inspector overlay cleanly.
    pub(crate) fn close_inspector_overlay(&mut self, cx: &mut Context<Self>) {
        self.shell.inspector_overlay_open = false;
        cx.notify();
    }

    /// Legacy compatibility shim: routes `Inspector` to the Stage 2 Slide-Over Inspector Overlay
    /// and `Assistant` to opening the dedicated Right Agent Column.
    pub(crate) fn focus_right_dock_tab(&mut self, tab: RightDockTab, cx: &mut Context<Self>) {
        match tab {
            RightDockTab::Inspector => {
                self.open_inspector_overlay(cx);
            }
            RightDockTab::Assistant => {
                self.shell.layout.right_dock_open = true;
                self.shell.layout.right_dock_tab = RightDockTab::Assistant;
                self.shell.layout.save_default();
                cx.notify();
            }
        }
    }

    /// Renders the dedicated Right Agent Column (100% Koda Agent Workbench, no Inspector tab bar).
    fn render_right_dock(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let body = self.render_chat_column(window, cx);

        div()
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.colors.bg.panel)
            .border_l_1()
            .border_color(theme.colors.border.subtle)
            .child(body)
    }

    fn wrap_stage_and_bottom(
        &mut self,
        top_stage: gpui::AnyElement,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::AnyElement {
        let theme = cx.viva_theme().clone();
        let bottom_expanded = self.shell.layout.bottom_expanded;
        let bottom_h = self.shell.layout.bottom_height;
        let bottom_el = self.render_bottom_panel(window, cx);

        if bottom_expanded {
            let weak_for_v = cx.entity().downgrade();
            v_resizable("shell-canvas-vertical")
                .on_resize(move |state, _window, cx| {
                    let st = state.read(cx);
                    if st.is_resizing() {
                        return;
                    }
                    let sizes: Vec<gpui::Pixels> = st.sizes().clone();
                    if sizes.len() == 2 {
                        let next_h = f32::from(sizes[1]);
                        let _ = weak_for_v.update(cx, |this, _| {
                            if this.shell.layout.bottom_expanded
                                && (this.shell.layout.bottom_height - next_h).abs() > 1.0
                            {
                                this.shell.layout.bottom_height =
                                    next_h.clamp(MIN_BOTTOM_HEIGHT_PX, MAX_BOTTOM_HEIGHT_PX);
                                this.shell.layout.save_default();
                            }
                        });
                    }
                })
                .child(
                    resizable_panel()
                        .size_range(px(MIN_PREVIEW_HEIGHT_PX)..px(f32::MAX))
                        .child(top_stage),
                )
                .child(
                    resizable_panel()
                        .fixed()
                        .size(px(bottom_h))
                        .size_range(px(MIN_BOTTOM_HEIGHT_PX)..px(MAX_BOTTOM_HEIGHT_PX))
                        .child(
                            div()
                                .size_full()
                                .overflow_hidden()
                                .bg(theme.colors.bg.panel)
                                .child(bottom_el),
                        ),
                )
                .into_any_element()
        } else {
            div()
                .size_full()
                .flex()
                .flex_col()
                .overflow_hidden()
                .child(div().flex_1().min_h_0().child(top_stage))
                .child(
                    div()
                        .h(px(COLLAPSED_BOTTOM_STRIP_PX))
                        .flex_shrink_0()
                        .overflow_hidden()
                        .bg(theme.colors.bg.panel)
                        .border_t_1()
                        .border_color(theme.colors.border.subtle)
                        .child(bottom_el),
                )
                .into_any_element()
        }
    }

    /// Composes the full `AppShell` 3-column Koda workspace body:
    /// `IconRail` + collapsible Left Material Drawer + Multi-Surface Center Stage + Right Agent Column.
    pub(crate) fn render_app_shell_body(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        // Consume Wave 1C contextual handoffs from the timeline right-click menu.
        if let Some(clip_id) = self.timeline_ui.inspect_requested_for_clip.take() {
            self.selected_clip_id = Some(clip_id);
            self.shell.inspector_overlay_open = true;
            self.inspector_ui.reopen();
            if self.drawers_ui.active_center_surface != CenterSurface::Composition {
                self.drawers_ui.active_center_surface = CenterSurface::Composition;
            }
        }
        if let Some(clip_id) = self.timeline_ui.ai_prompt_requested_for_clip.take() {
            self.focus_chat_with_clip_prompt(&clip_id, window, cx);
        }

        let theme = cx.viva_theme().clone();
        let drawer_open = self.shell.layout.drawer_open;
        let active_surface = self.drawers_ui.active_center_surface.clone();
        let show_empty_canvas =
            active_surface == CenterSurface::Composition && self.is_project_empty();
        let has_chat_activity = self.has_chat_conversation();
        // Keep only ONE composer visible at a time: hide the Right Agent Column while the
        // empty-project centered composer is displayed on an empty Composition.
        let show_right_dock =
            self.shell.layout.right_dock_open && (!show_empty_canvas || has_chat_activity);

        let drawer_w = self.shell.layout.drawer_width;
        let right_dock_w = self.shell.layout.right_dock_width;

        let rail_el = self.render_icon_rail(cx);
        let active_drawer_tab = match self.shell.layout.active_drawer {
            DrawerKind::Assets => DrawerTab::Assets,
            DrawerKind::Documents => DrawerTab::Documents,
            DrawerKind::Compositions => DrawerTab::Compositions,
        };
        let drawer_el = self.render_drawer(active_drawer_tab, window, cx);

        let canvas_el = match active_surface {
            CenterSurface::DocumentEditor { rel_path } => self
                .render_document_editor_surface(&rel_path, window, cx)
                .into_any_element(),
            CenterSurface::AssetPreview { asset_id } => {
                let monitor = self
                    .render_source_monitor_surface(&asset_id, window, cx)
                    .into_any_element();
                self.wrap_stage_and_bottom(monitor, window, cx)
            }
            CenterSurface::Composition => {
                if show_empty_canvas {
                    self.render_empty_project_canvas(!has_chat_activity, window, cx)
                        .into_any_element()
                } else {
                    let preview_el = self.render_preview_stage(window, cx).into_any_element();
                    self.wrap_stage_and_bottom(preview_el, window, cx)
                }
            }
        };

        let right_dock_el = self.render_right_dock(window, cx);
        let weak_for_h = cx.entity().downgrade();

        div()
            .flex_1()
            .min_h_0()
            .w_full()
            .flex()
            .overflow_hidden()
            .child(rail_el)
            .child(
                div().flex_1().min_w_0().h_full().overflow_hidden().child(
                    h_resizable("shell-main-horizontal")
                        .on_resize(move |state, _window, cx| {
                            let st = state.read(cx);
                            if st.is_resizing() {
                                return;
                            }
                            let sizes: Vec<gpui::Pixels> = st.sizes().clone();
                            // Indices: 0=drawer, 1=canvas, 2=right_dock
                            if sizes.len() == 3 {
                                let _ = weak_for_h.update(cx, |this, _| {
                                    let mut dirty = false;
                                    if this.shell.layout.drawer_open {
                                        let w = f32::from(sizes[0]);
                                        if (this.shell.layout.drawer_width - w).abs() > 1.0 {
                                            this.shell.layout.drawer_width =
                                                w.clamp(MIN_DRAWER_WIDTH_PX, MAX_DRAWER_WIDTH_PX);
                                            dirty = true;
                                        }
                                    }
                                    let is_empty_comp = this.drawers_ui.active_center_surface
                                        == CenterSurface::Composition
                                        && this.is_project_empty();
                                    let dock_visible = this.shell.layout.right_dock_open
                                        && (!is_empty_comp || this.has_chat_conversation());
                                    if dock_visible {
                                        let rw = f32::from(sizes[2]);
                                        if (this.shell.layout.right_dock_width - rw).abs() > 1.0 {
                                            this.shell.layout.right_dock_width = rw.clamp(
                                                MIN_RIGHT_DOCK_WIDTH_PX,
                                                MAX_RIGHT_DOCK_WIDTH_PX,
                                            );
                                            dirty = true;
                                        }
                                    }
                                    if dirty {
                                        this.shell.layout.save_default();
                                    }
                                });
                            }
                        })
                        .child(
                            resizable_panel()
                                .visible(drawer_open)
                                .fixed()
                                .size(px(drawer_w))
                                .size_range(px(MIN_DRAWER_WIDTH_PX)..px(MAX_DRAWER_WIDTH_PX))
                                .child(
                                    div()
                                        .size_full()
                                        .overflow_hidden()
                                        .bg(crate::ui::theme::sidebar_vibrancy_bg(&theme))
                                        .border_r_1()
                                        .border_color(theme.colors.border.subtle)
                                        .child(drawer_el),
                                ),
                        )
                        .child(
                            resizable_panel()
                                .size_range(px(MIN_CANVAS_WIDTH_PX)..px(f32::MAX))
                                .child(canvas_el),
                        )
                        .child(
                            resizable_panel()
                                .visible(show_right_dock)
                                .fixed()
                                .size(px(right_dock_w))
                                .size_range(
                                    px(MIN_RIGHT_DOCK_WIDTH_PX)..px(MAX_RIGHT_DOCK_WIDTH_PX),
                                )
                                .child(right_dock_el),
                        ),
                ),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_i18n::t;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn drawer_kind_deserializes_legacy_effects_and_ai_models_to_assets() {
        let legacy_effects: DrawerKind =
            serde_json::from_str(r#""effects""#).expect("legacy effects deserializes");
        assert_eq!(legacy_effects, DrawerKind::Assets);

        let legacy_ai: DrawerKind =
            serde_json::from_str(r#""ai_models""#).expect("legacy ai_models deserializes");
        assert_eq!(legacy_ai, DrawerKind::Assets);

        let docs: DrawerKind =
            serde_json::from_str(r#""documents""#).expect("documents deserializes");
        assert_eq!(docs, DrawerKind::Documents);

        let comps: DrawerKind =
            serde_json::from_str(r#""compositions""#).expect("compositions deserializes");
        assert_eq!(comps, DrawerKind::Compositions);

        let legacy_layout: ShellLayoutState = serde_json::from_str(
            r#"{"drawer_open":true,"active_drawer":"effects","drawer_width":280.0}"#,
        )
        .expect("legacy shell_layout.json deserializes cleanly");
        assert!(legacy_layout.drawer_open);
        assert_eq!(legacy_layout.active_drawer, DrawerKind::Assets);
        assert_eq!(legacy_layout.drawer_width, 280.0);
    }

    #[test]
    fn layout_state_roundtrips_and_clamps_out_of_range_values() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!("viva-shell-layout-test-{nanos}.json"));

        let saved = ShellLayoutState {
            drawer_open: true,
            active_drawer: DrawerKind::Compositions,
            drawer_width: 9999.0,
            right_dock_open: false,
            right_dock_tab: RightDockTab::Inspector,
            right_dock_width: 999.0,
            inspector_width: 50.0,
            inspector_closed: true,
            chat_width: 480.0,
            bottom_expanded: false,
            bottom_height: f32::NAN,
            ..ShellLayoutState::default()
        };
        saved.save_to_path(&path).expect("save layout JSON");

        let loaded = ShellLayoutState::load_from_path(&path);
        assert!(loaded.drawer_open);
        assert_eq!(loaded.active_drawer, DrawerKind::Compositions);
        assert_eq!(loaded.drawer_width, MAX_DRAWER_WIDTH_PX);
        assert!(!loaded.right_dock_open);
        assert_eq!(loaded.right_dock_tab, RightDockTab::Inspector);
        assert_eq!(loaded.right_dock_width, MAX_RIGHT_DOCK_WIDTH_PX);
        assert_eq!(loaded.inspector_width, MIN_INSPECTOR_WIDTH_PX);
        assert!(loaded.inspector_closed);
        assert_eq!(loaded.chat_width, 480.0);
        assert!(!loaded.bottom_expanded);
        assert_eq!(loaded.bottom_height, DEFAULT_BOTTOM_HEIGHT_PX);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn shell_state_drawer_toggle_and_inspector_auto_reopen() {
        let mut st = ShellState::default();
        // v0.4.0 Koda defaults: left drawer open on Assets, Stage 2 Inspector overlay closed.
        assert!(st.layout.drawer_open);
        assert_eq!(st.layout.active_drawer, DrawerKind::Assets);
        assert!(!st.inspector_overlay_open);

        // Clicking active rail item closes drawer.
        st.toggle_drawer(DrawerKind::Assets);
        assert!(!st.layout.drawer_open);

        // Clicking a different rail item opens and selects it.
        st.toggle_drawer(DrawerKind::Documents);
        assert!(st.layout.drawer_open);
        assert_eq!(st.layout.active_drawer, DrawerKind::Documents);

        // Switching to Compositions stays open.
        st.toggle_drawer(DrawerKind::Compositions);
        assert!(st.layout.drawer_open);
        assert_eq!(st.layout.active_drawer, DrawerKind::Compositions);

        // Clicking active Compositions rail item closes drawer.
        st.toggle_drawer(DrawerKind::Compositions);
        assert!(!st.layout.drawer_open);

        // Contextual inspector visibility is owned by InspectorUiState (single source of truth).
        let mut inspector = crate::ui::inspector::InspectorUiState::default();
        assert!(!inspector.is_visible(None, false));
        assert!(inspector.is_visible(Some("clip-a"), false));
        inspector.dismiss_for(Some("clip-a"));
        assert!(!inspector.is_visible(Some("clip-a"), false));
        inspector.reopen();
        assert!(inspector.is_visible(Some("clip-a"), false));
        inspector.dismiss_for(Some("clip-a"));
        inspector.sync_selection(Some("clip-b"));
        assert!(inspector.is_visible(Some("clip-b"), false));

        // Diagnostics attach cleanly for the footer details popover.
        let diag_state = ShellState::load_with_diagnostics(vec!["Timeline source: /tmp".into()]);
        assert_eq!(diag_state.diagnostics.len(), 1);
    }

    #[test]
    fn shell_layout_defaults_match_koda_three_column_dimensions() {
        let defaults = ShellLayoutState::default();
        assert!(defaults.drawer_open);
        assert_eq!(defaults.active_drawer, DrawerKind::Assets);
        assert!(defaults.bottom_expanded);
        assert_eq!(defaults.drawer_width, 256.0);
        assert!(defaults.right_dock_open);
        assert_eq!(defaults.right_dock_tab, RightDockTab::Assistant);
        assert_eq!(defaults.right_dock_width, 340.0);
    }

    #[test]
    fn wave2_bilingual_locale_keys_resolve_in_en_and_zh_cn() {
        let keys = [
            "shell.rail.assets",
            "shell.rail.documents",
            "shell.rail.documents_tooltip",
            "shell.rail.compositions",
            "shell.rail.compositions_tooltip",
            "shell.canvas.mode_pointer",
            "shell.canvas.mode_pointer_tooltip",
            "shell.canvas.mode_point_to_fix",
            "shell.canvas.mode_point_to_fix_tooltip",
            "shell.ptf.card_title",
            "shell.ptf.input_placeholder",
            "shell.ptf.send_to_agent",
            "shell.ptf.attach_to_chat",
            "shell.ptf.default_instruction",
            "shell.ptf.attached_status",
            "shell.hud.mute_tooltip",
            "shell.hud.volume_down_tooltip",
            "shell.hud.volume_up_tooltip",
            "shell.hud.speed_tooltip",
            "shell.hud.edit_text",
            "shell.hud.edit_text_tooltip",
            "shell.hud.edit_text_title",
            "shell.hud.text_placeholder",
            "shell.hud.text_apply",
            "shell.hud.add_effect",
            "shell.hud.add_effect_tooltip",
            "shell.hud.smart_actions",
            "shell.hud.smart_actions_tooltip",
            "shell.hud.smart_actions_title",
            "shell.hud.smart_transcribe",
            "shell.hud.smart_vad",
            "shell.hud.smart_denoise",
            "shell.hud.smart_beats",
            "shell.hud.smart_ocr",
            "shell.hud.smart_matte",
            "shell.hud.details",
            "shell.hud.details_tooltip",
            "shell.compare.button_label",
            "shell.compare.button_tooltip",
            "shell.compare.active_banner",
            "shell.compare.no_prior_revision",
            "theme.menu.documents_drawer",
            "theme.menu.compositions_drawer",
            "theme.menu.inspector_overlay",
            "inspector.header.close",
            "palette.app_action.focus_inspector_tab.title",
            "palette.app_action.focus_inspector_tab.subtitle",
        ];

        for key in keys {
            let en = t!(key, locale = "en").into_owned();
            let zh = t!(key, locale = "zh-CN").into_owned();
            assert_ne!(en, key, "missing en translation for {key}");
            assert_ne!(zh, key, "missing zh-CN translation for {key}");
            assert!(!en.trim().is_empty(), "empty en translation for {key}");
            assert!(!zh.trim().is_empty(), "empty zh-CN translation for {key}");
        }
    }
}
