//! `AppShell` — Agent-first workspace frame with `IconRail`, slide-out drawer host,
//! resizable canvas (`Preview` + collapsible `Timeline ⇄ Transcript`), contextual `Inspector`,
//! and resizable right chat column.

pub mod empty_state;
pub mod footer;
pub mod header;
pub mod icon_rail;
pub mod layout_store;
pub mod preview_stage;

pub use layout_store::{
    DEFAULT_BOTTOM_HEIGHT_PX, DEFAULT_CHAT_WIDTH_PX, DEFAULT_DRAWER_WIDTH_PX,
    DEFAULT_INSPECTOR_WIDTH_PX, DrawerKind, MAX_BOTTOM_HEIGHT_PX, MAX_CHAT_WIDTH_PX,
    MAX_DRAWER_WIDTH_PX, MAX_INSPECTOR_WIDTH_PX, MIN_BOTTOM_HEIGHT_PX, MIN_CANVAS_WIDTH_PX,
    MIN_CHAT_WIDTH_PX, MIN_DRAWER_WIDTH_PX, MIN_INSPECTOR_WIDTH_PX, MIN_PREVIEW_HEIGHT_PX,
    ShellLayoutState, default_layout_path,
};

use gpui::{Context, IntoElement, ParentElement, Styled, Window, div, px};
use gpui_component::resizable::{h_resizable, resizable_panel, v_resizable};

use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::{LeftTab, VivaWorkbench};

/// Collapsed height of the canvas bottom strip (`Timeline ⇄ Transcript` switch + compact overview).
const COLLAPSED_BOTTOM_STRIP_PX: f32 = 52.0;

/// Runtime shell UI state held as a single field on `VivaWorkbench`.
#[derive(Debug, Clone, Default)]
pub struct ShellState {
    pub layout: ShellLayoutState,
    /// Tracks the last clip ID observed so selecting a different clip re-opens the Inspector.
    last_selected_clip_id: Option<String>,
    /// Developer/runtime startup diagnostics shown in the footer details popover rather than chat.
    pub diagnostics: Vec<String>,
}

impl ShellState {
    /// Loads persisted pane sizes/collapsed states from the user's app support directory.
    pub fn load() -> Self {
        Self {
            layout: ShellLayoutState::load_default(),
            last_selected_clip_id: None,
            diagnostics: Vec::new(),
        }
    }

    /// Loads persisted layout and attaches startup diagnostics for the footer details popover.
    pub fn load_with_diagnostics(diagnostics: Vec<String>) -> Self {
        Self {
            layout: ShellLayoutState::load_default(),
            last_selected_clip_id: None,
            diagnostics,
        }
    }

    /// Computes whether the contextual Inspector column should currently be shown.
    #[allow(dead_code)]
    pub fn should_show_inspector(
        &mut self,
        selected_clip_id: Option<&str>,
        has_qa_report: bool,
    ) -> bool {
        let changed_selection = self.last_selected_clip_id.as_deref() != selected_clip_id;
        if changed_selection {
            self.last_selected_clip_id = selected_clip_id.map(str::to_string);
            if selected_clip_id.is_some() {
                self.layout.inspector_closed = false;
            }
        }
        (selected_clip_id.is_some() || has_qa_report) && !self.layout.inspector_closed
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

    pub fn close_inspector(&mut self) {
        self.layout.inspector_closed = true;
    }
}

impl From<DrawerKind> for LeftTab {
    fn from(kind: DrawerKind) -> Self {
        match kind {
            DrawerKind::Assets => Self::Assets,
            DrawerKind::Effects => Self::Effects328,
            DrawerKind::AiModels => Self::CoreAi46,
        }
    }
}

impl From<LeftTab> for DrawerKind {
    fn from(tab: LeftTab) -> Self {
        match tab {
            LeftTab::Assets => Self::Assets,
            LeftTab::Effects328 => Self::Effects,
            LeftTab::CoreAi46 => Self::AiModels,
            LeftTab::Transcript => Self::Assets,
        }
    }
}

impl VivaWorkbench {
    pub(crate) fn toggle_drawer(&mut self, kind: DrawerKind) {
        self.shell.toggle_drawer(kind);
        self.left_tab = LeftTab::from(self.shell.layout.active_drawer);
        self.shell.layout.save_default();
    }

    pub(crate) fn open_drawer(&mut self, tab: LeftTab) {
        self.left_tab = tab;
        self.shell.open_drawer(DrawerKind::from(tab));
        self.shell.layout.save_default();
    }

    pub(crate) fn toggle_bottom_panel(&mut self) {
        self.shell.toggle_bottom_panel();
        self.timeline_ui.expanded = self.shell.layout.bottom_expanded;
        self.shell.layout.save_default();
    }

    /// Composes the full `AppShell` workspace body (IconRail + Drawer + Canvas + Inspector + Chat).
    pub(crate) fn render_app_shell_body(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let drawer_open = self.shell.layout.drawer_open;
        let show_inspector = self.is_inspector_visible();
        let bottom_expanded = self.shell.layout.bottom_expanded;
        let show_empty_canvas = self.is_project_empty();
        let has_chat_activity = self.has_chat_conversation();
        // Keep only ONE composer visible at a time: hide the right chat column while the
        // empty-project centered composer is shown.
        let show_chat_column = !show_empty_canvas || has_chat_activity;

        let drawer_w = self.shell.layout.drawer_width;
        let inspector_w = self.shell.layout.inspector_width;
        let chat_w = self.shell.layout.chat_width;
        let bottom_h = self.shell.layout.bottom_height;

        // Build slot elements wired to each panel owner's new render methods.
        let rail_el = self.render_icon_rail(cx);
        let active_drawer_tab = match self.shell.layout.active_drawer {
            DrawerKind::Assets => crate::ui::drawers::DrawerTab::Assets,
            DrawerKind::Effects => crate::ui::drawers::DrawerTab::Effects,
            DrawerKind::AiModels => crate::ui::drawers::DrawerTab::AiModels,
        };
        let drawer_el = self.render_drawer(active_drawer_tab, window, cx);
        let canvas_el = if show_empty_canvas {
            let empty_el = self.render_empty_project_canvas(!has_chat_activity, window, cx);
            if self.sequences.len() > 1 {
                div()
                    .size_full()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .overflow_hidden()
                    .bg(theme.colors.bg.canvas)
                    .child(self.render_sequence_switcher_bar(cx))
                    .child(div().flex_1().min_h_0().w_full().child(empty_el))
                    .into_any_element()
            } else {
                empty_el.into_any_element()
            }
        } else {
            let preview_el = self.render_preview_stage(cx);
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
                            .child(preview_el),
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
                                    .border_t_1()
                                    .border_color(theme.colors.border.subtle)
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
                    .child(div().flex_1().min_h_0().child(preview_el))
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
        };

        let inspector_el = self.render_inspector_panel(window, cx);

        let chat_el = self.render_chat_column(window, cx);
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
                            // Indices: 0=drawer, 1=canvas, 2=inspector, 3=chat
                            if sizes.len() == 4 {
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
                                    if this.is_inspector_visible() {
                                        let w = f32::from(sizes[2]);
                                        if (this.shell.layout.inspector_width - w).abs() > 1.0 {
                                            this.shell.layout.inspector_width = w.clamp(
                                                MIN_INSPECTOR_WIDTH_PX,
                                                MAX_INSPECTOR_WIDTH_PX,
                                            );
                                            dirty = true;
                                        }
                                    }
                                    if !this.is_project_empty() || this.has_chat_conversation() {
                                        let cw = f32::from(sizes[3]);
                                        if (this.shell.layout.chat_width - cw).abs() > 1.0 {
                                            this.shell.layout.chat_width =
                                                cw.clamp(MIN_CHAT_WIDTH_PX, MAX_CHAT_WIDTH_PX);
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
                                .visible(show_inspector)
                                .fixed()
                                .size(px(inspector_w))
                                .size_range(px(MIN_INSPECTOR_WIDTH_PX)..px(MAX_INSPECTOR_WIDTH_PX))
                                .child(inspector_el),
                        )
                        .child(
                            resizable_panel()
                                .visible(show_chat_column)
                                .fixed()
                                .size(px(chat_w))
                                .size_range(px(MIN_CHAT_WIDTH_PX)..px(MAX_CHAT_WIDTH_PX))
                                .child(
                                    div()
                                        .size_full()
                                        .flex()
                                        .flex_col()
                                        .overflow_hidden()
                                        .bg(theme.colors.bg.panel)
                                        .border_l_1()
                                        .border_color(theme.colors.border.subtle)
                                        .child(chat_el),
                                ),
                        ),
                ),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn layout_state_roundtrips_and_clamps_out_of_range_values() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!("viva-shell-layout-test-{nanos}.json"));

        let saved = ShellLayoutState {
            drawer_open: true,
            active_drawer: DrawerKind::AiModels,
            drawer_width: 9999.0,
            inspector_width: 50.0,
            inspector_closed: true,
            chat_width: 480.0,
            bottom_expanded: false,
            bottom_height: f32::NAN,
        };
        saved.save_to_path(&path).expect("save layout JSON");

        let loaded = ShellLayoutState::load_from_path(&path);
        assert!(loaded.drawer_open);
        assert_eq!(loaded.active_drawer, DrawerKind::AiModels);
        assert_eq!(loaded.drawer_width, MAX_DRAWER_WIDTH_PX);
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
        assert!(!st.layout.drawer_open);
        st.toggle_drawer(DrawerKind::Assets);
        assert!(st.layout.drawer_open);
        assert_eq!(st.layout.active_drawer, DrawerKind::Assets);

        // Clicking a different rail item switches and stays open.
        st.toggle_drawer(DrawerKind::Effects);
        assert!(st.layout.drawer_open);
        assert_eq!(st.layout.active_drawer, DrawerKind::Effects);

        // Clicking active rail item closes drawer.
        st.toggle_drawer(DrawerKind::Effects);
        assert!(!st.layout.drawer_open);

        // Inspector hidden when nothing selected; appears on clip selection; re-opens on new clip.
        assert!(!st.should_show_inspector(None, false));
        assert!(st.should_show_inspector(Some("clip-a"), false));
        st.close_inspector();
        assert!(!st.should_show_inspector(Some("clip-a"), false));
        assert!(st.should_show_inspector(Some("clip-b"), false));

        // Diagnostics attach cleanly for the footer details popover.
        let diag_state = ShellState::load_with_diagnostics(vec!["Timeline source: /tmp".into()]);
        assert_eq!(diag_state.diagnostics.len(), 1);
    }

    #[test]
    fn shell_layout_defaults_timeline_expanded_and_theme_cycles_three_way() {
        use crate::ui::shell::header::next_theme_override;
        use crate::ui::theme::ThemeMode;

        assert!(ShellLayoutState::default().bottom_expanded);
        assert_eq!(next_theme_override(None), Some(ThemeMode::Light));
        assert_eq!(
            next_theme_override(Some(ThemeMode::Light)),
            Some(ThemeMode::Dark)
        );
        assert_eq!(next_theme_override(Some(ThemeMode::Dark)), None);
    }
}
