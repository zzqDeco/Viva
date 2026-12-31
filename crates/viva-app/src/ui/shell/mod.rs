//! `AppShell` — Agent-first Pro NLE workspace frame with `40px` `IconRail`, slide-out drawer host,
//! resizable canvas (`Dark Cinema Preview` + collapsible `Timeline ⇄ Transcript`), and a single
//! unified collapsible Right Dock (`AI Assistant ⇄ Inspector`).

pub mod empty_state;
pub mod footer;
pub mod header;
pub mod icon_rail;
pub mod layout_store;
pub mod preview_stage;

pub use layout_store::{
    DEFAULT_BOTTOM_HEIGHT_PX, DEFAULT_CHAT_WIDTH_PX, DEFAULT_DRAWER_WIDTH_PX,
    DEFAULT_INSPECTOR_WIDTH_PX, DEFAULT_RIGHT_DOCK_WIDTH_PX, DrawerKind, MAX_BOTTOM_HEIGHT_PX,
    MAX_CHAT_WIDTH_PX, MAX_DRAWER_WIDTH_PX, MAX_INSPECTOR_WIDTH_PX, MAX_RIGHT_DOCK_WIDTH_PX,
    MIN_BOTTOM_HEIGHT_PX, MIN_CANVAS_WIDTH_PX, MIN_CHAT_WIDTH_PX, MIN_DRAWER_WIDTH_PX,
    MIN_INSPECTOR_WIDTH_PX, MIN_PREVIEW_HEIGHT_PX, MIN_RIGHT_DOCK_WIDTH_PX, RightDockTab,
    ShellLayoutState, default_layout_path,
};

use gpui::{
    ClickEvent, Context, InteractiveElement, IntoElement, MouseButton, MouseDownEvent,
    ParentElement, Styled, Window, div, px,
};
use gpui_component::resizable::{h_resizable, resizable_panel, v_resizable};
use rust_i18n::t;

use crate::ui::components::{ButtonVariant, IconButton, IconName, SegmentItem, SegmentedControl};
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::{LeftTab, VivaWorkbench};

/// Collapsed height of the canvas bottom strip (`32px` control bar + `24px` simplified overview).
const COLLAPSED_BOTTOM_STRIP_PX: f32 = 56.0;
/// Compact height of the unified Right Dock segmented tab bar.
const RIGHT_DOCK_TAB_BAR_HEIGHT_PX: f32 = 32.0;
/// Diameter of the subtle QA / clip status indicator dot in the Right Dock tab bar.
const DOCK_DOT_DIAMETER_PX: f32 = 6.0;

/// Runtime shell UI state held as a single field on `VivaWorkbench`.
#[derive(Debug, Clone, Default)]
pub struct ShellState {
    pub layout: ShellLayoutState,
    /// Developer/runtime startup diagnostics shown in the footer details popover rather than chat.
    pub diagnostics: Vec<String>,
}

impl ShellState {
    /// Loads persisted pane sizes/collapsed states from the user's app support directory.
    #[allow(dead_code)]
    pub fn load() -> Self {
        Self {
            layout: ShellLayoutState::load_default(),
            diagnostics: Vec::new(),
        }
    }

    /// Loads persisted layout and attaches startup diagnostics for the footer details popover.
    pub fn load_with_diagnostics(diagnostics: Vec<String>) -> Self {
        Self {
            layout: ShellLayoutState::load_default(),
            diagnostics,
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

    /// Toggles visibility of the unified Right Dock (`AI Assistant ⇄ Inspector`).
    pub(crate) fn toggle_right_dock(&mut self, cx: &mut Context<Self>) {
        self.shell.layout.right_dock_open = !self.shell.layout.right_dock_open;
        self.shell.layout.save_default();
        cx.notify();
    }

    /// Opens the unified Right Dock and switches directly to `tab`.
    pub(crate) fn focus_right_dock_tab(&mut self, tab: RightDockTab, cx: &mut Context<Self>) {
        self.shell.layout.right_dock_open = true;
        self.shell.layout.right_dock_tab = tab;
        if tab == RightDockTab::Inspector {
            self.inspector_ui.reopen();
        }
        self.shell.layout.save_default();
        cx.notify();
    }

    /// Renders the unified Right Dock (`32px` segmented tab bar + active Assistant or Inspector body).
    fn render_right_dock(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let active_tab = self.shell.layout.right_dock_tab;
        let weak_tab = cx.entity().downgrade();

        let tab_items = vec![
            SegmentItem::new(t!("shell.dock.assistant").into_owned()).icon(IconName::Sparkles),
            SegmentItem::new(t!("shell.dock.inspector").into_owned())
                .icon(IconName::SlidersHorizontal),
        ];
        let tab_switch = SegmentedControl::new("right-dock-tab-switch", tab_items)
            .selected(active_tab.as_index())
            .compact(true)
            .accessibility_label(t!("shell.dock.tab_switch_label").into_owned())
            .on_change(move |idx: usize, _, cx| {
                let _ = weak_tab.update(cx, |this, cx| {
                    this.focus_right_dock_tab(RightDockTab::from_index(idx), cx);
                });
            });

        // Subtle status dot when switching back to Assistant while a QA report or clip is active.
        let indicator_dot = if active_tab != RightDockTab::Inspector {
            if let Some(ref qa) = self.last_qa {
                let col = if qa.passed {
                    theme.colors.success
                } else {
                    theme.colors.warning
                };
                Some((col, t!("shell.dock.qa_indicator_tooltip").into_owned()))
            } else if self.selected_clip_id.is_some() {
                Some((
                    theme.colors.accent,
                    t!("shell.dock.clip_indicator_tooltip").into_owned(),
                ))
            } else {
                None
            }
        } else {
            None
        };

        let tab_bar = div()
            .h(px(RIGHT_DOCK_TAB_BAR_HEIGHT_PX))
            .flex_shrink_0()
            .px(theme.spacing.sm)
            .bg(theme.colors.bg.sidebar)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.xs)
            .child(tab_switch)
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .children(indicator_dot.map(|(dot_color, _tip)| {
                        div()
                            .id("right-dock-status-dot")
                            .w(px(DOCK_DOT_DIAMETER_PX))
                            .h(px(DOCK_DOT_DIAMETER_PX))
                            .rounded(theme.radii.full)
                            .bg(dot_color)
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.focus_right_dock_tab(RightDockTab::Inspector, cx);
                                    cx.stop_propagation();
                                }),
                            )
                    }))
                    .child(
                        IconButton::new("btn-right-dock-collapse", IconName::PanelRightClose)
                            .sm()
                            .variant(ButtonVariant::Ghost)
                            .tooltip(t!("shell.header.toggle_right_dock_tooltip").into_owned())
                            .accessibility_label(t!("shell.header.toggle_right_dock").into_owned())
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.toggle_right_dock(cx);
                            })),
                    ),
            );

        let body = match active_tab {
            RightDockTab::Assistant => self.render_chat_column(window, cx).into_any_element(),
            RightDockTab::Inspector => self.render_inspector_panel(window, cx).into_any_element(),
        };

        div()
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.colors.bg.panel)
            .border_l_1()
            .border_color(theme.colors.border.subtle)
            .child(tab_bar)
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_hidden()
                    .child(body),
            )
    }

    /// Composes the full `AppShell` workspace body (IconRail + 3-panel Drawer / Canvas / Right Dock).
    pub(crate) fn render_app_shell_body(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let drawer_open = self.shell.layout.drawer_open;
        let bottom_expanded = self.shell.layout.bottom_expanded;
        let show_empty_canvas = self.is_project_empty();
        let has_chat_activity = self.has_chat_conversation();
        // Keep only ONE composer visible at a time: hide the Right Dock while the empty-project
        // centered composer is shown unless the user explicitly focused the Inspector tab.
        let show_right_dock = self.shell.layout.right_dock_open
            && (!show_empty_canvas
                || has_chat_activity
                || self.shell.layout.right_dock_tab == RightDockTab::Inspector);

        let drawer_w = self.shell.layout.drawer_width;
        let right_dock_w = self.shell.layout.right_dock_width;
        let bottom_h = self.shell.layout.bottom_height;

        let rail_el = self.render_icon_rail(cx);
        let active_drawer_tab = match self.shell.layout.active_drawer {
            DrawerKind::Assets => crate::ui::drawers::DrawerTab::Assets,
            DrawerKind::Effects => crate::ui::drawers::DrawerTab::Effects,
            DrawerKind::AiModels => crate::ui::drawers::DrawerTab::AiModels,
        };
        let drawer_el = self.render_drawer(active_drawer_tab, window, cx);
        let canvas_el = if show_empty_canvas {
            self.render_empty_project_canvas(!has_chat_activity, window, cx)
                .into_any_element()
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
                                    let dock_visible = this.shell.layout.right_dock_open
                                        && (!this.is_project_empty()
                                            || this.has_chat_conversation()
                                            || this.shell.layout.right_dock_tab
                                                == RightDockTab::Inspector);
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
            right_dock_open: false,
            right_dock_tab: RightDockTab::Inspector,
            right_dock_width: 999.0,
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
    fn shell_layout_defaults_match_pro_nle_compact_dimensions() {
        let defaults = ShellLayoutState::default();
        assert!(defaults.bottom_expanded);
        assert_eq!(defaults.drawer_width, 256.0);
        assert!(defaults.right_dock_open);
        assert_eq!(defaults.right_dock_tab, RightDockTab::Assistant);
        assert_eq!(defaults.right_dock_width, 340.0);
        assert_eq!(
            RightDockTab::from_index(RightDockTab::Assistant.as_index()),
            RightDockTab::Assistant
        );
        assert_eq!(
            RightDockTab::from_index(RightDockTab::Inspector.as_index()),
            RightDockTab::Inspector
        );
    }
}
