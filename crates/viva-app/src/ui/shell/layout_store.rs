//! Per-user persistence for `AppShell` pane sizes and collapsed states.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Default left slide-out drawer width (logical pixels).
pub const DEFAULT_DRAWER_WIDTH_PX: f32 = 256.0;
pub const MIN_DRAWER_WIDTH_PX: f32 = 220.0;
pub const MAX_DRAWER_WIDTH_PX: f32 = 420.0;

/// Default unified right dock width (`Assistant ⇄ Inspector`, logical pixels).
pub const DEFAULT_RIGHT_DOCK_WIDTH_PX: f32 = 340.0;
pub const MIN_RIGHT_DOCK_WIDTH_PX: f32 = 288.0;
pub const MAX_RIGHT_DOCK_WIDTH_PX: f32 = 560.0;

/// Legacy contextual Inspector width bounds (retained for JSON backwards compatibility).
pub const DEFAULT_INSPECTOR_WIDTH_PX: f32 = 296.0;
pub const MIN_INSPECTOR_WIDTH_PX: f32 = 240.0;
pub const MAX_INSPECTOR_WIDTH_PX: f32 = 440.0;

/// Legacy right chat column width bounds (retained for JSON backwards compatibility).
pub const DEFAULT_CHAT_WIDTH_PX: f32 = 420.0;
pub const MIN_CHAT_WIDTH_PX: f32 = 300.0;
pub const MAX_CHAT_WIDTH_PX: f32 = 640.0;

/// Default canvas bottom area (Timeline ⇄ Transcript) height (fits 4 tracks cleanly).
pub const DEFAULT_BOTTOM_HEIGHT_PX: f32 = 308.0;
pub const MIN_BOTTOM_HEIGHT_PX: f32 = 160.0;
pub const MAX_BOTTOM_HEIGHT_PX: f32 = 540.0;

/// Minimum width preserved for the central preview/canvas column.
pub const MIN_CANVAS_WIDTH_PX: f32 = 320.0;
/// Minimum height preserved for the top preview monitor.
pub const MIN_PREVIEW_HEIGHT_PX: f32 = 180.0;

/// Drawer tab selected from the purified 3-button left `IconRail` (`Assets` / `Documents` / `Compositions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DrawerKind {
    #[default]
    Assets,
    Documents,
    Compositions,
}

impl<'de> Deserialize<'de> for DrawerKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Ok(match raw.as_str() {
            "assets" => Self::Assets,
            "documents" => Self::Documents,
            "compositions" => Self::Compositions,
            // Backwards compatibility for pre-v0.4.0 shell_layout.json ("effects", "ai_models", etc.)
            _ => Self::Assets,
        })
    }
}

/// Active tab inside the unified collapsible Right Dock (`AI Assistant ⇄ Inspector`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RightDockTab {
    #[default]
    Assistant,
    Inspector,
}

impl RightDockTab {
    pub const fn as_index(self) -> usize {
        match self {
            Self::Assistant => 0,
            Self::Inspector => 1,
        }
    }

    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Inspector,
            _ => Self::Assistant,
        }
    }
}

/// Maximum number of recent user project directories persisted in `ShellLayoutState`.
pub const MAX_RECENT_PROJECTS: usize = 6;

fn default_true() -> bool {
    true
}

/// Persisted window presentation mode (`windowed`, `maximized`, or `fullscreen`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SavedWindowMode {
    #[default]
    Windowed,
    Maximized,
    Fullscreen,
}

/// Persisted screen-local window geometry, target hardware display ID, and fullscreen state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SavedWindowPlacement {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_id: Option<u64>,
    #[serde(default)]
    pub mode: SavedWindowMode,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl SavedWindowPlacement {
    /// Captures GPUI's live `WindowBounds` and hardware `DisplayId` into a persistable snapshot,
    /// preserving `previous` restore dimensions if macOS reports degenerate bounds during fullscreen.
    pub fn from_gpui(
        wb: gpui::WindowBounds,
        display_id: Option<gpui::DisplayId>,
        previous: Option<Self>,
        fallback_w: f32,
        fallback_h: f32,
    ) -> Self {
        let (mode, raw) = match wb {
            gpui::WindowBounds::Windowed(b) => (SavedWindowMode::Windowed, b),
            gpui::WindowBounds::Maximized(b) => (SavedWindowMode::Maximized, b),
            gpui::WindowBounds::Fullscreen(b) => (SavedWindowMode::Fullscreen, b),
        };
        let raw_x = f32::from(raw.origin.x);
        let raw_y = f32::from(raw.origin.y);
        let raw_w = f32::from(raw.size.width);
        let raw_h = f32::from(raw.size.height);

        let valid_rect = raw_x.is_finite()
            && raw_y.is_finite()
            && raw_w.is_finite()
            && raw_h.is_finite()
            && raw_w >= 320.0
            && raw_h >= 240.0;

        let (x, y, width, height) = if valid_rect {
            (raw_x, raw_y, raw_w, raw_h)
        } else if let Some(prev) = previous {
            (prev.x, prev.y, prev.width, prev.height)
        } else {
            (80.0, 60.0, fallback_w, fallback_h)
        };

        Self {
            display_id: display_id
                .map(u64::from)
                .or_else(|| previous.and_then(|p| p.display_id)),
            mode,
            x,
            y,
            width,
            height,
        }
    }

    /// Resolves this saved placement against currently connected displays into GPUI `WindowOptions`
    /// (`(display_id, window_bounds)`), clamping cleanly onto the primary screen if an external
    /// display was unplugged.
    pub fn resolve_for_open(
        &self,
        default_w: f32,
        default_h: f32,
        cx: &gpui::App,
    ) -> (Option<gpui::DisplayId>, gpui::WindowBounds) {
        let wrap = |bounds: gpui::Bounds<gpui::Pixels>| match self.mode {
            SavedWindowMode::Windowed => gpui::WindowBounds::Windowed(bounds),
            SavedWindowMode::Maximized => gpui::WindowBounds::Maximized(bounds),
            SavedWindowMode::Fullscreen => gpui::WindowBounds::Fullscreen(bounds),
        };

        if let Some(target_raw_id) = self.display_id
            && let Some(matched) = cx
                .displays()
                .into_iter()
                .find(|d| u64::from(d.id()) == target_raw_id)
        {
            let db = matched.bounds();
            let dw = f32::from(db.size.width).max(640.0);
            let dh = f32::from(db.size.height).max(480.0);
            let w = sanitize_dim(self.width, default_w.min(dw), 640.0, dw);
            let h = sanitize_dim(self.height, default_h.min(dh), 480.0, dh);
            let min_x = (-w + 120.0).min(0.0);
            let max_x = (dw - 120.0).max(0.0);
            let max_y = (dh - 80.0).max(0.0);
            let x = if self.x.is_finite() {
                self.x.clamp(min_x, max_x)
            } else {
                ((dw - w) * 0.5).max(0.0)
            };
            let y = if self.y.is_finite() {
                self.y.clamp(0.0, max_y)
            } else {
                ((dh - h) * 0.5).max(0.0)
            };
            let bounds = gpui::Bounds::new(
                gpui::point(gpui::px(x), gpui::px(y)),
                gpui::size(gpui::px(w), gpui::px(h)),
            );
            return (Some(matched.id()), wrap(bounds));
        }

        let (prim_w, prim_h) = cx
            .primary_display()
            .map(|d| {
                let b = d.visible_bounds();
                (
                    f32::from(b.size.width).max(640.0),
                    f32::from(b.size.height).max(480.0),
                )
            })
            .unwrap_or((default_w, default_h));
        let w = sanitize_dim(self.width, default_w.min(prim_w), 640.0, prim_w);
        let h = sanitize_dim(self.height, default_h.min(prim_h), 480.0, prim_h);
        let centered = gpui::Bounds::centered(None, gpui::size(gpui::px(w), gpui::px(h)), cx);
        (None, wrap(centered))
    }
}

/// Serializable layout state persisted under the user's Application Support directory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ShellLayoutState {
    pub drawer_open: bool,
    pub active_drawer: DrawerKind,
    pub drawer_width: f32,
    pub right_dock_open: bool,
    pub right_dock_tab: RightDockTab,
    pub right_dock_width: f32,
    pub inspector_width: f32,
    pub inspector_closed: bool,
    pub chat_width: f32,
    pub bottom_expanded: bool,
    pub bottom_height: f32,
    /// Last user-opened or created project directory (reopened automatically on next launch).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_project_dir: Option<PathBuf>,
    /// Most-recently-used user project folders (deduplicated, newest first).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_projects: Vec<PathBuf>,
    /// Persisted UI appearance preference (`"system"`, `"dark"`, or `"light"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_theme: Option<String>,
    /// Persisted UI language preference (`"zh-CN"` or `"en"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_locale: Option<String>,
    /// Whether newly imported audio/video clips run background speech transcription & silence detection.
    #[serde(default = "default_true")]
    pub auto_ingest_enabled: bool,
    /// Per-agent saved ACP session configuration overrides (`agent_id -> (config_id -> value)`),
    /// e.g. preferred model, provider, or reasoning effort.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub preferred_agent_configs: BTreeMap<String, BTreeMap<String, String>>,
    /// Persisted window monitor ID, position, size, and fullscreen/maximized presentation mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_placement: Option<SavedWindowPlacement>,
}

impl Default for ShellLayoutState {
    fn default() -> Self {
        Self {
            drawer_open: true,
            active_drawer: DrawerKind::Assets,
            drawer_width: DEFAULT_DRAWER_WIDTH_PX,
            right_dock_open: true,
            right_dock_tab: RightDockTab::Assistant,
            right_dock_width: DEFAULT_RIGHT_DOCK_WIDTH_PX,
            inspector_width: DEFAULT_INSPECTOR_WIDTH_PX,
            inspector_closed: false,
            chat_width: DEFAULT_CHAT_WIDTH_PX,
            bottom_expanded: true,
            bottom_height: DEFAULT_BOTTOM_HEIGHT_PX,
            last_project_dir: None,
            recent_projects: Vec::new(),
            preferred_theme: None,
            preferred_locale: None,
            auto_ingest_enabled: true,
            preferred_agent_configs: BTreeMap::new(),
            window_placement: None,
        }
    }
}

/// Returns `true` when `dir` is a legacy demo or internal scratch default workspace folder that
/// should not clutter the user's recent-projects list.
pub fn is_scratch_or_demo_project_dir(dir: &Path) -> bool {
    matches!(
        dir.file_name().and_then(|n| n.to_str()),
        Some("demo-project" | "viva-demo-project" | "workspace" | "viva-workspace")
    )
}

impl ShellLayoutState {
    /// Clamps every persisted numeric dimension back into safe interactive bounds.
    pub fn clamped(mut self) -> Self {
        self.drawer_width = sanitize_dim(
            self.drawer_width,
            DEFAULT_DRAWER_WIDTH_PX,
            MIN_DRAWER_WIDTH_PX,
            MAX_DRAWER_WIDTH_PX,
        );
        self.right_dock_width = sanitize_dim(
            self.right_dock_width,
            DEFAULT_RIGHT_DOCK_WIDTH_PX,
            MIN_RIGHT_DOCK_WIDTH_PX,
            MAX_RIGHT_DOCK_WIDTH_PX,
        );
        self.inspector_width = sanitize_dim(
            self.inspector_width,
            DEFAULT_INSPECTOR_WIDTH_PX,
            MIN_INSPECTOR_WIDTH_PX,
            MAX_INSPECTOR_WIDTH_PX,
        );
        self.chat_width = sanitize_dim(
            self.chat_width,
            DEFAULT_CHAT_WIDTH_PX,
            MIN_CHAT_WIDTH_PX,
            MAX_CHAT_WIDTH_PX,
        );
        self.bottom_height = sanitize_dim(
            self.bottom_height,
            DEFAULT_BOTTOM_HEIGHT_PX,
            MIN_BOTTOM_HEIGHT_PX,
            MAX_BOTTOM_HEIGHT_PX,
        );
        self
    }

    /// Loads persisted layout JSON from `path`, returning clamped defaults if missing or invalid.
    pub fn load_from_path(path: &Path) -> Self {
        std::fs::read(path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Self>(&bytes).ok())
            .map(Self::clamped)
            .unwrap_or_default()
    }

    /// Saves layout JSON atomically to `path`.
    pub fn save_to_path(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let bytes = serde_json::to_vec_pretty(&self.clone().clamped())
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, path)
    }

    /// Loads layout from the platform app-support file (`~/Library/Application Support/Viva/shell_layout.json`).
    pub fn load_default() -> Self {
        default_layout_path()
            .map(|p| Self::load_from_path(&p))
            .unwrap_or_default()
    }

    /// Best-effort save to the platform app-support file.
    pub fn save_default(&self) {
        if let Some(path) = default_layout_path() {
            let _ = self.save_to_path(&path);
        }
    }

    /// Records a user-chosen project folder as `last_project_dir` and prepends it to
    /// `recent_projects` (deduplicated, capped at [`MAX_RECENT_PROJECTS`]).
    pub fn record_opened_project(&mut self, dir: &Path) {
        if is_scratch_or_demo_project_dir(dir) {
            return;
        }
        let path = dir.to_path_buf();
        self.last_project_dir = Some(path.clone());
        self.recent_projects.retain(|existing| existing != &path);
        self.recent_projects.insert(0, path);
        self.recent_projects.truncate(MAX_RECENT_PROJECTS);
    }

    /// Clears all persisted entries from the recent-projects list.
    pub fn clear_recent_projects(&mut self) {
        self.recent_projects.clear();
    }

    /// Parses the persisted `preferred_theme` string into an explicit `VivaTheme::set_mode` argument:
    /// - `Some("system")` -> `Some(None)` (follow macOS appearance)
    /// - `Some("dark")` -> `Some(Some(ThemeMode::Dark))`
    /// - `Some("light")` -> `Some(Some(ThemeMode::Light))`
    /// - `None` or unrecognized -> `None` (no saved override yet; keep default Pro Dark)
    pub fn parsed_theme_override(&self) -> Option<Option<crate::ui::theme::ThemeMode>> {
        match self
            .preferred_theme
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("system") => Some(None),
            Some("dark") => Some(Some(crate::ui::theme::ThemeMode::Dark)),
            Some("light") => Some(Some(crate::ui::theme::ThemeMode::Light)),
            _ => None,
        }
    }

    /// Parses the persisted `preferred_locale` string into a supported [`AppLocale`].
    pub fn parsed_locale(&self) -> Option<crate::ui::i18n::AppLocale> {
        let raw = self.preferred_locale.as_deref()?.trim();
        if raw.is_empty() {
            return None;
        }
        Some(crate::ui::i18n::AppLocale::from_code(raw))
    }
}

fn sanitize_dim(value: f32, default: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        default
    }
}

/// Resolves `~/Library/Application Support/Viva/shell_layout.json` on macOS (or `$XDG_CONFIG_HOME/viva`).
pub fn default_layout_path() -> Option<PathBuf> {
    if let Ok(override_path) = std::env::var("VIVA_SHELL_LAYOUT_PATH")
        && !override_path.trim().is_empty()
    {
        return Some(PathBuf::from(override_path));
    }
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME")?;
        Some(
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("Viva")
                .join("shell_layout.json"),
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))?;
        Some(base.join("viva").join("shell_layout.json"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_opened_project_dedups_caps_and_skips_demo_or_scratch() {
        let mut layout = ShellLayoutState::default();
        layout.record_opened_project(Path::new("/tmp/demo-project"));
        layout.record_opened_project(Path::new("/tmp/workspace"));
        assert!(layout.last_project_dir.is_none());
        assert!(layout.recent_projects.is_empty());

        for idx in 0..8 {
            layout.record_opened_project(&PathBuf::from(format!("/Users/tester/proj-{idx}")));
        }
        assert_eq!(
            layout.last_project_dir,
            Some(PathBuf::from("/Users/tester/proj-7"))
        );
        assert_eq!(layout.recent_projects.len(), MAX_RECENT_PROJECTS);
        assert_eq!(
            layout.recent_projects[0],
            PathBuf::from("/Users/tester/proj-7")
        );

        // Re-opening an earlier entry moves it to the front without duplicates
        layout.record_opened_project(Path::new("/Users/tester/proj-5"));
        assert_eq!(
            layout.last_project_dir,
            Some(PathBuf::from("/Users/tester/proj-5"))
        );
        assert_eq!(
            layout.recent_projects[0],
            PathBuf::from("/Users/tester/proj-5")
        );
        assert_eq!(layout.recent_projects.len(), MAX_RECENT_PROJECTS);
    }

    #[test]
    fn clear_recent_projects_empties_list_and_roundtrips() {
        let mut layout = ShellLayoutState::default();
        layout.record_opened_project(Path::new("/Users/tester/proj-a"));
        layout.record_opened_project(Path::new("/Users/tester/proj-b"));
        assert_eq!(layout.recent_projects.len(), 2);

        layout.clear_recent_projects();
        assert!(layout.recent_projects.is_empty());
        assert_eq!(
            layout.last_project_dir,
            Some(PathBuf::from("/Users/tester/proj-b"))
        );

        let json = serde_json::to_string(&layout).expect("serialize layout");
        let restored: ShellLayoutState = serde_json::from_str(&json).expect("deserialize layout");
        assert!(restored.recent_projects.is_empty());
    }

    #[test]
    fn user_preferences_roundtrip_and_backwards_compat_defaults() {
        // Legacy JSON lacking preferred_theme / preferred_locale / auto_ingest_enabled
        let legacy: ShellLayoutState =
            serde_json::from_str(r#"{"drawer_open":false}"#).expect("parse legacy layout");
        assert!(!legacy.drawer_open);
        assert_eq!(legacy.preferred_theme, None);
        assert_eq!(legacy.preferred_locale, None);
        assert_eq!(legacy.parsed_theme_override(), None);
        assert_eq!(legacy.parsed_locale(), None);
        assert!(legacy.auto_ingest_enabled);

        let mut custom = ShellLayoutState {
            preferred_theme: Some("system".into()),
            preferred_locale: Some("zh-CN".into()),
            auto_ingest_enabled: false,
            ..Default::default()
        };
        assert_eq!(custom.parsed_theme_override(), Some(None));
        assert_eq!(
            custom.parsed_locale(),
            Some(crate::ui::i18n::AppLocale::ZhCn)
        );

        let json = serde_json::to_string(&custom).expect("serialize prefs");
        let restored: ShellLayoutState = serde_json::from_str(&json).expect("deserialize prefs");
        assert_eq!(restored, custom);

        custom.preferred_theme = Some("light".into());
        assert_eq!(
            custom.parsed_theme_override(),
            Some(Some(crate::ui::theme::ThemeMode::Light))
        );
        custom.preferred_theme = Some("dark".into());
        assert_eq!(
            custom.parsed_theme_override(),
            Some(Some(crate::ui::theme::ThemeMode::Dark))
        );
    }

    #[test]
    fn saved_window_placement_roundtrips_and_preserves_restore_bounds_in_fullscreen() {
        let windowed = SavedWindowPlacement::from_gpui(
            gpui::WindowBounds::Windowed(gpui::Bounds::new(
                gpui::point(gpui::px(120.0), gpui::px(80.0)),
                gpui::size(gpui::px(1520.0), gpui::px(940.0)),
            )),
            Some(gpui::DisplayId::new(2)),
            None,
            1440.0,
            900.0,
        );
        assert_eq!(windowed.display_id, Some(2));
        assert_eq!(windowed.mode, SavedWindowMode::Windowed);
        assert_eq!(windowed.width, 1520.0);

        // If macOS reports empty 0x0 restore bounds while already in Fullscreen, preserve previous rect.
        let fs_empty_restore = SavedWindowPlacement::from_gpui(
            gpui::WindowBounds::Fullscreen(gpui::Bounds::default()),
            Some(gpui::DisplayId::new(2)),
            Some(windowed),
            1440.0,
            900.0,
        );
        assert_eq!(fs_empty_restore.mode, SavedWindowMode::Fullscreen);
        assert_eq!(fs_empty_restore.display_id, Some(2));
        assert_eq!(fs_empty_restore.x, 120.0);
        assert_eq!(fs_empty_restore.y, 80.0);
        assert_eq!(fs_empty_restore.width, 1520.0);
        assert_eq!(fs_empty_restore.height, 940.0);

        let layout = ShellLayoutState {
            window_placement: Some(fs_empty_restore),
            ..Default::default()
        };
        let json = serde_json::to_string(&layout).expect("serialize placement");
        let parsed: ShellLayoutState = serde_json::from_str(&json).expect("deserialize placement");
        assert_eq!(parsed.window_placement, Some(fs_empty_restore));
    }
}
