//! Per-user persistence for `AppShell` pane sizes and collapsed states.

use serde::{Deserialize, Serialize};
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
        }
    }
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
