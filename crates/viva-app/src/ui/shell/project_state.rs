//! Per-project internal workbench state persistence (`<project_root>/.viva/workbench_state.json`).
//!
//! Restores exact editor position and workspace context when reopening Viva or switching back
//! to a project: playhead timecode, timeline horizontal zoom, selected clip, safe-zone overlay,
//! bottom Timeline/Transcript tab, snapping/highlight toggles, active center surface
//! (`Composition` / `AssetPreview` / `DocumentEditor`), permission mode, open chat session tabs,
//! active chat session ID, and unsent composer draft.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::ui::drawers::CenterSurface;

/// Schema version for `.viva/workbench_state.json`.
pub const WORKBENCH_STATE_VERSION: u32 = 1;

fn default_version() -> u32 {
    WORKBENCH_STATE_VERSION
}

fn default_timeline_px_per_sec() -> f32 {
    56.0
}

fn default_bottom_tab() -> String {
    "timeline".to_string()
}

fn default_true() -> bool {
    true
}

/// Serializable mirror of [`CenterSurface`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PersistedCenterSurface {
    #[default]
    Composition,
    AssetPreview {
        asset_id: String,
    },
    DocumentEditor {
        rel_path: String,
    },
}

impl From<&CenterSurface> for PersistedCenterSurface {
    fn from(surface: &CenterSurface) -> Self {
        match surface {
            CenterSurface::Composition => Self::Composition,
            CenterSurface::AssetPreview { asset_id } => Self::AssetPreview {
                asset_id: asset_id.clone(),
            },
            CenterSurface::DocumentEditor { rel_path } => Self::DocumentEditor {
                rel_path: rel_path.clone(),
            },
        }
    }
}

/// Per-project internal editor state saved atomically to `<project_root>/.viva/workbench_state.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PersistedWorkbenchState {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub playhead_sec: f64,
    #[serde(default = "default_timeline_px_per_sec")]
    pub timeline_px_per_sec: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_clip_id: Option<String>,
    #[serde(default)]
    pub show_safe_zones: bool,
    #[serde(default)]
    pub inspector_overlay_open: bool,
    #[serde(default = "default_bottom_tab")]
    pub bottom_tab: String,
    #[serde(default = "default_true")]
    pub snap_enabled: bool,
    #[serde(default = "default_true")]
    pub show_change_highlights: bool,
    #[serde(default)]
    pub read_only_permission: bool,
    #[serde(default)]
    pub center_surface: PersistedCenterSurface,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub open_tab_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_session_id: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub composer_draft: String,
}

impl Default for PersistedWorkbenchState {
    fn default() -> Self {
        Self {
            version: WORKBENCH_STATE_VERSION,
            playhead_sec: 0.0,
            timeline_px_per_sec: default_timeline_px_per_sec(),
            selected_clip_id: None,
            show_safe_zones: false,
            inspector_overlay_open: false,
            bottom_tab: default_bottom_tab(),
            snap_enabled: true,
            show_change_highlights: true,
            read_only_permission: false,
            center_surface: PersistedCenterSurface::Composition,
            open_tab_ids: Vec::new(),
            active_session_id: None,
            composer_draft: String::new(),
        }
    }
}

/// Returns `<project_root>/.viva/workbench_state.json`.
pub fn workbench_state_path(project_root: &Path) -> PathBuf {
    project_root.join(".viva").join("workbench_state.json")
}

/// Loads persisted internal workbench state for `project_root`, returning `None` if absent or corrupt.
pub fn load_project_workbench_state(project_root: &Path) -> Option<PersistedWorkbenchState> {
    let path = workbench_state_path(project_root);
    let bytes = std::fs::read(&path).ok()?;
    serde_json::from_slice::<PersistedWorkbenchState>(&bytes).ok()
}

/// Atomically saves `state` to `<project_root>/.viva/workbench_state.json`.
pub fn save_project_workbench_state(
    project_root: &Path,
    state: &PersistedWorkbenchState,
) -> std::io::Result<()> {
    let target = workbench_state_path(project_root);
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = serde_json::to_vec_pretty(state)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let tmp = target.with_extension("json.tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, &target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn workbench_state_roundtrips_atomically_and_handles_missing_or_corrupt_files() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root =
            std::env::temp_dir().join(format!("viva-wb-state-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();

        assert!(load_project_workbench_state(&root).is_none());

        let saved = PersistedWorkbenchState {
            version: WORKBENCH_STATE_VERSION,
            playhead_sec: 4.75,
            timeline_px_per_sec: 112.0,
            selected_clip_id: Some("shot-a".into()),
            show_safe_zones: true,
            inspector_overlay_open: true,
            bottom_tab: "transcript".into(),
            snap_enabled: false,
            show_change_highlights: false,
            read_only_permission: true,
            center_surface: PersistedCenterSurface::DocumentEditor {
                rel_path: "DESIGN.md".into(),
            },
            open_tab_ids: vec!["sess-1".into(), "sess-2".into()],
            active_session_id: Some("sess-2".into()),
            composer_draft: "把开场压缩到 3 秒".into(),
        };
        save_project_workbench_state(&root, &saved).expect("save workbench state");
        let loaded = load_project_workbench_state(&root).expect("load workbench state");
        assert_eq!(loaded, saved);

        // Corrupt JSON gracefully returns None
        std::fs::write(workbench_state_path(&root), b"{not-valid-json").unwrap();
        assert!(load_project_workbench_state(&root).is_none());

        let _ = std::fs::remove_dir_all(&root);
    }
}
