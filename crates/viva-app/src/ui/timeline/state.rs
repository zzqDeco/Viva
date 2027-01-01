//! UI state and pure headless helpers for the canvas bottom area (`Timeline ⇄ Transcript`).

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use gpui::{Bounds, Pixels, ScrollHandle};
use parking_lot::Mutex;

use crate::ui::chat::{ChangeKind, TimelineChangeHighlight, TimelineChangeRegion};
use viva_coreai::MediaMap;
use viva_timeline::{Clip, ClipKind, TimelineDocument, Track};

/// Active mode of the collapsible canvas bottom area.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BottomPanelTab {
    #[default]
    Timeline,
    Transcript,
}

impl BottomPanelTab {
    pub fn as_index(self) -> usize {
        match self {
            Self::Timeline => 0,
            Self::Transcript => 1,
        }
    }

    pub fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Transcript,
            _ => Self::Timeline,
        }
    }
}

/// Visual classification of a timeline clip for semantic track coloring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackColorCategory {
    Video,
    Audio,
    Text,
}

impl TrackColorCategory {
    pub fn from_clip_kind(kind: &ClipKind) -> Self {
        match kind {
            ClipKind::Video { .. } | ClipKind::Image { .. } => Self::Video,
            ClipKind::Audio { .. } => Self::Audio,
            ClipKind::Component { .. } => Self::Text,
        }
    }
}

/// Contiguous word selection in the transcript editor for a single asset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptWordSelection {
    pub asset_id: String,
    pub anchor_word_id: String,
    pub focus_word_id: String,
}

/// Resolved word selection range with ordered word IDs and timeline span.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedWordSelection {
    pub asset_id: String,
    pub word_ids: Vec<String>,
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Active interaction tool on the multi-track timeline (`A` Select vs `B` Razor Blade).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimelineToolMode {
    #[default]
    Select,
    Blade,
}

impl TimelineToolMode {
    pub fn as_index(self) -> usize {
        match self {
            Self::Select => 0,
            Self::Blade => 1,
        }
    }

    pub fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::Blade,
            _ => Self::Select,
        }
    }
}

/// Live hover preview state for the Razor Blade (`B`) tool over a specific clip.
#[derive(Debug, Clone, PartialEq)]
pub struct BladeHoverPreview {
    pub track_id: String,
    pub clip_id: String,
    pub time_sec: f64,
}

/// Anchored right-click context menu state for a timeline clip.
#[derive(Debug, Clone, PartialEq)]
pub struct TimelineClipContextMenu {
    pub clip_id: String,
    pub track_id: String,
    pub time_sec: f64,
    pub x_px: f32,
    pub y_px: f32,
}

/// Per-workbench UI state for the canvas bottom area (owned by `timeline`).
#[derive(Debug, Clone)]
pub struct TimelineUiState {
    /// Active tab (`Timeline` vs `Transcript`).
    pub active_tab: BottomPanelTab,
    /// Collapsed by default (`false`) to present a slim simplified strip for creators.
    pub expanded: bool,
    /// Active timeline editing tool (`Select` vs `Blade`).
    pub tool_mode: TimelineToolMode,
    /// Live razor-blade hover preview indicator when hovering a clip in `Blade` mode.
    pub blade_hover: Option<BladeHoverPreview>,
    /// Whether magnetic snapping to playhead/markers/clip edges is enabled (default `true`).
    pub snap_enabled: bool,
    /// Active magnetic snap alignment guide timestamp rendered across all lanes while dragging/cutting.
    pub active_snap_guide_sec: Option<f64>,
    /// Open right-click context menu for a timeline clip, if any.
    pub context_menu: Option<TimelineClipContextMenu>,
    /// Clip ID for which the user requested the detailed Inspector (consumed by Wave 2 Slide-Over Inspector).
    pub inspect_requested_for_clip: Option<String>,
    /// Clip ID for which the user requested prompting the AI assistant (consumed by Wave 2 shell).
    pub ai_prompt_requested_for_clip: Option<String>,
    /// Scroll handle tracking horizontal offset and viewport bounds of the timeline lanes canvas.
    pub lanes_scroll_handle: ScrollHandle,
    /// Prepainted window bounds of the timeline panel container for context-menu viewport clamping.
    pub timeline_container_bounds: Arc<Mutex<Option<Bounds<Pixels>>>>,
    /// Currently hovered clip ID for hover state styling.
    pub hovered_clip_id: Option<String>,
    /// Currently hovered track ID (e.g. for asset drop or cross-track drag feedback).
    pub hovered_track_id: Option<String>,
    /// Whether agent-turn diff highlights are shown on the timeline.
    pub show_change_highlights: bool,
    /// Current word-level selection in the transcript editor.
    pub transcript_selection: Option<TranscriptWordSelection>,
    /// Shared cancellation flag for an active speech transcription background job.
    pub transcribe_cancel: Option<Arc<AtomicBool>>,
    /// Whether newly imported audio/video assets are automatically transcribed in the background.
    pub auto_ingest_enabled: bool,
    /// FIFO queue of asset IDs waiting for background auto-ingest transcription & silence detection.
    pub auto_ingest_queue: VecDeque<String>,
    /// Asset ID currently running in the background auto-ingest pipeline, if any.
    pub auto_ingest_active_asset: Option<String>,
    /// Number of assets completed in the current auto-ingest batch.
    pub auto_ingest_done_count: usize,
    /// Total number of assets queued in the current auto-ingest batch.
    pub auto_ingest_total_count: usize,
}

impl Default for TimelineUiState {
    fn default() -> Self {
        Self {
            active_tab: BottomPanelTab::Timeline,
            expanded: false,
            tool_mode: TimelineToolMode::Select,
            blade_hover: None,
            snap_enabled: true,
            active_snap_guide_sec: None,
            context_menu: None,
            inspect_requested_for_clip: None,
            ai_prompt_requested_for_clip: None,
            lanes_scroll_handle: ScrollHandle::new(),
            timeline_container_bounds: Arc::new(Mutex::new(None)),
            hovered_clip_id: None,
            hovered_track_id: None,
            show_change_highlights: true,
            transcript_selection: None,
            transcribe_cancel: None,
            auto_ingest_enabled: true,
            auto_ingest_queue: VecDeque::new(),
            auto_ingest_active_asset: None,
            auto_ingest_done_count: 0,
            auto_ingest_total_count: 0,
        }
    }
}

impl TimelineUiState {
    pub fn toggle_expanded(&mut self) {
        self.expanded = !self.expanded;
    }

    pub fn set_tab(&mut self, tab: BottomPanelTab) {
        self.active_tab = tab;
    }

    /// Returns `true` when background auto-ingest is currently processing or has queued assets.
    pub fn is_auto_ingest_busy(&self) -> bool {
        self.auto_ingest_active_asset.is_some() || !self.auto_ingest_queue.is_empty()
    }

    /// Resets auto-ingest batch progress counters once no asset is active or queued.
    pub fn reset_auto_ingest_counters_if_idle(&mut self) {
        if !self.is_auto_ingest_busy() {
            self.auto_ingest_done_count = 0;
            self.auto_ingest_total_count = 0;
        }
    }

    /// Selects a single word (or extends the selection when `extend` is `true` on the same asset).
    pub fn select_word(&mut self, asset_id: &str, word_id: &str, extend: bool) {
        if extend
            && let Some(ref mut sel) = self.transcript_selection
            && sel.asset_id == asset_id
        {
            sel.focus_word_id = word_id.to_string();
            return;
        }
        self.transcript_selection = Some(TranscriptWordSelection {
            asset_id: asset_id.to_string(),
            anchor_word_id: word_id.to_string(),
            focus_word_id: word_id.to_string(),
        });
    }

    pub fn clear_transcript_selection(&mut self) {
        self.transcript_selection = None;
    }

    /// Resolves the active word selection against the current `media_map`.
    /// Returns `None` if the asset or referenced words no longer exist.
    pub fn resolve_transcript_selection(
        &self,
        media_map: &MediaMap,
    ) -> Option<ResolvedWordSelection> {
        let sel = self.transcript_selection.as_ref()?;
        let asset = media_map.assets.get(&sel.asset_id)?;
        let anchor_idx = asset
            .words
            .iter()
            .position(|w| w.word_id == sel.anchor_word_id)?;
        let focus_idx = asset
            .words
            .iter()
            .position(|w| w.word_id == sel.focus_word_id)
            .unwrap_or(anchor_idx);
        let (lo, hi) = if anchor_idx <= focus_idx {
            (anchor_idx, focus_idx)
        } else {
            (focus_idx, anchor_idx)
        };
        let slice = &asset.words[lo..=hi];
        if slice.is_empty() {
            return None;
        }
        let start_sec = slice
            .iter()
            .map(|w| w.start_sec)
            .fold(f64::INFINITY, f64::min);
        let end_sec = slice.iter().map(|w| w.end_sec).fold(0.0_f64, f64::max);
        Some(ResolvedWordSelection {
            asset_id: sel.asset_id.clone(),
            word_ids: slice.iter().map(|w| w.word_id.clone()).collect(),
            start_sec: start_sec.max(0.0),
            end_sec: end_sec.max(start_sec.max(0.0)),
        })
    }

    /// Returns the set of word IDs currently selected for `asset_id`.
    pub fn selected_word_id_set(&self, media_map: &MediaMap, asset_id: &str) -> HashSet<String> {
        match self.resolve_transcript_selection(media_map) {
            Some(resolved) if resolved.asset_id == asset_id => {
                resolved.word_ids.into_iter().collect()
            }
            _ => HashSet::new(),
        }
    }
}

/// Finds the first timeline clip overlapping `[start_sec, end_sec]` (preferring non-hidden video/audio clips).
pub fn find_clip_for_time_span(
    doc: &TimelineDocument,
    start_sec: f64,
    end_sec: f64,
) -> Option<String> {
    let lo = start_sec.min(end_sec);
    let hi = end_sec.max(start_sec).max(lo + 1e-3);
    let mut fallback: Option<String> = None;
    for track in &doc.tracks {
        if track.hidden {
            continue;
        }
        for clip in &track.clips {
            let clip_end = clip.end();
            if clip_end > lo + 1e-4 && clip.start < hi - 1e-4 {
                if matches!(clip.kind, ClipKind::Video { .. } | ClipKind::Audio { .. }) {
                    return Some(clip.id.clone());
                }
                if fallback.is_none() {
                    fallback = Some(clip.id.clone());
                }
            }
        }
    }
    fallback
}

/// Returns the highlight regions that apply to a specific track (`track_id`).
pub fn regions_for_track<'a>(
    highlight: Option<&'a TimelineChangeHighlight>,
    track_id: &str,
) -> Vec<&'a TimelineChangeRegion> {
    let Some(hl) = highlight else {
        return Vec::new();
    };
    hl.regions
        .iter()
        .filter(|r| match r.track_id.as_deref() {
            Some(tid) => tid == track_id,
            None => true,
        })
        .collect()
}

/// Picks the highest-priority `ChangeKind` touching `clip_id` (`Removed` > `Added` > `Changed`).
pub fn change_kind_for_clip(
    highlight: Option<&TimelineChangeHighlight>,
    clip_id: &str,
) -> Option<ChangeKind> {
    let hl = highlight?;
    let mut found: Option<ChangeKind> = None;
    for r in &hl.regions {
        if r.clip_id.as_deref() == Some(clip_id) {
            found = match (found, r.kind) {
                (_, ChangeKind::Removed) | (Some(ChangeKind::Removed), _) => {
                    Some(ChangeKind::Removed)
                }
                (_, ChangeKind::Added) | (Some(ChangeKind::Added), _) => Some(ChangeKind::Added),
                _ => Some(ChangeKind::Changed),
            };
        }
    }
    found
}

/// Normalized `[left_frac, width_frac]` span inside `[0.0, 1.0]` for rendering overview strips.
pub fn normalized_span(start_sec: f64, end_sec: f64, total_duration: f64) -> Option<(f32, f32)> {
    if !total_duration.is_finite() || total_duration <= 1e-4 {
        return None;
    }
    let s = if start_sec.is_finite() {
        start_sec.clamp(0.0, total_duration)
    } else {
        0.0
    };
    let e = if end_sec.is_finite() {
        end_sec.clamp(s, total_duration)
    } else {
        s
    };
    let left = (s / total_duration) as f32;
    let width = ((e - s) / total_duration).max(0.008) as f32;
    Some((left.clamp(0.0, 1.0), width.min((1.0 - left).max(0.0))))
}

/// Counts all clips across all tracks in the timeline document.
pub fn total_clip_count(doc: &TimelineDocument) -> usize {
    doc.tracks.iter().map(|t| t.clips.len()).sum()
}

/// Counts highlight regions in `highlight` (returns `0` when `None`).
pub fn total_change_region_count(highlight: Option<&TimelineChangeHighlight>) -> usize {
    highlight.map(|h| h.regions.len()).unwrap_or(0)
}

/// Collects sorted, deduplicated magnetic snap timestamps across the timeline:
/// `0.0`, `playhead_sec`, all marker timestamps, and every clip's `start` and `end()` across all
/// tracks excluding `exclude_clip_id`.
pub fn collect_snap_candidates(
    doc: &TimelineDocument,
    playhead_sec: f64,
    exclude_clip_id: Option<&str>,
) -> Vec<f64> {
    let mut pts = Vec::with_capacity(doc.markers.len() + 16);
    pts.push(0.0);
    if playhead_sec.is_finite() {
        pts.push(playhead_sec.max(0.0));
    }
    for marker in &doc.markers {
        if marker.t.is_finite() {
            pts.push(marker.t.max(0.0));
        }
    }
    for track in &doc.tracks {
        for clip in &track.clips {
            if exclude_clip_id == Some(clip.id.as_str()) {
                continue;
            }
            if clip.start.is_finite() {
                pts.push(clip.start.max(0.0));
            }
            let end = clip.end();
            if end.is_finite() {
                pts.push(end.max(0.0));
            }
        }
    }
    pts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut deduped: Vec<f64> = Vec::with_capacity(pts.len());
    for t in pts {
        if deduped.last().is_none_or(|&prev| (t - prev).abs() > 1e-6) {
            deduped.push(t);
        }
    }
    deduped
}

/// Snaps `raw_sec` to the nearest candidate in `candidates` whose screen distance is within
/// `threshold_px` at `px_per_sec`. Returns `None` when `snap_disabled` is `true` or no candidate
/// falls within the pixel threshold.
pub fn compute_magnetic_snap(
    raw_sec: f64,
    candidates: &[f64],
    px_per_sec: f32,
    threshold_px: f32,
    snap_disabled: bool,
) -> Option<f64> {
    if snap_disabled
        || !raw_sec.is_finite()
        || !px_per_sec.is_finite()
        || px_per_sec <= 0.0
        || !threshold_px.is_finite()
        || threshold_px <= 0.0
    {
        return None;
    }
    let threshold_sec = (threshold_px / px_per_sec) as f64;
    let mut best: Option<(f64, f64)> = None;
    for &cand in candidates {
        if !cand.is_finite() {
            continue;
        }
        let dist = (cand - raw_sec).abs();
        if dist <= threshold_sec + 1e-9 && best.is_none_or(|(best_dist, _)| dist < best_dist) {
            best = Some((dist, cand));
        }
    }
    best.map(|(_, cand)| cand)
}

/// Returns `true` when `clip` can legally reside on `target_track`:
/// returns `false` if `target_track.locked`; returns `true` if `target_track.clips` is empty or
/// its first clip shares the same [`TrackColorCategory`] as `clip`.
pub fn tracks_compatible_for_clip(target_track: &Track, clip: &Clip) -> bool {
    if target_track.locked {
        return false;
    }
    let Some(first) = target_track.clips.first() else {
        return true;
    };
    TrackColorCategory::from_clip_kind(&first.kind)
        == TrackColorCategory::from_clip_kind(&clip.kind)
}

/// Resolves the hovered destination track index during vertical clip dragging using
/// `lane_height_px` row increments relative to drag start.
pub fn resolve_drag_target_track_idx(
    orig_track_idx: usize,
    start_mouse_y: f32,
    current_mouse_y: f32,
    lane_height_px: f32,
    track_count: usize,
) -> usize {
    if track_count == 0 || !lane_height_px.is_finite() || lane_height_px <= 0.0 {
        return 0;
    }
    let dy = if current_mouse_y.is_finite() && start_mouse_y.is_finite() {
        current_mouse_y - start_mouse_y
    } else {
        0.0
    };
    let row_delta = (dy / lane_height_px).round() as isize;
    (orig_track_idx as isize + row_delta).clamp(0, (track_count - 1) as isize) as usize
}

/// Computes the new positive horizontal scroll offset `new_scroll_x` after zooming from
/// `old_px_per_sec` to `new_px_per_sec` so the timeline timestamp directly under
/// `cursor_viewport_x` remains anchored stationary on screen.
pub fn compute_anchored_zoom_scroll_x(
    old_scroll_x: f32,
    cursor_viewport_x: f32,
    old_px_per_sec: f32,
    new_px_per_sec: f32,
) -> f32 {
    if !old_px_per_sec.is_finite()
        || old_px_per_sec <= 0.0
        || !new_px_per_sec.is_finite()
        || new_px_per_sec <= 0.0
    {
        return if old_scroll_x.is_finite() {
            old_scroll_x.max(0.0)
        } else {
            0.0
        };
    }
    let sx = if old_scroll_x.is_finite() {
        old_scroll_x.max(0.0)
    } else {
        0.0
    };
    let cx = if cursor_viewport_x.is_finite() {
        cursor_viewport_x.max(0.0)
    } else {
        0.0
    };
    let anchor_sec = (sx + cx).max(0.0) / old_px_per_sec;
    (anchor_sec * new_px_per_sec - cx).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use viva_coreai::{MediaAssetEntry, WordTimestamp};
    use viva_timeline::{Clip, Track};

    fn sample_media_map() -> MediaMap {
        let mut map = MediaMap::default();
        map.assets.insert(
            "a1".to_string(),
            MediaAssetEntry {
                asset_id: "a1".to_string(),
                display_name: "intro.mp4".to_string(),
                media_path: "media/intro.mp4".to_string(),
                duration_sec: 10.0,
                width: Some(1920),
                height: Some(1080),
                words: vec![
                    WordTimestamp {
                        word_id: "w1".to_string(),
                        text: "Hello".to_string(),
                        start_sec: 0.2,
                        end_sec: 0.6,
                        confidence: 0.99,
                    },
                    WordTimestamp {
                        word_id: "w2".to_string(),
                        text: "world".to_string(),
                        start_sec: 0.7,
                        end_sec: 1.2,
                        confidence: 0.98,
                    },
                    WordTimestamp {
                        word_id: "w3".to_string(),
                        text: "today".to_string(),
                        start_sec: 1.3,
                        end_sec: 1.9,
                        confidence: 0.97,
                    },
                ],
                analyzed_spans: Vec::new(),
                issued_receipts: HashSet::new(),
            },
        );
        map
    }

    fn sample_doc() -> TimelineDocument {
        let mut doc = TimelineDocument {
            id: "test".to_string(),
            composition_id: "comp-1".to_string(),
            title: "Test".to_string(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 0.0,
            main_magnet_track_id: Some("v1".to_string()),
            transitions: Vec::new(),
            markers: Vec::new(),
            tracks: vec![Track {
                id: "v1".to_string(),
                name: "Main Video".to_string(),
                muted: false,
                locked: false,
                hidden: false,
                duck_spans: Vec::new(),
                clips: vec![
                    Clip {
                        id: "c1".to_string(),
                        label: Some("Intro".to_string()),
                        start: 0.0,
                        duration: 3.0,
                        playback_rate: None,
                        volume: None,
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: Vec::new(),
                        style: None,
                        kind: ClipKind::Video {
                            src: "media/intro.mp4".to_string(),
                            media_start: 0.0,
                            muted: false,
                        },
                    },
                    Clip {
                        id: "c2".to_string(),
                        label: Some("Body".to_string()),
                        start: 3.0,
                        duration: 4.0,
                        playback_rate: None,
                        volume: None,
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: Vec::new(),
                        style: None,
                        kind: ClipKind::Audio {
                            src: "media/bgm.wav".to_string(),
                            media_start: 0.0,
                        },
                    },
                ],
            }],
        };
        doc.recompute_duration();
        doc
    }

    #[test]
    fn timeline_ui_state_defaults_collapsed_on_timeline_tab() {
        let state = TimelineUiState::default();
        assert_eq!(state.active_tab, BottomPanelTab::Timeline);
        assert!(!state.expanded);
        assert!(state.show_change_highlights);
        assert!(state.transcript_selection.is_none());
    }

    #[test]
    fn transcript_word_selection_supports_single_and_reverse_range() {
        let map = sample_media_map();
        let mut state = TimelineUiState::default();

        state.select_word("a1", "w3", false);
        let r1 = state.resolve_transcript_selection(&map).unwrap();
        assert_eq!(r1.word_ids, vec!["w3"]);
        assert!((r1.start_sec - 1.3).abs() < 1e-6);
        assert!((r1.end_sec - 1.9).abs() < 1e-6);

        // Shift+click earlier word selects w1..=w3 in chronological order
        state.select_word("a1", "w1", true);
        let r2 = state.resolve_transcript_selection(&map).unwrap();
        assert_eq!(r2.word_ids, vec!["w1", "w2", "w3"]);
        assert!((r2.start_sec - 0.2).abs() < 1e-6);
        assert!((r2.end_sec - 1.9).abs() < 1e-6);

        // Clicking a different asset resets selection
        state.select_word("other", "x1", true);
        assert!(state.resolve_transcript_selection(&map).is_none());
    }

    #[test]
    fn change_highlight_filtering_and_priority() {
        let hl = TimelineChangeHighlight {
            revision_id: Some("rev-2".to_string()),
            regions: vec![
                TimelineChangeRegion {
                    start_sec: 1.0,
                    end_sec: 2.0,
                    kind: ChangeKind::Changed,
                    track_id: Some("v1".to_string()),
                    clip_id: Some("c1".to_string()),
                },
                TimelineChangeRegion {
                    start_sec: 2.0,
                    end_sec: 3.0,
                    kind: ChangeKind::Added,
                    track_id: Some("v1".to_string()),
                    clip_id: Some("c1".to_string()),
                },
                TimelineChangeRegion {
                    start_sec: 4.0,
                    end_sec: 5.0,
                    kind: ChangeKind::Removed,
                    track_id: None,
                    clip_id: None,
                },
            ],
        };

        assert_eq!(regions_for_track(Some(&hl), "v1").len(), 3);
        assert_eq!(regions_for_track(Some(&hl), "a1").len(), 1);
        assert_eq!(
            change_kind_for_clip(Some(&hl), "c1"),
            Some(ChangeKind::Added)
        );
        assert_eq!(change_kind_for_clip(Some(&hl), "c2"), None);
        assert_eq!(total_change_region_count(Some(&hl)), 3);
    }

    #[test]
    fn find_clip_for_time_span_and_normalized_span() {
        let doc = sample_doc();
        assert_eq!(
            find_clip_for_time_span(&doc, 0.5, 1.0).as_deref(),
            Some("c1")
        );
        assert_eq!(
            find_clip_for_time_span(&doc, 4.0, 4.5).as_deref(),
            Some("c2")
        );
        assert_eq!(find_clip_for_time_span(&doc, 9.0, 9.5), None);

        assert_eq!(normalized_span(0.0, 0.0, 0.0), None);
        let (left, width) = normalized_span(2.0, 4.0, 8.0).unwrap();
        assert!((left - 0.25).abs() < 1e-5);
        assert!((width - 0.25).abs() < 1e-5);
    }

    #[test]
    fn transcribe_cancel_defaults_none_and_clones_shared_flag() {
        use std::sync::atomic::Ordering;

        let mut state = TimelineUiState::default();
        assert!(state.transcribe_cancel.is_none());

        let flag = Arc::new(AtomicBool::new(false));
        state.transcribe_cancel = Some(flag.clone());
        let cloned = state.clone();
        flag.store(true, Ordering::Relaxed);
        assert!(
            cloned
                .transcribe_cancel
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Relaxed))
        );
    }

    #[test]
    fn timeline_locale_trim_edge_out_and_transcript_keys_have_zh_cn_parity() {
        use rust_i18n::t;

        assert_eq!(t!("timeline.status.trim_edge_in", locale = "en"), "in");
        assert_eq!(t!("timeline.status.trim_edge_in", locale = "zh-CN"), "入点");
        assert_eq!(t!("timeline.status.trim_edge_out", locale = "en"), "out");
        assert_eq!(
            t!("timeline.status.trim_edge_out", locale = "zh-CN"),
            "出点"
        );

        for key in [
            "timeline.transcript.busy",
            "timeline.transcript.cancelled",
            "timeline.status.import_unsupported",
            "timeline.toolbar.tool_select",
            "timeline.toolbar.tool_blade",
            "timeline.toolbar.tool_mode_label",
            "timeline.toolbar.snap",
            "timeline.toolbar.snap_tooltip",
            "timeline.context_menu.split_here",
            "timeline.context_menu.duplicate",
            "timeline.context_menu.mute",
            "timeline.context_menu.unmute",
            "timeline.context_menu.disable",
            "timeline.context_menu.enable",
            "timeline.context_menu.delete",
            "timeline.context_menu.prompt_ai",
            "timeline.context_menu.smart_actions_title",
            "timeline.context_menu.action_transcribe",
            "timeline.context_menu.action_vad",
            "timeline.context_menu.action_denoise",
            "timeline.context_menu.action_ocr",
            "timeline.context_menu.action_matte",
            "timeline.context_menu.inspect",
            "timeline.status.tool_select",
            "timeline.status.tool_blade",
            "timeline.status.snap_enabled",
            "timeline.status.snap_disabled",
        ] {
            for locale in ["en", "zh-CN"] {
                let resolved = t!(key, locale = locale);
                assert_ne!(
                    resolved.as_ref(),
                    key,
                    "missing translation for {key} ({locale})"
                );
                assert!(!resolved.trim().is_empty());
            }
        }
    }

    #[test]
    fn timeline_tool_mode_defaults_and_index_roundtrip() {
        assert_eq!(TimelineToolMode::default(), TimelineToolMode::Select);
        assert_eq!(TimelineToolMode::Select.as_index(), 0);
        assert_eq!(TimelineToolMode::Blade.as_index(), 1);
        assert_eq!(TimelineToolMode::from_index(0), TimelineToolMode::Select);
        assert_eq!(TimelineToolMode::from_index(1), TimelineToolMode::Blade);
        assert_eq!(TimelineToolMode::from_index(99), TimelineToolMode::Select);

        let state = TimelineUiState::default();
        assert_eq!(state.tool_mode, TimelineToolMode::Select);
        assert!(state.snap_enabled);
        assert!(state.blade_hover.is_none());
        assert!(state.active_snap_guide_sec.is_none());
        assert!(state.context_menu.is_none());
        assert!(state.inspect_requested_for_clip.is_none());
        assert!(state.ai_prompt_requested_for_clip.is_none());
    }

    #[test]
    fn magnetic_snap_hits_misses_shift_bypass_and_excludes_dragged_clip() {
        let mut doc = sample_doc();
        doc.markers.push(viva_timeline::MarkerItem {
            id: "mk-1".to_string(),
            t: 5.5,
            label: "Beat".to_string(),
            kind: "beat".to_string(),
        });

        // Candidates without excluding anything: 0.0, 1.25 (playhead), 3.0 (c1 end / c2 start), 5.5 (marker), 7.0 (c2 end)
        let all_candidates = collect_snap_candidates(&doc, 1.25, None);
        assert!(all_candidates.iter().any(|&t| (t - 0.0).abs() < 1e-6));
        assert!(all_candidates.iter().any(|&t| (t - 1.25).abs() < 1e-6));
        assert!(all_candidates.iter().any(|&t| (t - 3.0).abs() < 1e-6));
        assert!(all_candidates.iter().any(|&t| (t - 5.5).abs() < 1e-6));
        assert!(all_candidates.iter().any(|&t| (t - 7.0).abs() < 1e-6));

        // Excluding c2 removes 7.0 (while 3.0 remains because c1 ends at 3.0)
        let excl_c2 = collect_snap_candidates(&doc, 1.25, Some("c2"));
        assert!(!excl_c2.iter().any(|&t| (t - 7.0).abs() < 1e-6));
        assert!(excl_c2.iter().any(|&t| (t - 3.0).abs() < 1e-6));

        // At 80 px/s, 8.0 px threshold = 0.10 s
        // Hit within 8px (0.06s away from marker 5.5)
        let hit = compute_magnetic_snap(5.56, &all_candidates, 80.0, 8.0, false);
        assert_eq!(hit, Some(5.5));

        // Miss outside 8px (0.20s away from marker 5.5)
        let miss = compute_magnetic_snap(5.70, &all_candidates, 80.0, 8.0, false);
        assert_eq!(miss, None);

        // Shift bypass (`snap_disabled = true`) suppresses snap even on exact hit
        let bypassed = compute_magnetic_snap(5.50, &all_candidates, 80.0, 8.0, true);
        assert_eq!(bypassed, None);
    }

    #[test]
    fn tracks_compatible_for_clip_checks_lock_empty_and_category() {
        let doc = sample_doc();
        let video_clip = doc.tracks[0].clips[0].clone();
        let audio_clip = doc.tracks[0].clips[1].clone();

        let empty_unlocked = Track {
            id: "empty-1".into(),
            name: "Empty".into(),
            hidden: false,
            muted: false,
            locked: false,
            duck_spans: vec![],
            clips: vec![],
        };
        assert!(tracks_compatible_for_clip(&empty_unlocked, &video_clip));
        assert!(tracks_compatible_for_clip(&empty_unlocked, &audio_clip));

        let locked_empty = Track {
            locked: true,
            ..empty_unlocked.clone()
        };
        assert!(!tracks_compatible_for_clip(&locked_empty, &video_clip));

        let video_track = Track {
            id: "v2".into(),
            name: "Video 2".into(),
            clips: vec![video_clip.clone()],
            ..empty_unlocked.clone()
        };
        assert!(tracks_compatible_for_clip(&video_track, &video_clip));
        assert!(!tracks_compatible_for_clip(&video_track, &audio_clip));

        let image_clip = Clip {
            id: "img-1".into(),
            kind: ClipKind::Image {
                src: "media/poster.png".into(),
            },
            ..video_clip.clone()
        };
        // Images share TrackColorCategory::Video with Video clips
        assert!(tracks_compatible_for_clip(&video_track, &image_clip));

        let audio_track = Track {
            id: "a1".into(),
            name: "Audio 1".into(),
            clips: vec![audio_clip.clone()],
            ..empty_unlocked
        };
        assert!(tracks_compatible_for_clip(&audio_track, &audio_clip));
        assert!(!tracks_compatible_for_clip(&audio_track, &video_clip));
    }

    #[test]
    fn resolve_drag_target_track_idx_steps_and_clamps() {
        assert_eq!(resolve_drag_target_track_idx(1, 100.0, 100.0, 36.0, 4), 1);
        assert_eq!(resolve_drag_target_track_idx(1, 100.0, 136.0, 36.0, 4), 2);
        assert_eq!(resolve_drag_target_track_idx(1, 100.0, 64.0, 36.0, 4), 0);
        assert_eq!(resolve_drag_target_track_idx(1, 100.0, 999.0, 36.0, 4), 3);
        assert_eq!(resolve_drag_target_track_idx(1, 100.0, -500.0, 36.0, 4), 0);
    }

    #[test]
    fn compute_anchored_zoom_scroll_x_preserves_cursor_timestamp_invariant() {
        let old_scroll_x = 240.0_f32;
        let cursor_x = 180.0_f32;
        let old_pps = 56.0_f32;
        let expected_anchor = (old_scroll_x + cursor_x) / old_pps;

        // Zoom in (56 -> 112 px/sec)
        let zoomed_in_scroll =
            compute_anchored_zoom_scroll_x(old_scroll_x, cursor_x, old_pps, 112.0);
        let anchor_after_in = (zoomed_in_scroll + cursor_x) / 112.0;
        assert!(
            (anchor_after_in - expected_anchor).abs() < 1e-3,
            "zoom-in anchor drifted: expected {expected_anchor}, got {anchor_after_in}"
        );

        // Zoom out (112 -> 40 px/sec)
        let zoomed_out_scroll =
            compute_anchored_zoom_scroll_x(zoomed_in_scroll, cursor_x, 112.0, 40.0);
        let anchor_after_out = (zoomed_out_scroll + cursor_x) / 40.0;
        assert!(
            (anchor_after_out - expected_anchor).abs() < 1e-3,
            "zoom-out anchor drifted: expected {expected_anchor}, got {anchor_after_out}"
        );

        // Zooming out near timeline start clamps cleanly at 0.0 (never negative)
        let clamped_zero = compute_anchored_zoom_scroll_x(10.0, 200.0, 100.0, 25.0);
        assert_eq!(clamped_zero, 0.0);
    }

    #[test]
    fn auto_ingest_state_defaults_busy_flag_and_idle_counter_reset() {
        let mut state = TimelineUiState::default();
        assert!(state.auto_ingest_enabled);
        assert!(state.auto_ingest_queue.is_empty());
        assert!(state.auto_ingest_active_asset.is_none());
        assert_eq!(state.auto_ingest_done_count, 0);
        assert_eq!(state.auto_ingest_total_count, 0);
        assert!(!state.is_auto_ingest_busy());

        state.auto_ingest_queue.push_back("a1".to_string());
        state.auto_ingest_done_count = 1;
        state.auto_ingest_total_count = 3;
        assert!(state.is_auto_ingest_busy());
        state.reset_auto_ingest_counters_if_idle();
        assert_eq!(state.auto_ingest_done_count, 1);
        assert_eq!(state.auto_ingest_total_count, 3);

        state.auto_ingest_queue.clear();
        state.auto_ingest_active_asset = Some("a1".to_string());
        assert!(state.is_auto_ingest_busy());
        state.reset_auto_ingest_counters_if_idle();
        assert_eq!(state.auto_ingest_done_count, 1);
        assert_eq!(state.auto_ingest_total_count, 3);

        state.auto_ingest_active_asset = None;
        assert!(!state.is_auto_ingest_busy());
        state.reset_auto_ingest_counters_if_idle();
        assert_eq!(state.auto_ingest_done_count, 0);
        assert_eq!(state.auto_ingest_total_count, 0);
    }

    #[test]
    fn auto_ingest_locale_keys_have_en_and_zh_cn_parity() {
        use rust_i18n::t;

        for key in [
            "timeline.transcript.auto_ingest_on",
            "timeline.transcript.auto_ingest_off",
            "timeline.transcript.auto_ingest_tooltip",
            "timeline.transcript.auto_ingest_detail",
            "timeline.transcript.auto_ingest_enabled",
            "timeline.transcript.auto_ingest_disabled",
        ] {
            for locale in ["en", "zh-CN"] {
                let resolved = t!(key, locale = locale);
                assert_ne!(resolved.as_ref(), key, "missing {key} ({locale})");
                assert!(!resolved.trim().is_empty());
            }
        }
        for locale in ["en", "zh-CN"] {
            let running = t!(
                "timeline.transcript.auto_ingest_running",
                locale = locale,
                name = "clip.mp4",
                done = 1,
                total = 3
            );
            assert!(running.contains("clip.mp4"));
            assert!(running.contains("1/3"));

            let done = t!(
                "timeline.transcript.auto_ingest_done",
                locale = locale,
                name = "clip.mp4",
                segments = 2,
                words = 14
            );
            assert!(done.contains("clip.mp4"));
            assert!(done.contains("14"));

            let failed = t!(
                "timeline.transcript.auto_ingest_failed",
                locale = locale,
                name = "clip.mp4",
                error = "missing"
            );
            assert!(failed.contains("clip.mp4"));
            assert!(failed.contains("missing"));
        }
    }
}
