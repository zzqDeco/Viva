//! UI state and pure headless helpers for the canvas bottom area (`Timeline ⇄ Transcript`).

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::ui::chat::{ChangeKind, TimelineChangeHighlight, TimelineChangeRegion};
use viva_coreai::MediaMap;
use viva_timeline::{ClipKind, TimelineDocument};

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

/// Per-workbench UI state for the canvas bottom area (owned by `timeline`).
#[derive(Debug, Clone)]
pub struct TimelineUiState {
    /// Active tab (`Timeline` vs `Transcript`).
    pub active_tab: BottomPanelTab,
    /// Collapsed by default (`false`) to present a slim simplified strip for creators.
    pub expanded: bool,
    /// Currently hovered clip ID for hover state styling.
    pub hovered_clip_id: Option<String>,
    /// Currently hovered track ID (e.g. for asset drop feedback).
    pub hovered_track_id: Option<String>,
    /// Whether agent-turn diff highlights are shown on the timeline.
    pub show_change_highlights: bool,
    /// Current word-level selection in the transcript editor.
    pub transcript_selection: Option<TranscriptWordSelection>,
    /// Shared cancellation flag for an active speech transcription background job.
    pub transcribe_cancel: Option<Arc<AtomicBool>>,
}

impl Default for TimelineUiState {
    fn default() -> Self {
        Self {
            active_tab: BottomPanelTab::Timeline,
            expanded: false,
            hovered_clip_id: None,
            hovered_track_id: None,
            show_change_highlights: true,
            transcript_selection: None,
            transcribe_cancel: None,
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
}
