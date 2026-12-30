//! Revision-bound timeline change tracking, diff computation, and shared highlight types.
//!
//! `ChangeKind`, `TimelineChangeRegion`, and `TimelineChangeHighlight` are the shared contract
//! consumed by `ui::timeline` to highlight regions modified by the latest agent turn.

use std::collections::{BTreeMap, BTreeSet};
use viva_timeline::{Clip, ClipKind, TimelineDocument};

/// Classification of a timeline change produced by an agent turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeKind {
    Added,
    Removed,
    Changed,
}

/// A single highlighted time region on the timeline linked to an optional track/clip.
#[derive(Debug, Clone, PartialEq)]
pub struct TimelineChangeRegion {
    pub start_sec: f64,
    pub end_sec: f64,
    pub kind: ChangeKind,
    pub track_id: Option<String>,
    pub clip_id: Option<String>,
}

/// Collection of changed timeline regions produced by a single revision/turn.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TimelineChangeHighlight {
    pub revision_id: Option<String>,
    pub regions: Vec<TimelineChangeRegion>,
}

/// Structured counts and regions describing the difference between two timeline documents.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TimelineChangeSummary {
    pub added_clips: usize,
    pub removed_clips: usize,
    pub modified_clips: usize,
    pub effects_added: usize,
    pub effects_removed: usize,
    pub effects_modified: usize,
    pub transitions_changed: usize,
    pub markers_changed: usize,
    pub captions_added: usize,
    pub duration_delta_sec: f64,
    pub regions: Vec<TimelineChangeRegion>,
}

impl TimelineChangeSummary {
    /// Returns `true` when at least one clip, effect, transition, or marker changed.
    pub fn has_changes(&self) -> bool {
        self.added_clips > 0
            || self.removed_clips > 0
            || self.modified_clips > 0
            || self.effects_added > 0
            || self.effects_removed > 0
            || self.effects_modified > 0
            || self.transitions_changed > 0
            || self.markers_changed > 0
    }

    /// Total number of clip-level, transition-level, and marker-level changes.
    pub fn total_changes(&self) -> usize {
        self.added_clips
            + self.removed_clips
            + self.modified_clips
            + self.transitions_changed
            + self.markers_changed
    }

    /// Total net effect changes (added + removed + modified).
    pub fn effects_delta_count(&self) -> usize {
        self.effects_added + self.effects_removed + self.effects_modified
    }

    /// Builds a `TimelineChangeHighlight` suitable for the timeline view.
    pub fn to_highlight(&self, revision_id: Option<String>) -> TimelineChangeHighlight {
        TimelineChangeHighlight {
            revision_id,
            regions: self.regions.clone(),
        }
    }

    /// Returns a creator-friendly localized summary line describing the edits in this turn.
    pub fn format_summary(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if self.captions_added > 0 {
            let key = if self.captions_added == 1 {
                "chat.change.added_captions_one"
            } else {
                "chat.change.added_captions_other"
            };
            parts.push(rust_i18n::t!(key, count = self.captions_added).to_string());
        }
        let non_caption_added = self.added_clips.saturating_sub(self.captions_added);
        if non_caption_added > 0 {
            let key = if non_caption_added == 1 {
                "chat.change.added_clips_one"
            } else {
                "chat.change.added_clips_other"
            };
            parts.push(rust_i18n::t!(key, count = non_caption_added).to_string());
        }
        if self.removed_clips > 0 {
            let key = if self.removed_clips == 1 {
                "chat.change.removed_clips_one"
            } else {
                "chat.change.removed_clips_other"
            };
            parts.push(rust_i18n::t!(key, count = self.removed_clips).to_string());
        }
        if self.modified_clips > 0 {
            let key = if self.modified_clips == 1 {
                "chat.change.modified_clips_one"
            } else {
                "chat.change.modified_clips_other"
            };
            parts.push(rust_i18n::t!(key, count = self.modified_clips).to_string());
        }
        if self.effects_added > 0 {
            let key = if self.effects_added == 1 {
                "chat.change.effects_added_one"
            } else {
                "chat.change.effects_added_other"
            };
            parts.push(rust_i18n::t!(key, count = self.effects_added).to_string());
        }
        if self.effects_removed > 0 {
            let key = if self.effects_removed == 1 {
                "chat.change.effects_removed_one"
            } else {
                "chat.change.effects_removed_other"
            };
            parts.push(rust_i18n::t!(key, count = self.effects_removed).to_string());
        }
        if self.transitions_changed > 0 {
            let key = if self.transitions_changed == 1 {
                "chat.change.transitions_changed_one"
            } else {
                "chat.change.transitions_changed_other"
            };
            parts.push(rust_i18n::t!(key, count = self.transitions_changed).to_string());
        }
        if self.markers_changed > 0 {
            let key = if self.markers_changed == 1 {
                "chat.change.markers_changed_one"
            } else {
                "chat.change.markers_changed_other"
            };
            parts.push(rust_i18n::t!(key, count = self.markers_changed).to_string());
        }
        if parts.is_empty() {
            rust_i18n::t!("chat.change.updated_timeline").to_string()
        } else {
            parts.join(" · ")
        }
    }
}

/// Persisted metadata for an inline ChangeCard attached to an assistant turn in the thread.
#[derive(Debug, Clone, PartialEq)]
pub struct ChangeCardEntry {
    pub id: usize,
    /// Assistant message ID this card appears directly beneath.
    pub anchor_msg_id: usize,
    /// Revision ID captured immediately before the agent turn ran.
    pub pre_revision_id: Option<String>,
    /// Revision ID captured immediately after the agent turn completed.
    pub post_revision_id: Option<String>,
    /// Optional human-authored label from the turn.
    pub title: String,
    pub summary: TimelineChangeSummary,
    pub highlight: TimelineChangeHighlight,
    /// Set to `true` once the user clicks "Restore to before".
    pub restored: bool,
}

fn is_caption_like_clip(track_id: &str, clip: &Clip) -> bool {
    let tid = track_id.to_ascii_lowercase();
    let cid = clip.id.to_ascii_lowercase();
    if tid.contains("caption") || tid.contains("sub") || tid.contains("text") {
        return true;
    }
    if cid.contains("caption") || cid.contains("sub") {
        return true;
    }
    matches!(
        &clip.kind,
        ClipKind::Component { composition_src, .. }
            if composition_src.to_ascii_lowercase().contains("caption")
                || composition_src.to_ascii_lowercase().contains("subtitle")
                || composition_src.to_ascii_lowercase().contains("title")
    )
}

fn approx_eq(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-4
}

fn opt_approx_eq(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => approx_eq(x, y),
        (None, None) => true,
        _ => false,
    }
}

fn diff_clip_effects(before: &Clip, after: &Clip) -> (usize, usize, usize) {
    let mut b_map = BTreeMap::new();
    for fx in &before.effects {
        b_map.insert(fx.id.as_str(), fx);
    }
    let mut a_map = BTreeMap::new();
    for fx in &after.effects {
        a_map.insert(fx.id.as_str(), fx);
    }

    let mut added = 0_usize;
    let mut removed = 0_usize;
    let mut modified = 0_usize;

    for (id, afx) in &a_map {
        match b_map.get(id) {
            None => added += 1,
            Some(bfx) if *bfx != *afx => modified += 1,
            Some(_) => {}
        }
    }
    for id in b_map.keys() {
        if !a_map.contains_key(id) {
            removed += 1;
        }
    }
    (added, removed, modified)
}

fn clip_changed_excluding_effects(before: &Clip, after: &Clip) -> bool {
    before.label != after.label
        || !approx_eq(before.start, after.start)
        || !approx_eq(before.duration, after.duration)
        || !opt_approx_eq(before.playback_rate, after.playback_rate)
        || !opt_approx_eq(before.volume, after.volume)
        || !opt_approx_eq(before.fade_in, after.fade_in)
        || !opt_approx_eq(before.fade_out, after.fade_out)
        || before.disabled != after.disabled
        || before.link_group != after.link_group
        || before.anchor_start != after.anchor_start
        || before.anchor_end != after.anchor_end
        || before.speed_curve != after.speed_curve
        || before.volume_envelope != after.volume_envelope
        || before.style != after.style
        || before.kind != after.kind
}

/// Computes a structured diff summary and timeline highlight regions between `before` and `after`.
pub fn diff_timelines(
    before: &TimelineDocument,
    after: &TimelineDocument,
) -> TimelineChangeSummary {
    let mut before_clips: BTreeMap<String, (&str, &Clip)> = BTreeMap::new();
    for tr in &before.tracks {
        for clip in &tr.clips {
            before_clips.insert(clip.id.clone(), (tr.id.as_str(), clip));
        }
    }

    let mut after_clips: BTreeMap<String, (&str, &Clip)> = BTreeMap::new();
    for tr in &after.tracks {
        for clip in &tr.clips {
            after_clips.insert(clip.id.clone(), (tr.id.as_str(), clip));
        }
    }

    let all_ids: BTreeSet<&String> = before_clips.keys().chain(after_clips.keys()).collect();
    let mut summary = TimelineChangeSummary {
        duration_delta_sec: after.duration - before.duration,
        ..Default::default()
    };

    for clip_id in all_ids {
        match (before_clips.get(clip_id), after_clips.get(clip_id)) {
            (None, Some((track_id, clip))) => {
                summary.added_clips += 1;
                if is_caption_like_clip(track_id, clip) {
                    summary.captions_added += 1;
                }
                summary.regions.push(TimelineChangeRegion {
                    start_sec: clip.start.max(0.0),
                    end_sec: clip.end().max(clip.start),
                    kind: ChangeKind::Added,
                    track_id: Some((*track_id).to_string()),
                    clip_id: Some(clip.id.clone()),
                });
            }
            (Some((track_id, clip)), None) => {
                summary.removed_clips += 1;
                summary.regions.push(TimelineChangeRegion {
                    start_sec: clip.start.max(0.0),
                    end_sec: clip.end().max(clip.start),
                    kind: ChangeKind::Removed,
                    track_id: Some((*track_id).to_string()),
                    clip_id: Some(clip.id.clone()),
                });
            }
            (Some((b_track_id, b_clip)), Some((a_track_id, a_clip))) => {
                let (fx_add, fx_rem, fx_mod) = diff_clip_effects(b_clip, a_clip);
                let track_moved = b_track_id != a_track_id;
                let props_changed = track_moved || clip_changed_excluding_effects(b_clip, a_clip);
                if fx_add > 0 || fx_rem > 0 || fx_mod > 0 || props_changed {
                    summary.modified_clips += 1;
                    summary.effects_added += fx_add;
                    summary.effects_removed += fx_rem;
                    summary.effects_modified += fx_mod;
                    let start_sec = b_clip.start.min(a_clip.start).max(0.0);
                    let end_sec = b_clip.end().max(a_clip.end()).max(start_sec);
                    summary.regions.push(TimelineChangeRegion {
                        start_sec,
                        end_sec,
                        kind: ChangeKind::Changed,
                        track_id: Some((*a_track_id).to_string()),
                        clip_id: Some(a_clip.id.clone()),
                    });
                }
            }
            (None, None) => {}
        }
    }

    // Transitions diff
    let b_tr: BTreeMap<&str, _> = before
        .transitions
        .iter()
        .map(|t| (t.id.as_str(), t))
        .collect();
    let a_tr: BTreeMap<&str, _> = after
        .transitions
        .iter()
        .map(|t| (t.id.as_str(), t))
        .collect();
    for (id, t) in &a_tr {
        match b_tr.get(id) {
            None => {
                summary.transitions_changed += 1;
                summary.regions.push(TimelineChangeRegion {
                    start_sec: t.start.max(0.0),
                    end_sec: (t.start + t.duration).max(t.start),
                    kind: ChangeKind::Added,
                    track_id: None,
                    clip_id: None,
                });
            }
            Some(bt) if *bt != *t => {
                summary.transitions_changed += 1;
                summary.regions.push(TimelineChangeRegion {
                    start_sec: bt.start.min(t.start).max(0.0),
                    end_sec: (bt.start + bt.duration).max(t.start + t.duration).max(0.0),
                    kind: ChangeKind::Changed,
                    track_id: None,
                    clip_id: None,
                });
            }
            Some(_) => {}
        }
    }
    for (id, t) in &b_tr {
        if !a_tr.contains_key(id) {
            summary.transitions_changed += 1;
            summary.regions.push(TimelineChangeRegion {
                start_sec: t.start.max(0.0),
                end_sec: (t.start + t.duration).max(t.start),
                kind: ChangeKind::Removed,
                track_id: None,
                clip_id: None,
            });
        }
    }

    // Markers diff
    let b_mk: BTreeMap<&str, _> = before.markers.iter().map(|m| (m.id.as_str(), m)).collect();
    let a_mk: BTreeMap<&str, _> = after.markers.iter().map(|m| (m.id.as_str(), m)).collect();
    for (id, m) in &a_mk {
        match b_mk.get(id) {
            None => {
                summary.markers_changed += 1;
                summary.regions.push(TimelineChangeRegion {
                    start_sec: m.t.max(0.0),
                    end_sec: m.t.max(0.0) + 0.1,
                    kind: ChangeKind::Added,
                    track_id: None,
                    clip_id: None,
                });
            }
            Some(bm) if *bm != *m => {
                summary.markers_changed += 1;
                summary.regions.push(TimelineChangeRegion {
                    start_sec: m.t.max(0.0),
                    end_sec: m.t.max(0.0) + 0.1,
                    kind: ChangeKind::Changed,
                    track_id: None,
                    clip_id: None,
                });
            }
            Some(_) => {}
        }
    }
    for id in b_mk.keys() {
        if !a_mk.contains_key(id) {
            summary.markers_changed += 1;
        }
    }

    summary.regions.sort_by(|a, b| {
        a.start_sec
            .partial_cmp(&b.start_sec)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    summary
}

#[cfg(test)]
mod tests {
    use super::*;
    use viva_timeline::{ComponentBackend, EffectInstance};

    #[test]
    fn diff_identical_timelines_reports_no_changes() {
        let doc = TimelineDocument::default_demo("Test");
        let summary = diff_timelines(&doc, &doc);
        assert!(!summary.has_changes());
        assert_eq!(summary.total_changes(), 0);
        assert!(summary.regions.is_empty());
    }

    #[test]
    fn diff_detects_added_removed_and_effect_changes() {
        let before = TimelineDocument::default_demo("Test");
        let mut after = before.clone();

        // Add an effect to shot-a
        let v1 = after.tracks.iter_mut().find(|t| t.id == "video-1").unwrap();
        let shot_a = v1.clips.iter_mut().find(|c| c.id == "shot-a").unwrap();
        shot_a.effects.push(EffectInstance {
            id: "fx-grain-test".into(),
            effect_type: "builtin.add-grain@1".into(),
            enabled: true,
            params: BTreeMap::new(),
        });

        // Remove shot-c
        v1.clips.retain(|c| c.id != "shot-c");

        // Add a caption-like component clip
        v1.clips.push(Clip {
            id: "caption-1".into(),
            label: Some("Caption 1".into()),
            start: 1.0,
            duration: 2.5,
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
            effects: vec![],
            style: None,
            kind: ClipKind::Component {
                composition_src: "components/caption-lower.html".into(),
                backend: ComponentBackend::Web,
                playback_start: 0.0,
                variables: BTreeMap::new(),
            },
        });

        let summary = diff_timelines(&before, &after);
        assert!(summary.has_changes());
        assert_eq!(summary.added_clips, 1);
        assert_eq!(summary.captions_added, 1);
        assert_eq!(summary.removed_clips, 1);
        assert_eq!(summary.modified_clips, 1);
        assert_eq!(summary.effects_added, 1);
        assert_eq!(summary.effects_removed, 0);
        assert_eq!(summary.regions.len(), 3);
        assert!(
            summary
                .regions
                .iter()
                .any(|r| r.kind == ChangeKind::Added && r.clip_id.as_deref() == Some("caption-1"))
        );
        assert!(
            summary
                .regions
                .iter()
                .any(|r| r.kind == ChangeKind::Removed && r.clip_id.as_deref() == Some("shot-c"))
        );
        assert!(
            summary
                .regions
                .iter()
                .any(|r| r.kind == ChangeKind::Changed && r.clip_id.as_deref() == Some("shot-a"))
        );
    }

    #[test]
    fn to_highlight_carries_revision_and_regions() {
        let before = TimelineDocument::default_demo("Test");
        let mut after = before.clone();
        after.tracks[0].clips[0].duration += 0.5;
        let summary = diff_timelines(&before, &after);
        let hl = summary.to_highlight(Some("rev_abc123".into()));
        assert_eq!(hl.revision_id.as_deref(), Some("rev_abc123"));
        assert_eq!(hl.regions.len(), summary.regions.len());
    }
}
