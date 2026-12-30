//! Text-Based Speech Editing Engine (parity with `@flova/speech-editing`).
//!
//! Provides:
//! - Word-level speech deletion (`apply_speech_word_deletions`): computes surviving media spans
//!   around excised words and silences (preserving configurable breath padding), splits `<video>`
//!   and paired `<audio>` clips in lockstep with deterministic fresh `pair-<hex>` link IDs,
//!   compacts cuts via Main-Track Magnet, and reconciles `data-fc-anchor` / `data-fc-anchor-end`
//!   captions and B-roll overlays to their updated timeline coordinates.
//! - Multi-take retake grouping (`detect_retake_groups`): combines normalized token Jaccard,
//!   bigram Jaccard, and LCS similarity across single-asset and multi-asset transcripts to cluster
//!   repeated takes and mark the latest clean complete take as `suggested` (`best-take`).
//! - Automatic voice ducking (`compute_voice_ducking_spans`, `apply_voice_ducking_to_track`):
//!   extracts active speech intervals, merges gaps shorter than `hold_gap_sec`, and writes
//!   `data-fc-duck` spans onto music `<section>` tracks.

use crate::{
    Clip, ClipKind, SpeedCurve, SpeedKey, TimelineDocument, VoiceDuckSpan, VolumeEnvelope,
    VolumePoint, WordAnchor,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::Path;

const EPS: f64 = 1e-6;
const MIN_SURVIVING_CLIP_SEC: f64 = 1e-3;
const RETAKE_SIMILARITY_THRESHOLD: f64 = 0.50;

/// Single transcript word aligned to source media coordinates of `asset_id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptWord {
    pub word_id: String,
    pub asset_id: String,
    pub text: String,
    pub start_sec: f64,
    pub end_sec: f64,
    #[serde(default)]
    pub is_filler: bool,
}

/// Source-media span excised during text-based speech editing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechCutSpan {
    pub media_start: f64,
    pub media_end: f64,
    pub word_ids: Vec<String>,
}

/// Structured summary returned by [`apply_speech_word_deletions`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechEditReport {
    pub asset_id: String,
    pub deleted_word_count: usize,
    pub excised_spans: Vec<SpeechCutSpan>,
    pub affected_clip_ids: Vec<String>,
    pub generated_clip_ids: Vec<String>,
    pub removed_clip_ids: Vec<String>,
    pub new_link_groups: Vec<String>,
    pub updated_anchors_count: usize,
    pub removed_duration_sec: f64,
}

/// One spoken take / sentence segment candidate for retake detection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TakeTranscript {
    pub take_id: String,
    pub asset_id: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    #[serde(default)]
    pub words: Vec<TranscriptWord>,
}

/// Evaluated take member inside a [`RetakeGroup`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetakeCandidate {
    pub take_id: String,
    pub asset_id: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    pub similarity: f64,
    pub filler_count: usize,
    pub token_count: usize,
    pub is_complete: bool,
    pub suggested: bool,
    /// `"best-take"` for the suggested clean complete take, `"retake"` otherwise.
    pub role: String,
}

/// Cluster of repeated takes for the same line / sentence across one or multiple assets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetakeGroup {
    pub group_id: String,
    pub canonical_text: String,
    pub suggested_take_id: String,
    pub takes: Vec<RetakeCandidate>,
}

/// Slices `orig`'s `speed_curve` and `volume_envelope` for the clip-local sub-span
/// `[local_offset_sec, local_offset_sec + piece_dur_sec]`, interpolating boundary endpoints at
/// `0.0` and `piece_dur_sec`, shifting interior keyframe `.t` values by `-local_offset_sec`, and
/// advancing `piece`'s `media_start` / `playback_start` using the exact speed-curve integral over
/// `[0, local_offset_sec]` (or linear `offset * rate` when no `speed_curve` is present).
pub fn slice_clip_curves_for_subspan(
    orig: &Clip,
    piece: &mut Clip,
    local_offset_sec: f64,
    piece_dur_sec: f64,
) {
    let offset = if local_offset_sec.is_finite() {
        local_offset_sec.max(0.0)
    } else {
        0.0
    };
    let dur = if piece_dur_sec.is_finite() {
        piece_dur_sec.max(0.0)
    } else {
        0.0
    };

    let media_advance = if let Some(ref curve) = orig.speed_curve {
        if curve.reverse {
            let total_span = curve.consumed_source_duration(orig.duration.max(offset + dur));
            let end_consumed = curve.consumed_source_duration(offset + dur);
            (total_span - end_consumed).max(0.0)
        } else {
            curve.consumed_source_duration(offset)
        }
    } else {
        offset * linear_rate(orig)
    };

    match (&orig.kind, &mut piece.kind) {
        (
            ClipKind::Video {
                media_start: orig_ms,
                ..
            },
            ClipKind::Video { media_start, .. },
        )
        | (
            ClipKind::Audio {
                media_start: orig_ms,
                ..
            },
            ClipKind::Audio { media_start, .. },
        ) => {
            *media_start = (*orig_ms + media_advance).max(0.0);
        }
        (
            ClipKind::Component {
                playback_start: orig_ps,
                ..
            },
            ClipKind::Component { playback_start, .. },
        ) => {
            *playback_start = (*orig_ps + media_advance).max(0.0);
        }
        _ => {}
    }

    if let Some(ref curve) = orig.speed_curve {
        piece.speed_curve = Some(slice_speed_curve(curve, offset, dur));
    }
    if let Some(ref env) = orig.volume_envelope {
        piece.volume_envelope = Some(slice_volume_envelope(env, offset, dur));
    }
}

/// Deletes the specified `deleted_word_ids` from clips referencing `asset_id` (plus paired linked
/// `<audio>`/`<video>` clips), assigns fresh `pair-<hex>` link IDs to split pairs, compacts cuts
/// with Main-Track Magnet when configured, and updates `data-fc-anchor` / `data-fc-anchor-end`
/// word-anchored clips to their new timeline positions.
pub fn apply_speech_word_deletions(
    doc: &mut TimelineDocument,
    asset_id: &str,
    deleted_word_ids: &[String],
    words: &[TranscriptWord],
    breath_pad_sec: f64,
) -> SpeechEditReport {
    let mut report = SpeechEditReport {
        asset_id: asset_id.to_string(),
        deleted_word_count: 0,
        excised_spans: Vec::new(),
        affected_clip_ids: Vec::new(),
        generated_clip_ids: Vec::new(),
        removed_clip_ids: Vec::new(),
        new_link_groups: Vec::new(),
        updated_anchors_count: 0,
        removed_duration_sec: 0.0,
    };

    if deleted_word_ids.is_empty() || words.is_empty() {
        return report;
    }

    let deleted_set: HashSet<&str> = deleted_word_ids.iter().map(String::as_str).collect();
    let mut asset_words: Vec<&TranscriptWord> = words
        .iter()
        .filter(|w| w.asset_id == asset_id && w.end_sec > w.start_sec)
        .collect();
    asset_words.sort_by(|a, b| {
        a.start_sec
            .partial_cmp(&b.start_sec)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.end_sec
                    .partial_cmp(&b.end_sec)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    if asset_words.is_empty() {
        return report;
    }

    let excised_spans = compute_excised_media_spans(&asset_words, &deleted_set, breath_pad_sec);
    if excised_spans.is_empty() {
        return report;
    }
    report.deleted_word_count = excised_spans.iter().map(|s| s.word_ids.len()).sum();
    report.excised_spans = excised_spans.clone();

    // Pre-collect existing clip IDs so generated segment IDs never collide.
    let mut used_ids: HashSet<String> = doc
        .tracks
        .iter()
        .flat_map(|t| t.clips.iter().map(|c| c.id.clone()))
        .collect();

    // Discover timeline cut intervals for every link_group owned by a clip directly matching
    // `asset_id`. This ensures paired detached audio clips (even if their filename differs from
    // `asset_id`, e.g. `aroll-01-mic.wav`) split at the exact same timeline positions and receive
    // matching fresh `pair-<hex>` link IDs.
    let mut linked_timeline_cuts: HashMap<String, Vec<(f64, f64)>> = HashMap::new();
    for track in &doc.tracks {
        if track.locked {
            continue;
        }
        for clip in &track.clips {
            if let Some((src, media_start)) = clip_media_source(clip)
                && clip_matches_asset(src, asset_id)
                && let Some(ref lg) = clip.link_group
            {
                let clip_m0 = media_start;
                let clip_m1 = media_start + clip_consumed_source_span(clip);
                let mut tl_cuts = Vec::new();
                for span in &excised_spans {
                    let c0 = span.media_start.max(clip_m0);
                    let c1 = span.media_end.min(clip_m1);
                    if c1 > c0 + EPS {
                        let (l0, l1) = clip_media_range_to_local(clip, clip_m0, c0, c1);
                        let t0 = clip.start + l0;
                        let t1 = clip.start + l1;
                        if t1 > t0 + EPS {
                            tl_cuts.push((t0, t1));
                        }
                    }
                }
                if !tl_cuts.is_empty() {
                    linked_timeline_cuts.entry(lg.clone()).or_insert(tl_cuts);
                }
            }
        }
    }

    // Track deterministic fresh `pair-<hex>` IDs keyed by `(old_link_group, segment_index)`.
    let mut pair_id_map: HashMap<(String, usize), String> = HashMap::new();
    let mut seen_new_pairs: HashSet<String> = HashSet::new();

    // Track how split clips map from old clip ID -> (first_new_id, last_new_id) for transitions.
    let mut split_remap: HashMap<String, (String, String)> = HashMap::new();
    let mut removed_set: HashSet<String> = HashSet::new();

    let duration_before = doc.duration;

    for track in &mut doc.tracks {
        if track.locked {
            continue;
        }
        let old_clips = std::mem::take(&mut track.clips);
        let mut new_clips = Vec::with_capacity(old_clips.len());

        for clip in old_clips {
            let direct_match =
                clip_media_source(&clip).is_some_and(|(src, _)| clip_matches_asset(src, asset_id));
            let linked_cuts = clip
                .link_group
                .as_ref()
                .and_then(|lg| linked_timeline_cuts.get(lg));

            if !direct_match && linked_cuts.is_none() {
                new_clips.push(clip);
                continue;
            }

            let Some((_, orig_media_start)) = clip_media_source(&clip) else {
                new_clips.push(clip);
                continue;
            };
            let orig_m0 = orig_media_start;
            let orig_m1 = orig_media_start + clip_consumed_source_span(&clip);

            // Compute surviving segments in `(media_start, media_end)` coordinates.
            let surviving_media = if direct_match {
                let raw_cuts: Vec<(f64, f64)> = excised_spans
                    .iter()
                    .map(|s| (s.media_start, s.media_end))
                    .collect();
                subtract_intervals(orig_m0, orig_m1, &raw_cuts)
            } else if let Some(tl_cuts) = linked_cuts {
                let mapped_cuts: Vec<(f64, f64)> = tl_cuts
                    .iter()
                    .map(|&(t0, t1)| {
                        clip_local_range_to_media(&clip, orig_m0, t0 - clip.start, t1 - clip.start)
                    })
                    .collect();
                subtract_intervals(orig_m0, orig_m1, &mapped_cuts)
            } else {
                vec![(orig_m0, orig_m1)]
            };

            // Check whether any cut actually modified this clip.
            let unchanged = surviving_media.len() == 1
                && (surviving_media[0].0 - orig_m0).abs() < EPS
                && (surviving_media[0].1 - orig_m1).abs() < EPS;
            if unchanged {
                new_clips.push(clip);
                continue;
            }

            report.affected_clip_ids.push(clip.id.clone());

            if surviving_media.is_empty() {
                report.removed_clip_ids.push(clip.id.clone());
                removed_set.insert(clip.id.clone());
                continue;
            }

            // Convert surviving media spans to chronological clip-local spans `(local_offset, local_dur)`.
            let mut local_segments: Vec<(f64, f64)> = surviving_media
                .iter()
                .filter_map(|&(seg_m0, seg_m1)| {
                    let (local_offset, local_end) =
                        clip_media_range_to_local(&clip, orig_m0, seg_m0, seg_m1);
                    let seg_tl_dur = local_end - local_offset;
                    (seg_tl_dur >= MIN_SURVIVING_CLIP_SEC).then_some((local_offset, seg_tl_dur))
                })
                .collect();
            local_segments
                .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            let is_split = local_segments.len() > 1;
            let mut seg_ids_for_clip = Vec::with_capacity(local_segments.len());

            for (seg_idx, &(local_offset, seg_tl_dur)) in local_segments.iter().enumerate() {
                let seg_tl_start = clip.start + local_offset;

                let mut seg = clip.clone();
                seg.start = seg_tl_start.max(0.0);
                seg.duration = seg_tl_dur;
                slice_clip_curves_for_subspan(&clip, &mut seg, local_offset, seg_tl_dur);

                // Preserve fades only on intact clip boundaries.
                if local_offset > EPS {
                    seg.fade_in = None;
                }
                if (clip.duration - (local_offset + seg_tl_dur)).abs() > EPS {
                    seg.fade_out = None;
                }

                if is_split {
                    let seg_id = allocate_segment_id(&clip.id, seg_idx + 1, &mut used_ids);
                    seg.id = seg_id.clone();
                    report.generated_clip_ids.push(seg_id.clone());

                    if let Some(ref old_lg) = clip.link_group {
                        let fresh_pair = pair_id_map
                            .entry((old_lg.clone(), seg_idx))
                            .or_insert_with(|| {
                                generate_fresh_pair_id(old_lg, seg_idx, seg_tl_start, seg_tl_dur)
                            })
                            .clone();
                        if seen_new_pairs.insert(fresh_pair.clone()) {
                            report.new_link_groups.push(fresh_pair.clone());
                        }
                        seg.link_group = Some(fresh_pair);
                    }
                }

                seg_ids_for_clip.push(seg.id.clone());
                new_clips.push(seg);
            }

            if seg_ids_for_clip.is_empty() {
                report.removed_clip_ids.push(clip.id.clone());
                removed_set.insert(clip.id.clone());
            } else if is_split {
                let first_id = seg_ids_for_clip[0].clone();
                let last_id = seg_ids_for_clip[seg_ids_for_clip.len() - 1].clone();
                split_remap.insert(clip.id.clone(), (first_id, last_id));
            }
        }

        track.clips = new_clips;
    }

    // Reconcile transitions referencing split or removed clips.
    doc.transitions.retain_mut(|tr| {
        if removed_set.contains(&tr.from) || removed_set.contains(&tr.to) {
            return false;
        }
        if let Some((_, last_id)) = split_remap.get(&tr.from) {
            tr.from = last_id.clone();
        }
        if let Some((first_id, _)) = split_remap.get(&tr.to) {
            tr.to = first_id.clone();
        }
        true
    });

    // Run Main-Track Magnet ripple compaction to seamlessly close cuts and shift paired clips.
    doc.apply_main_track_magnet();
    doc.recompute_duration();

    // Recompute timeline coordinates for every surviving word in `asset_id`.
    let (word_start_map, word_end_map) =
        build_word_timeline_maps(doc, asset_id, &asset_words, &deleted_set);

    // Update all `data-fc-anchor` and `data-fc-anchor-end` clips across unlocked tracks.
    report.updated_anchors_count = reconcile_all_word_anchors(
        doc,
        asset_id,
        &asset_words,
        &deleted_set,
        &word_start_map,
        &word_end_map,
    );

    // Re-sync transition start times against updated clip positions.
    let clip_bounds: HashMap<String, (f64, f64)> = doc
        .tracks
        .iter()
        .flat_map(|t| t.clips.iter().map(|c| (c.id.clone(), (c.start, c.end()))))
        .collect();
    for tr in &mut doc.transitions {
        if let Some(&(_, from_end)) = clip_bounds.get(&tr.from) {
            tr.start = (from_end - tr.duration * 0.5).max(0.0);
        }
    }

    doc.recompute_duration();
    report.removed_duration_sec = (duration_before - doc.duration).max(0.0);
    report
}

/// Detects groups of repeated takes across one or multiple assets using normalized token Jaccard,
/// bigram Jaccard, and LCS similarity, marking the latest clean complete take as `suggested`
/// (`role = "best-take"`).
pub fn detect_retake_groups(takes: &[TakeTranscript]) -> Vec<RetakeGroup> {
    if takes.len() < 2 {
        return Vec::new();
    }

    // Preserve asset appearance order while sorting takes chronologically within each asset.
    let mut asset_order: HashMap<&str, usize> = HashMap::new();
    for t in takes {
        let next = asset_order.len();
        asset_order.entry(t.asset_id.as_str()).or_insert(next);
    }

    let mut ordered: Vec<(usize, &TakeTranscript)> = takes.iter().enumerate().collect();
    ordered.sort_by(|(idx_a, a), (idx_b, b)| {
        let ord_a = asset_order[a.asset_id.as_str()];
        let ord_b = asset_order[b.asset_id.as_str()];
        ord_a
            .cmp(&ord_b)
            .then_with(|| {
                a.start_sec
                    .partial_cmp(&b.start_sec)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| idx_a.cmp(idx_b))
    });

    let analyzed: Vec<AnalyzedTake<'_>> = ordered
        .into_iter()
        .map(|(_, take)| analyze_take(take))
        .collect();

    // Cluster takes via union-find over pairwise similarity >= threshold.
    let n = analyzed.len();
    let mut parent: Vec<usize> = (0..n).collect();
    for i in 0..n {
        if analyzed[i].clean_tokens.is_empty() {
            continue;
        }
        for j in (i + 1)..n {
            if analyzed[j].clean_tokens.is_empty() {
                continue;
            }
            let sim = compute_take_similarity(&analyzed[i].clean_tokens, &analyzed[j].clean_tokens);
            if sim >= RETAKE_SIMILARITY_THRESHOLD {
                uf_union(&mut parent, i, j);
            }
        }
    }

    let mut clusters: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let root = uf_find(&mut parent, i);
        clusters.entry(root).or_default().push(i);
    }

    // Sort groups deterministically by earliest member index.
    let mut cluster_list: Vec<Vec<usize>> = clusters
        .into_values()
        .filter(|members| members.len() >= 2)
        .collect();
    for members in &mut cluster_list {
        members.sort_unstable();
    }
    cluster_list.sort_by_key(|m| m[0]);

    let mut groups = Vec::with_capacity(cluster_list.len());
    for (group_idx, members) in cluster_list.into_iter().enumerate() {
        let max_tokens = members
            .iter()
            .map(|&i| analyzed[i].clean_tokens.len())
            .max()
            .unwrap_or(0);
        let completeness_floor = ((max_tokens as f64) * 0.80).ceil() as usize;

        let any_non_abrupt = members.iter().any(|&i| !analyzed[i].is_abrupt_ending);
        let completeness: Vec<bool> = members
            .iter()
            .map(|&i| {
                let len_ok = analyzed[i].clean_tokens.len() >= completeness_floor.max(1);
                let ending_ok = !analyzed[i].is_abrupt_ending || !any_non_abrupt;
                len_ok && ending_ok
            })
            .collect();

        // Pick the latest clean complete take; fallback to latest complete with fewest fillers,
        // then longest take with fewest fillers (latest wins ties).
        let best_pos = select_best_take(&members, &analyzed, &completeness);
        let best_idx = members[best_pos];
        let best_tokens = &analyzed[best_idx].clean_tokens;
        let canonical_text = analyzed[best_idx].take.text.clone();
        let suggested_take_id = analyzed[best_idx].take.take_id.clone();

        let candidates: Vec<RetakeCandidate> = members
            .iter()
            .enumerate()
            .map(|(pos, &idx)| {
                let item = &analyzed[idx];
                let is_best = pos == best_pos;
                let sim = if is_best {
                    1.0
                } else {
                    compute_take_similarity(&item.clean_tokens, best_tokens)
                };
                RetakeCandidate {
                    take_id: item.take.take_id.clone(),
                    asset_id: item.take.asset_id.clone(),
                    start_sec: item.take.start_sec,
                    end_sec: item.take.end_sec,
                    text: item.take.text.clone(),
                    similarity: sim,
                    filler_count: item.filler_count,
                    token_count: item.clean_tokens.len(),
                    is_complete: completeness[pos],
                    suggested: is_best,
                    role: if is_best {
                        "best-take".to_string()
                    } else {
                        "retake".to_string()
                    },
                }
            })
            .collect();

        groups.push(RetakeGroup {
            group_id: format!("retake-{:02}", group_idx + 1),
            canonical_text,
            suggested_take_id,
            takes: candidates,
        });
    }

    groups
}

/// Computes merged voice-ducking spans from active audible clips on `speech_track_ids`.
///
/// Adjacent speech intervals separated by `<= hold_gap_sec` are merged into one continuous span so
/// music beds do not pump unnaturally between short breaths or pauses.
pub fn compute_voice_ducking_spans(
    doc: &TimelineDocument,
    speech_track_ids: &[String],
    duck_gain: f64,
    hold_gap_sec: f64,
) -> Vec<VoiceDuckSpan> {
    if speech_track_ids.is_empty() {
        return Vec::new();
    }
    let track_set: HashSet<&str> = speech_track_ids.iter().map(String::as_str).collect();
    let clamped_gain = if duck_gain.is_finite() {
        duck_gain.clamp(0.0, 1.0)
    } else {
        0.25
    };
    let hold_gap = if hold_gap_sec.is_finite() {
        hold_gap_sec.max(0.0)
    } else {
        0.0
    };

    let mut intervals: Vec<(f64, f64)> = Vec::new();
    for track in &doc.tracks {
        if !track_set.contains(track.id.as_str()) || track.muted {
            continue;
        }
        for clip in &track.clips {
            if clip.disabled || clip.duration <= 0.0 || !clip.duration.is_finite() {
                continue;
            }
            if clip.volume.is_some_and(|v| v <= 0.0) {
                continue;
            }
            let audible = match &clip.kind {
                ClipKind::Audio { .. } => true,
                ClipKind::Video { muted, .. } => !*muted,
                ClipKind::Image { .. } | ClipKind::Component { .. } => false,
            };
            if audible {
                let s = clip.start.max(0.0);
                let e = clip.end();
                if e > s + EPS {
                    intervals.push((s, e));
                }
            }
        }
    }

    if intervals.is_empty() {
        return Vec::new();
    }
    intervals.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    });

    let mut merged: Vec<VoiceDuckSpan> = Vec::with_capacity(intervals.len());
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut()
            && start <= last.end + hold_gap + EPS
        {
            last.end = last.end.max(end);
            continue;
        }
        merged.push(VoiceDuckSpan {
            start,
            end,
            gain: clamped_gain,
        });
    }

    merged
}

/// Writes `spans` as `data-fc-duck` onto the target music `<section>` track (`music_track_id`).
///
/// Returns `true` if the target track was found and unlocked, `false` otherwise.
pub fn apply_voice_ducking_to_track(
    doc: &mut TimelineDocument,
    music_track_id: &str,
    spans: Vec<VoiceDuckSpan>,
) -> bool {
    let Some(track) = doc.tracks.iter_mut().find(|t| t.id == music_track_id) else {
        return false;
    };
    if track.locked {
        return false;
    }

    let mut normalized: Vec<VoiceDuckSpan> = spans
        .into_iter()
        .filter(|s| s.start.is_finite() && s.end.is_finite() && s.end > s.start + EPS)
        .map(|s| VoiceDuckSpan {
            start: s.start.max(0.0),
            end: s.end,
            gain: if s.gain.is_finite() {
                s.gain.clamp(0.0, 1.0)
            } else {
                0.25
            },
        })
        .collect();
    normalized.sort_by(|a, b| {
        a.start
            .partial_cmp(&b.start)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    track.duck_spans = normalized;
    true
}

// ---------------------------------------------------------------------------
// Internal helpers — speech span calculation & word anchor reconciliation
// ---------------------------------------------------------------------------

fn compute_excised_media_spans(
    asset_words: &[&TranscriptWord],
    deleted_set: &HashSet<&str>,
    breath_pad_sec: f64,
) -> Vec<SpeechCutSpan> {
    let pad = if breath_pad_sec.is_finite() {
        breath_pad_sec.max(0.0)
    } else {
        0.0
    };

    let mut raw_spans: Vec<SpeechCutSpan> = Vec::new();
    let mut i = 0;
    while i < asset_words.len() {
        if !deleted_set.contains(asset_words[i].word_id.as_str()) {
            i += 1;
            continue;
        }
        let run_begin = i;
        let mut run_start = asset_words[i].start_sec;
        let mut run_end = asset_words[i].end_sec;
        let mut word_ids = vec![asset_words[i].word_id.clone()];
        i += 1;
        while i < asset_words.len() && deleted_set.contains(asset_words[i].word_id.as_str()) {
            run_start = run_start.min(asset_words[i].start_sec);
            run_end = run_end.max(asset_words[i].end_sec);
            word_ids.push(asset_words[i].word_id.clone());
            i += 1;
        }

        let prev_kept = (0..run_begin)
            .rev()
            .find(|&k| !deleted_set.contains(asset_words[k].word_id.as_str()))
            .map(|k| asset_words[k]);
        let next_kept = (i..asset_words.len())
            .find(|&k| !deleted_set.contains(asset_words[k].word_id.as_str()))
            .map(|k| asset_words[k]);

        // Preserve up to `pad` seconds of natural breath adjacent to surviving words without ever
        // cutting into a surviving word or leaving deleted speech behind.
        let cut_start = match prev_kept {
            Some(prev) => (prev.end_sec + pad).min(run_start).max(prev.end_sec),
            None => run_start,
        };
        let cut_end = match next_kept {
            Some(next) => (next.start_sec - pad).max(run_end).min(next.start_sec),
            None => run_end,
        };

        if cut_end > cut_start + EPS {
            raw_spans.push(SpeechCutSpan {
                media_start: cut_start,
                media_end: cut_end,
                word_ids,
            });
        }
    }

    // Coalesce any overlapping or touching cut spans.
    let mut merged: Vec<SpeechCutSpan> = Vec::with_capacity(raw_spans.len());
    for span in raw_spans {
        if let Some(last) = merged.last_mut()
            && span.media_start <= last.media_end + EPS
        {
            last.media_end = last.media_end.max(span.media_end);
            last.word_ids.extend(span.word_ids);
            continue;
        }
        merged.push(span);
    }
    merged
}

fn subtract_intervals(start: f64, end: f64, cuts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    if end <= start + EPS {
        return Vec::new();
    }
    let mut sorted_cuts: Vec<(f64, f64)> = cuts
        .iter()
        .copied()
        .filter(|&(c0, c1)| c1 > c0 + EPS && c1 > start + EPS && c0 < end - EPS)
        .collect();
    sorted_cuts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut result = Vec::new();
    let mut cursor = start;
    for (c0, c1) in sorted_cuts {
        let clamped_start = c0.max(start);
        let clamped_end = c1.min(end);
        if clamped_start > cursor + MIN_SURVIVING_CLIP_SEC {
            result.push((cursor, clamped_start));
        }
        cursor = cursor.max(clamped_end);
    }
    if end > cursor + MIN_SURVIVING_CLIP_SEC {
        result.push((cursor, end));
    }
    result
}

fn clip_media_source(clip: &Clip) -> Option<(&str, f64)> {
    match &clip.kind {
        ClipKind::Video {
            src, media_start, ..
        }
        | ClipKind::Audio { src, media_start } => Some((src.as_str(), *media_start)),
        ClipKind::Image { .. } | ClipKind::Component { .. } => None,
    }
}

fn linear_rate(clip: &Clip) -> f64 {
    clip.playback_rate
        .filter(|r| r.is_finite() && *r > EPS)
        .unwrap_or(1.0)
}

fn clip_consumed_source_span(clip: &Clip) -> f64 {
    if let Some(ref curve) = clip.speed_curve {
        let consumed = curve.consumed_source_duration(clip.duration);
        if consumed.is_finite() && consumed >= 0.0 {
            return consumed;
        }
    }
    clip.duration * linear_rate(clip)
}

fn clip_media_range_to_local(clip: &Clip, orig_m0: f64, m0: f64, m1: f64) -> (f64, f64) {
    let off0 = (m0 - orig_m0).max(0.0);
    let off1 = (m1 - orig_m0).max(off0);
    if let Some(ref curve) = clip.speed_curve {
        if curve.reverse {
            let total = curve.consumed_source_duration(clip.duration);
            let l0 = curve.local_time_for_source_offset((total - off1).max(0.0), clip.duration);
            let l1 = curve.local_time_for_source_offset((total - off0).max(0.0), clip.duration);
            (l0.min(l1), l0.max(l1))
        } else {
            let l0 = curve.local_time_for_source_offset(off0, clip.duration);
            let l1 = curve.local_time_for_source_offset(off1, clip.duration);
            (l0, l1.max(l0))
        }
    } else {
        let rate = linear_rate(clip);
        let l0 = (off0 / rate).clamp(0.0, clip.duration);
        let l1 = (off1 / rate).clamp(l0, clip.duration);
        (l0, l1)
    }
}

fn clip_local_range_to_media(clip: &Clip, orig_m0: f64, local0: f64, local1: f64) -> (f64, f64) {
    let l0 = local0.clamp(0.0, clip.duration);
    let l1 = local1.clamp(l0, clip.duration);
    if let Some(ref curve) = clip.speed_curve {
        if curve.reverse {
            let total = curve.consumed_source_duration(clip.duration);
            let m0 = orig_m0 + (total - curve.consumed_source_duration(l1)).max(0.0);
            let m1 = orig_m0 + (total - curve.consumed_source_duration(l0)).max(0.0);
            (m0.min(m1), m0.max(m1))
        } else {
            let m0 = orig_m0 + curve.consumed_source_duration(l0);
            let m1 = orig_m0 + curve.consumed_source_duration(l1);
            (m0, m1.max(m0))
        }
    } else {
        let rate = linear_rate(clip);
        (orig_m0 + l0 * rate, orig_m0 + l1 * rate)
    }
}

fn is_nonlinear_speed_ease(ease: &str) -> bool {
    matches!(ease, "ease-in" | "ease-out" | "ease-in-out" | "smooth")
}

/// Subdivides a partial non-linear speed segment `[seg_start, seg_end] ⊆ [a.t, b.t]` into 16
/// piecewise-linear trapezoid steps sampled from the exact instantaneous rate derivative, then
/// applies an exact analytic interior scale correction so the trapezoid integral matches
/// `SpeedCurve::segment_integral(a, b, seg_start, seg_end)` to `< 1e-12 s` while keeping the
/// endpoint rates exact for seamless joins with neighboring segments.
fn subdivide_partial_nonlinear_segment(
    a: &SpeedKey,
    b: &SpeedKey,
    seg_start: f64,
    seg_end: f64,
    offset: f64,
    dur: f64,
    spans_out: &mut Vec<(f64, f64, String, f64, f64)>,
) {
    const SUB_STEPS: usize = 16;
    let sub_dur = seg_end - seg_start;
    if sub_dur <= 1e-12 {
        return;
    }
    let h = sub_dur / (SUB_STEPS as f64);

    let mut ts = [0.0_f64; SUB_STEPS + 1];
    let mut ys = [0.0_f64; SUB_STEPS + 1];
    for i in 0..=SUB_STEPS {
        let t = if i == SUB_STEPS {
            seg_end
        } else {
            seg_start + h * (i as f64)
        };
        ts[i] = t;
        ys[i] = SpeedCurve::eval_segment_rate(a, b, t);
    }

    let exact_integral = SpeedCurve::segment_integral(a, b, seg_start, seg_end);
    let ends_half = 0.5 * (ys[0] + ys[SUB_STEPS]);
    let interior_sum: f64 = ys[1..SUB_STEPS].iter().sum();
    let target_interior_sum = exact_integral / h - ends_half;

    if interior_sum > 1e-12 && target_interior_sum >= 0.0 {
        let scale = target_interior_sum / interior_sum;
        for y in &mut ys[1..SUB_STEPS] {
            *y *= scale;
        }
    } else {
        let raw_trap = h * (ends_half + interior_sum);
        if raw_trap > 1e-12 {
            let scale = exact_integral / raw_trap;
            for y in &mut ys {
                *y *= scale;
            }
        }
    }

    for i in 0..SUB_STEPS {
        let local_t0 = (ts[i] - offset).clamp(0.0, dur);
        let local_t1 = (ts[i + 1] - offset).clamp(0.0, dur);
        if local_t1 > local_t0 + 1e-12 {
            spans_out.push((local_t0, ys[i], "linear".to_string(), local_t1, ys[i + 1]));
        }
    }
}

fn slice_speed_curve(curve: &SpeedCurve, offset: f64, dur: f64) -> SpeedCurve {
    if curve.keys.is_empty() {
        return curve.clone();
    }
    let mut sorted = curve.keys.clone();
    sorted.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));

    if dur <= EPS {
        let (start_rate, start_ease) = eval_speed_boundary(&sorted, offset, true);
        return SpeedCurve {
            version: curve.version,
            reverse: curve.reverse,
            keys: vec![SpeedKey {
                t: 0.0,
                rate: start_rate,
                ease: start_ease,
            }],
        };
    }

    let end = offset + dur;
    // Elementary contiguous sub-spans: `(local_t0, r0, ease, local_t1, r1)`.
    let mut spans: Vec<(f64, f64, String, f64, f64)> = Vec::with_capacity(sorted.len() + 32);

    // 1. Constant region before first keyframe (if any).
    let first = &sorted[0];
    if offset < first.t - EPS {
        let seg_end = end.min(first.t);
        let local_t1 = (seg_end - offset).clamp(0.0, dur);
        if local_t1 > 1e-12 {
            let r = first.rate.max(0.0);
            spans.push((0.0, r, "linear".to_string(), local_t1, r));
        }
    }

    // 2. Original curve segments intersected with `[offset, end]`.
    for pair in sorted.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        if b.t - a.t <= 1e-9 || b.t <= offset + 1e-12 || a.t >= end - 1e-12 {
            continue;
        }
        let seg_start = a.t.max(offset);
        let seg_end = b.t.min(end);
        if seg_end <= seg_start + 1e-12 {
            continue;
        }

        let intact = seg_start <= a.t + EPS && seg_end >= b.t - EPS;
        if intact {
            let local_t0 = (seg_start - offset).clamp(0.0, dur);
            let local_t1 = (seg_end - offset).clamp(0.0, dur);
            spans.push((
                local_t0,
                a.rate.max(0.0),
                a.ease.clone(),
                local_t1,
                b.rate.max(0.0),
            ));
        } else if is_nonlinear_speed_ease(&a.ease) {
            subdivide_partial_nonlinear_segment(a, b, seg_start, seg_end, offset, dur, &mut spans);
        } else {
            // Linear and hold segments are affine/truncation invariant.
            let local_t0 = (seg_start - offset).clamp(0.0, dur);
            let local_t1 = (seg_end - offset).clamp(0.0, dur);
            let r0 = SpeedCurve::eval_segment_rate(a, b, seg_start);
            let r1 = if a.ease == "hold" {
                a.rate.max(0.0)
            } else {
                SpeedCurve::eval_segment_rate(a, b, seg_end)
            };
            spans.push((local_t0, r0, a.ease.clone(), local_t1, r1));
        }
    }

    // 3. Constant region after last keyframe (if any).
    if let Some(last) = sorted.last()
        && end > last.t + EPS
    {
        let seg_start = offset.max(last.t);
        let local_t0 = (seg_start - offset).clamp(0.0, dur);
        if dur > local_t0 + 1e-12 {
            let r = last.rate.max(0.0);
            spans.push((local_t0, r, "linear".to_string(), dur, r));
        }
    }

    if spans.is_empty() {
        let r0 = curve.instantaneous_rate_at(offset);
        let r1 = curve.instantaneous_rate_at(end);
        return SpeedCurve {
            version: curve.version,
            reverse: curve.reverse,
            keys: vec![
                SpeedKey {
                    t: 0.0,
                    rate: r0,
                    ease: "linear".to_string(),
                },
                SpeedKey {
                    t: dur,
                    rate: r1,
                    ease: "linear".to_string(),
                },
            ],
        };
    }

    let mut keys: Vec<SpeedKey> = Vec::with_capacity(spans.len() + 1);
    for (t0, r0, ease, _, _) in &spans {
        if let Some(prev) = keys.last_mut()
            && (prev.t - *t0).abs() <= 1e-9
        {
            prev.rate = *r0;
            prev.ease = ease.clone();
            continue;
        }
        keys.push(SpeedKey {
            t: *t0,
            rate: *r0,
            ease: ease.clone(),
        });
    }

    if let Some((_, _, last_ease, last_t1, last_r1)) = spans.last() {
        let (_, end_ease) = eval_speed_boundary(&sorted, end, false);
        let final_ease = if is_nonlinear_speed_ease(&end_ease) && last_ease == "linear" {
            "linear".to_string()
        } else {
            end_ease
        };
        if let Some(prev) = keys.last_mut()
            && (prev.t - *last_t1).abs() <= 1e-9
        {
            prev.rate = *last_r1;
            prev.ease = final_ease;
        } else {
            keys.push(SpeedKey {
                t: *last_t1,
                rate: *last_r1,
                ease: final_ease,
            });
        }
    }

    SpeedCurve {
        version: curve.version,
        reverse: curve.reverse,
        keys,
    }
}

fn eval_speed_boundary(sorted: &[SpeedKey], t: f64, prefer_right: bool) -> (f64, String) {
    if prefer_right {
        if let Some(exact) = sorted.iter().rev().find(|k| (k.t - t).abs() <= EPS) {
            return (exact.rate.max(0.0), exact.ease.clone());
        }
    } else if let Some(exact) = sorted.iter().find(|k| (k.t - t).abs() <= EPS) {
        return (exact.rate.max(0.0), exact.ease.clone());
    }

    if t <= sorted[0].t {
        return (sorted[0].rate.max(0.0), "linear".to_string());
    }
    if let Some(last) = sorted.last()
        && t >= last.t
    {
        return (last.rate.max(0.0), last.ease.clone());
    }

    for pair in sorted.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        if t >= a.t && t <= b.t && b.t - a.t > 1e-9 {
            let rate = SpeedCurve::eval_segment_rate(a, b, t);
            return (rate, a.ease.clone());
        }
    }

    (1.0, "linear".to_string())
}

fn slice_volume_envelope(env: &VolumeEnvelope, offset: f64, dur: f64) -> VolumeEnvelope {
    if env.points.is_empty() {
        return env.clone();
    }
    let mut sorted = env.points.clone();
    sorted.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));

    let end = offset + dur;
    let mut points = Vec::with_capacity(sorted.len() + 2);
    points.push(VolumePoint {
        t: 0.0,
        gain: eval_volume_boundary(&sorted, offset, true),
    });

    for p in &sorted {
        if p.t > offset + EPS && p.t < end - EPS {
            points.push(VolumePoint {
                t: (p.t - offset).clamp(0.0, dur),
                gain: p.gain,
            });
        }
    }

    if dur > EPS {
        points.push(VolumePoint {
            t: dur,
            gain: eval_volume_boundary(&sorted, end, false),
        });
    }

    VolumeEnvelope {
        version: env.version,
        points,
    }
}

fn eval_volume_boundary(sorted: &[VolumePoint], t: f64, prefer_right: bool) -> f64 {
    if prefer_right {
        if let Some(exact) = sorted.iter().rev().find(|p| (p.t - t).abs() <= EPS) {
            return exact.gain.max(0.0);
        }
    } else if let Some(exact) = sorted.iter().find(|p| (p.t - t).abs() <= EPS) {
        return exact.gain.max(0.0);
    }

    if t <= sorted[0].t {
        return sorted[0].gain.max(0.0);
    }
    if let Some(last) = sorted.last()
        && t >= last.t
    {
        return last.gain.max(0.0);
    }

    for pair in sorted.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        if t >= a.t && t <= b.t {
            let span = b.t - a.t;
            if span <= 1e-9 {
                return b.gain.max(0.0);
            }
            let frac = ((t - a.t) / span).clamp(0.0, 1.0);
            return (a.gain + (b.gain - a.gain) * frac).max(0.0);
        }
    }

    1.0
}

fn clip_matches_asset(src: &str, asset_id: &str) -> bool {
    if src == asset_id {
        return true;
    }
    if src.strip_prefix("asset:") == Some(asset_id) {
        return true;
    }
    let norm_src = src.strip_prefix("@project/").unwrap_or(src);
    let norm_asset = asset_id.strip_prefix("@project/").unwrap_or(asset_id);
    if norm_src == norm_asset {
        return true;
    }
    let path = Path::new(norm_src);
    if path.file_name().and_then(|s| s.to_str()) == Some(norm_asset) {
        return true;
    }
    if path.file_stem().and_then(|s| s.to_str()) == Some(norm_asset) {
        return true;
    }
    false
}

fn allocate_segment_id(base_id: &str, seg_num: usize, used_ids: &mut HashSet<String>) -> String {
    let mut suffix = seg_num;
    loop {
        let candidate = format!("{base_id}-s{suffix}");
        if used_ids.insert(candidate.clone()) {
            return candidate;
        }
        suffix += 1;
    }
}

fn generate_fresh_pair_id(
    old_link_group: &str,
    seg_idx: usize,
    seg_tl_start: f64,
    seg_tl_dur: f64,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(old_link_group.as_bytes());
    hasher.update(b":");
    hasher.update((seg_idx as u64).to_le_bytes());
    hasher.update((seg_tl_start.to_bits()).to_le_bytes());
    hasher.update((seg_tl_dur.to_bits()).to_le_bytes());
    let digest = hex::encode(hasher.finalize());
    format!("pair-{}", &digest[..8])
}

#[derive(Debug, Clone, Copy)]
struct MappedSpan<'a> {
    is_main_or_video: bool,
    tl_start: f64,
    clip_duration: f64,
    media_start: f64,
    media_end: f64,
    rate: f64,
    speed_curve: Option<&'a SpeedCurve>,
}

type WordTimeMap = HashMap<(String, String), f64>;

fn build_word_timeline_maps(
    doc: &TimelineDocument,
    asset_id: &str,
    asset_words: &[&TranscriptWord],
    deleted_set: &HashSet<&str>,
) -> (WordTimeMap, WordTimeMap) {
    let mut spans: Vec<MappedSpan<'_>> = Vec::new();
    for track in &doc.tracks {
        let is_main = doc.main_magnet_track_id.as_deref() == Some(track.id.as_str());
        for clip in &track.clips {
            if clip.disabled {
                continue;
            }
            if let Some((src, m0)) = clip_media_source(clip)
                && clip_matches_asset(src, asset_id)
            {
                let consumed = clip_consumed_source_span(clip);
                let is_video = matches!(clip.kind, ClipKind::Video { .. });
                spans.push(MappedSpan {
                    is_main_or_video: is_main || is_video,
                    tl_start: clip.start,
                    clip_duration: clip.duration,
                    media_start: m0,
                    media_end: m0 + consumed,
                    rate: linear_rate(clip),
                    speed_curve: clip.speed_curve.as_ref(),
                });
            }
        }
    }

    // Prefer main-track / video clips over detached audio mirrors when mapping media time.
    spans.sort_by(|a, b| {
        b.is_main_or_video.cmp(&a.is_main_or_video).then_with(|| {
            a.tl_start
                .partial_cmp(&b.tl_start)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });

    let map_media_instant_to_tl = |span: &MappedSpan<'_>, media_t: f64| -> f64 {
        let clamped_m = media_t.clamp(span.media_start, span.media_end);
        let local_t = if let Some(curve) = span.speed_curve {
            let off = (clamped_m - span.media_start).max(0.0);
            if curve.reverse {
                let total = curve.consumed_source_duration(span.clip_duration);
                curve.local_time_for_source_offset((total - off).max(0.0), span.clip_duration)
            } else {
                curve.local_time_for_source_offset(off, span.clip_duration)
            }
        } else {
            (clamped_m - span.media_start).max(0.0) / span.rate
        };
        (span.tl_start + local_t).max(0.0)
    };

    let mut starts = HashMap::new();
    let mut ends = HashMap::new();
    for w in asset_words {
        if deleted_set.contains(w.word_id.as_str()) {
            continue;
        }
        let key = (asset_id.to_string(), w.word_id.clone());
        let start_span = spans
            .iter()
            .find(|s| w.start_sec >= s.media_start - 1e-4 && w.start_sec <= s.media_end + 1e-4);
        let end_span = spans
            .iter()
            .find(|s| w.end_sec >= s.media_start - 1e-4 && w.end_sec <= s.media_end + 1e-4)
            .or(start_span);

        if let Some(s_span) = start_span {
            let tl_start = map_media_instant_to_tl(s_span, w.start_sec);
            let e_span = end_span.unwrap_or(s_span);
            let tl_end = map_media_instant_to_tl(e_span, w.end_sec);
            let (norm_start, norm_end) =
                if s_span.speed_curve.is_some_and(|c| c.reverse) && std::ptr::eq(s_span, e_span) {
                    (tl_start.min(tl_end), tl_start.max(tl_end))
                } else {
                    (tl_start, tl_end.max(tl_start))
                };
            starts.insert(key.clone(), norm_start);
            ends.insert(key, norm_end);
        } else if let Some(e_span) = end_span {
            let tl_end = map_media_instant_to_tl(e_span, w.end_sec);
            ends.insert(key, tl_end);
        }
    }

    (starts, ends)
}

fn reconcile_all_word_anchors(
    doc: &mut TimelineDocument,
    asset_id: &str,
    asset_words: &[&TranscriptWord],
    deleted_set: &HashSet<&str>,
    word_starts: &HashMap<(String, String), f64>,
    word_ends: &HashMap<(String, String), f64>,
) -> usize {
    let mut updated = 0;

    for track in &mut doc.tracks {
        if track.locked {
            continue;
        }
        for clip in &mut track.clips {
            let mut changed = false;

            if let Some(ref raw_start) = clip.anchor_start.clone()
                && let Ok(anchor) = WordAnchor::parse(raw_start)
                && anchor.asset_id == asset_id
            {
                let resolved = if let Some(&t) =
                    word_starts.get(&(anchor.asset_id.clone(), anchor.word_id.clone()))
                {
                    Some((t, None))
                } else if deleted_set.contains(anchor.word_id.as_str()) {
                    find_fallback_surviving_word(
                        &anchor.word_id,
                        asset_words,
                        deleted_set,
                        word_starts,
                        true,
                    )
                } else {
                    None
                };

                if let Some((word_t, reanchored_id)) = resolved {
                    let target = (word_t + anchor.offset_sec).max(0.0);
                    if (clip.start - target).abs() > 1e-4 {
                        clip.start = target;
                        changed = true;
                    }
                    if let Some(new_wid) = reanchored_id {
                        let new_anchor = WordAnchor {
                            asset_id: anchor.asset_id,
                            word_id: new_wid,
                            offset_sec: anchor.offset_sec,
                        };
                        clip.anchor_start = Some(new_anchor.format());
                        changed = true;
                    }
                }
            }

            if let Some(ref raw_end) = clip.anchor_end.clone()
                && let Ok(anchor) = WordAnchor::parse(raw_end)
                && anchor.asset_id == asset_id
            {
                let resolved = if let Some(&t) =
                    word_ends.get(&(anchor.asset_id.clone(), anchor.word_id.clone()))
                {
                    Some((t, None))
                } else if deleted_set.contains(anchor.word_id.as_str()) {
                    find_fallback_surviving_word(
                        &anchor.word_id,
                        asset_words,
                        deleted_set,
                        word_ends,
                        false,
                    )
                } else {
                    None
                };

                if let Some((word_end_t, reanchored_id)) = resolved {
                    let resolved_end = (word_end_t + anchor.offset_sec).max(0.0);
                    let target_dur = (resolved_end - clip.start).max(0.04);
                    if (clip.duration - target_dur).abs() > 1e-4 {
                        clip.duration = target_dur;
                        changed = true;
                    }
                    if let Some(new_wid) = reanchored_id {
                        let new_anchor = WordAnchor {
                            asset_id: anchor.asset_id,
                            word_id: new_wid,
                            offset_sec: anchor.offset_sec,
                        };
                        clip.anchor_end = Some(new_anchor.format());
                        changed = true;
                    }
                }
            }

            if changed {
                updated += 1;
            }
        }
    }

    updated
}

fn find_fallback_surviving_word(
    deleted_word_id: &str,
    asset_words: &[&TranscriptWord],
    deleted_set: &HashSet<&str>,
    word_times: &HashMap<(String, String), f64>,
    prefer_forward: bool,
) -> Option<(f64, Option<String>)> {
    let idx = asset_words
        .iter()
        .position(|w| w.word_id == deleted_word_id)?;

    let try_forward = || {
        for w in &asset_words[idx + 1..] {
            if !deleted_set.contains(w.word_id.as_str())
                && let Some(&t) = word_times.get(&(w.asset_id.clone(), w.word_id.clone()))
            {
                return Some((t, Some(w.word_id.clone())));
            }
        }
        None
    };

    let try_backward = || {
        for w in asset_words[..idx].iter().rev() {
            if !deleted_set.contains(w.word_id.as_str())
                && let Some(&t) = word_times.get(&(w.asset_id.clone(), w.word_id.clone()))
            {
                return Some((t, Some(w.word_id.clone())));
            }
        }
        None
    };

    if prefer_forward {
        try_forward().or_else(try_backward)
    } else {
        try_backward().or_else(try_forward)
    }
}

// ---------------------------------------------------------------------------
// Internal helpers — retake similarity & clustering
// ---------------------------------------------------------------------------

struct AnalyzedTake<'a> {
    take: &'a TakeTranscript,
    clean_tokens: Vec<String>,
    filler_count: usize,
    is_abrupt_ending: bool,
}

fn analyze_take(take: &TakeTranscript) -> AnalyzedTake<'_> {
    let mut filler_count = take.words.iter().filter(|w| w.is_filler).count();
    let raw_tokens = tokenize_text(&take.text);
    let mut clean_tokens = Vec::with_capacity(raw_tokens.len());
    let mut text_fillers = 0usize;

    for tok in raw_tokens {
        if is_filler_token(&tok) {
            text_fillers += 1;
        } else {
            clean_tokens.push(tok);
        }
    }
    filler_count = filler_count.max(text_fillers);

    let trimmed = take.text.trim_end();
    let is_abrupt_ending = trimmed.ends_with("...")
        || trimmed.ends_with('…')
        || trimmed.ends_with("--")
        || trimmed.ends_with('—')
        || trimmed.ends_with('-');

    AnalyzedTake {
        take,
        clean_tokens,
        filler_count,
        is_abrupt_ending,
    }
}

fn tokenize_text(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        if is_cjk(ch) {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            tokens.push(ch.to_string());
        } else if ch.is_alphanumeric() || ch == '\'' {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }

    tokens
        .into_iter()
        .map(|t| t.trim_matches('\'').to_string())
        .filter(|t| !t.is_empty())
        .collect()
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF | 0x3040..=0x30FF | 0xAC00..=0xD7AF
    )
}

fn is_filler_token(tok: &str) -> bool {
    matches!(
        tok,
        "um" | "uh"
            | "uhh"
            | "umm"
            | "er"
            | "erm"
            | "hmm"
            | "hm"
            | "ah"
            | "ahh"
            | "呃"
            | "嗯"
            | "啊"
    )
}

fn compute_take_similarity(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }

    let token_jaccard = jaccard_unigrams(a, b);
    let bigram_jaccard = jaccard_bigrams(a, b);
    let lcs_len = lcs_length(a, b) as f64;
    let max_len = a.len().max(b.len()) as f64;
    let min_len = a.len().min(b.len()) as f64;

    let lcs_ratio = lcs_len / max_len;
    let blended = 0.35 * token_jaccard + 0.30 * bigram_jaccard + 0.35 * lcs_ratio;

    // Recognize false-start / aborted partial takes whose prefix aligns strongly with a fuller take.
    let lcs_containment = lcs_len / min_len;
    let prefix_matches = a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count() as f64;
    let prefix_ratio = prefix_matches / min_len;

    if min_len >= 2.0 && lcs_containment >= 0.75 && prefix_ratio >= 0.65 {
        let partial_score = 0.50 * blended + 0.50 * lcs_containment;
        blended.max(partial_score)
    } else {
        blended
    }
}

fn jaccard_unigrams(a: &[String], b: &[String]) -> f64 {
    let set_a: HashSet<&str> = a.iter().map(String::as_str).collect();
    let set_b: HashSet<&str> = b.iter().map(String::as_str).collect();
    let inter = set_a.intersection(&set_b).count() as f64;
    let union = set_a.union(&set_b).count() as f64;
    if union == 0.0 { 0.0 } else { inter / union }
}

fn jaccard_bigrams(a: &[String], b: &[String]) -> f64 {
    if a.len() < 2 || b.len() < 2 {
        return jaccard_unigrams(a, b);
    }
    let bg_a: HashSet<(&str, &str)> = a
        .windows(2)
        .map(|w| (w[0].as_str(), w[1].as_str()))
        .collect();
    let bg_b: HashSet<(&str, &str)> = b
        .windows(2)
        .map(|w| (w[0].as_str(), w[1].as_str()))
        .collect();
    let inter = bg_a.intersection(&bg_b).count() as f64;
    let union = bg_a.union(&bg_b).count() as f64;
    if union == 0.0 { 0.0 } else { inter / union }
}

fn lcs_length(a: &[String], b: &[String]) -> usize {
    let m = a.len();
    let n = b.len();
    let mut prev = vec![0usize; n + 1];
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        for j in 1..=n {
            if a[i - 1] == b[j - 1] {
                curr[j] = prev[j - 1] + 1;
            } else {
                curr[j] = prev[j].max(curr[j - 1]);
            }
        }
        std::mem::swap(&mut prev, &mut curr);
        curr.fill(0);
    }
    prev[n]
}

fn select_best_take(
    members: &[usize],
    analyzed: &[AnalyzedTake<'_>],
    completeness: &[bool],
) -> usize {
    // Tier 1: latest clean complete take.
    if let Some(pos) = members
        .iter()
        .enumerate()
        .rev()
        .find(|&(pos, &idx)| completeness[pos] && analyzed[idx].filler_count == 0)
        .map(|(pos, _)| pos)
    {
        return pos;
    }

    // Tier 2: complete take with fewest fillers (latest breaks ties).
    if let Some((pos, _)) = members
        .iter()
        .enumerate()
        .filter(|&(pos, _)| completeness[pos])
        .min_by(|&(pos_a, &idx_a), &(pos_b, &idx_b)| {
            analyzed[idx_a]
                .filler_count
                .cmp(&analyzed[idx_b].filler_count)
                .then_with(|| pos_b.cmp(&pos_a))
        })
    {
        return pos;
    }

    // Tier 3: longest take, fewest fillers, latest breaks ties.
    members
        .iter()
        .enumerate()
        .max_by(|&(pos_a, &idx_a), &(pos_b, &idx_b)| {
            analyzed[idx_a]
                .clean_tokens
                .len()
                .cmp(&analyzed[idx_b].clean_tokens.len())
                .then_with(|| {
                    analyzed[idx_b]
                        .filler_count
                        .cmp(&analyzed[idx_a].filler_count)
                })
                .then_with(|| pos_a.cmp(&pos_b))
        })
        .map(|(pos, _)| pos)
        .unwrap_or(0)
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ComponentBackend, Track};
    use std::collections::BTreeMap;

    fn make_clip(id: &str, start: f64, duration: f64, kind: ClipKind) -> Clip {
        Clip {
            id: id.to_string(),
            label: None,
            start,
            duration,
            playback_rate: Some(1.0),
            volume: Some(1.0),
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
            kind,
        }
    }

    #[test]
    fn test_speech_word_deletion_splits_paired_aroll_and_shifts_word_anchors() {
        let mut vid = make_clip(
            "aroll-v1",
            0.0,
            6.0,
            ClipKind::Video {
                src: "@project/media/aroll-01.mp4".to_string(),
                media_start: 0.0,
                muted: false,
            },
        );
        vid.link_group = Some("pair-orig0001".to_string());
        vid.fade_in = Some(0.2);
        vid.fade_out = Some(0.3);

        let mut aud = make_clip(
            "aroll-a1",
            0.0,
            6.0,
            ClipKind::Audio {
                src: "@project/media/aroll-01.mp4".to_string(),
                media_start: 0.0,
            },
        );
        aud.link_group = Some("pair-orig0001".to_string());

        let broll_next = make_clip(
            "shot-next",
            6.0,
            3.0,
            ClipKind::Video {
                src: "@project/media/broll-02.mp4".to_string(),
                media_start: 0.0,
                muted: true,
            },
        );

        let mut cap1 = make_clip(
            "cap-1",
            0.2,
            1.3,
            ClipKind::Component {
                composition_src: "components/viva-caption/index.html".to_string(),
                backend: ComponentBackend::Native,
                playback_start: 0.0,
                variables: BTreeMap::from([("text".into(), serde_json::json!("Welcome"))]),
            },
        );
        cap1.anchor_start = Some("asset:aroll-01#w:w1".to_string());

        let mut cap2 = make_clip(
            "cap-2",
            3.0,
            2.0,
            ClipKind::Component {
                composition_src: "components/viva-caption/index.html".to_string(),
                backend: ComponentBackend::Native,
                playback_start: 0.0,
                variables: BTreeMap::from([("text".into(), serde_json::json!("to Viva studio"))]),
            },
        );
        cap2.anchor_start = Some("asset:aroll-01#w:w3".to_string());
        cap2.anchor_end = Some("asset:aroll-01#w:w4".to_string());

        let mut doc = TimelineDocument {
            id: "speech-test".to_string(),
            composition_id: "main".to_string(),
            title: "Speech Edit Test".to_string(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 9.0,
            main_magnet_track_id: Some("video-1".to_string()),
            transitions: Vec::new(),
            markers: Vec::new(),
            tracks: vec![
                Track {
                    id: "captions".to_string(),
                    name: "Captions".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: Vec::new(),
                    clips: vec![cap1, cap2],
                },
                Track {
                    id: "video-1".to_string(),
                    name: "V1".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: Vec::new(),
                    clips: vec![vid, broll_next],
                },
                Track {
                    id: "audio-1".to_string(),
                    name: "A1".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: Vec::new(),
                    clips: vec![aud],
                },
            ],
        };

        let words = vec![
            TranscriptWord {
                word_id: "w1".into(),
                asset_id: "aroll-01".into(),
                text: "Welcome".into(),
                start_sec: 0.2,
                end_sec: 1.5,
                is_filler: false,
            },
            TranscriptWord {
                word_id: "w2".into(),
                asset_id: "aroll-01".into(),
                text: "um".into(),
                start_sec: 1.6,
                end_sec: 2.9,
                is_filler: true,
            },
            TranscriptWord {
                word_id: "w3".into(),
                asset_id: "aroll-01".into(),
                text: "to Viva".into(),
                start_sec: 3.0,
                end_sec: 4.0,
                is_filler: false,
            },
            TranscriptWord {
                word_id: "w4".into(),
                asset_id: "aroll-01".into(),
                text: "studio".into(),
                start_sec: 4.0,
                end_sec: 5.0,
                is_filler: false,
            },
        ];

        let report =
            apply_speech_word_deletions(&mut doc, "aroll-01", &["w2".to_string()], &words, 0.05);

        assert_eq!(report.deleted_word_count, 1);
        assert_eq!(report.excised_spans.len(), 1);
        // Breath padding preserves 0.05s after w1 (1.55) and 0.05s before w3 (2.95) -> 1.40s cut.
        assert!((report.excised_spans[0].media_start - 1.55).abs() < 1e-6);
        assert!((report.excised_spans[0].media_end - 2.95).abs() < 1e-6);
        assert_eq!(report.new_link_groups.len(), 2);
        assert!(
            report
                .new_link_groups
                .iter()
                .all(|g| g.starts_with("pair-"))
        );
        assert!(report.new_link_groups.iter().all(|g| g != "pair-orig0001"));

        let v_clips = &doc.tracks[1].clips;
        let a_clips = &doc.tracks[2].clips;
        // Video track: 2 split A-roll clips + 1 following B-roll clip.
        assert_eq!(v_clips.len(), 3);
        // Audio track: 2 split paired audio clips.
        assert_eq!(a_clips.len(), 2);

        // Segment 1: [0.00, 1.55], media_start = 0.00, fresh matching pair ID.
        assert!((v_clips[0].start - 0.0).abs() < 1e-6);
        assert!((v_clips[0].duration - 1.55).abs() < 1e-6);
        assert!((a_clips[0].start - 0.0).abs() < 1e-6);
        assert!((a_clips[0].duration - 1.55).abs() < 1e-6);
        assert_eq!(v_clips[0].link_group, a_clips[0].link_group);
        assert_eq!(v_clips[0].fade_in, Some(0.2));
        assert_eq!(v_clips[0].fade_out, None);

        // Segment 2: rippled tightly by Main-Track Magnet to start = 1.55, dur = 3.05, media_start = 2.95.
        assert!((v_clips[1].start - 1.55).abs() < 1e-6);
        assert!((v_clips[1].duration - 3.05).abs() < 1e-6);
        assert!((a_clips[1].start - 1.55).abs() < 1e-6);
        assert!((a_clips[1].duration - 3.05).abs() < 1e-6);
        assert_eq!(v_clips[1].link_group, a_clips[1].link_group);
        assert_ne!(v_clips[0].link_group, v_clips[1].link_group);
        assert_eq!(v_clips[1].fade_in, None);
        assert_eq!(v_clips[1].fade_out, Some(0.3));
        if let ClipKind::Video { media_start, .. } = &v_clips[1].kind {
            assert!((*media_start - 2.95).abs() < 1e-6);
        } else {
            panic!("expected video clip");
        }

        // Subsequent B-roll rippled left by 1.40s from 6.0 -> 4.60.
        assert!((v_clips[2].start - 4.60).abs() < 1e-6);

        // Word-anchored captions updated to new timeline coordinates:
        // cap-1 stays at 0.20, cap-2 shifts from 3.00 -> 1.60 (1.55 + (3.00 - 2.95)) with duration 2.00.
        let caps = &doc.tracks[0].clips;
        assert!((caps[0].start - 0.20).abs() < 1e-6);
        assert!((caps[1].start - 1.60).abs() < 1e-6);
        assert!((caps[1].duration - 2.00).abs() < 1e-6);
        assert_eq!(report.updated_anchors_count, 1);
        assert!((report.removed_duration_sec - 1.40).abs() < 1e-6);

        // Resulting document must validate cleanly with zero errors.
        let diags = doc.validate(|_| true);
        assert!(
            diags
                .iter()
                .all(|d| d.severity != crate::DiagnosticSeverity::Error),
            "Unexpected validation errors: {diags:?}"
        );
    }

    #[test]
    fn test_detect_retake_groups_across_three_repeated_takes_and_multiple_assets() {
        let takes = vec![
            TakeTranscript {
                take_id: "t1".into(),
                asset_id: "aroll-01".into(),
                start_sec: 0.0,
                end_sec: 2.2,
                text: "Today we are launching Viva...".into(),
                words: vec![],
            },
            TakeTranscript {
                take_id: "t2".into(),
                asset_id: "aroll-01".into(),
                start_sec: 3.0,
                end_sec: 7.5,
                text: "Today we are um launching Viva the native Apple Silicon video editor".into(),
                words: vec![],
            },
            TakeTranscript {
                take_id: "t3".into(),
                asset_id: "aroll-02".into(),
                start_sec: 0.5,
                end_sec: 4.8,
                text: "Today we are launching Viva the native Apple Silicon video editor!".into(),
                words: vec![],
            },
            TakeTranscript {
                take_id: "t4-unrelated".into(),
                asset_id: "aroll-02".into(),
                start_sec: 6.0,
                end_sec: 9.0,
                text: "Subscribe now and download the open source release on GitHub.".into(),
                words: vec![],
            },
        ];

        let groups = detect_retake_groups(&takes);
        assert_eq!(groups.len(), 1);
        let group = &groups[0];
        assert_eq!(group.takes.len(), 3);
        assert_eq!(group.suggested_take_id, "t3");

        let suggested: Vec<&RetakeCandidate> = group.takes.iter().filter(|t| t.suggested).collect();
        assert_eq!(suggested.len(), 1);
        assert_eq!(suggested[0].take_id, "t3");
        assert_eq!(suggested[0].role, "best-take");
        assert_eq!(suggested[0].filler_count, 0);
        assert!(suggested[0].is_complete);

        let t1 = group.takes.iter().find(|t| t.take_id == "t1").unwrap();
        assert!(!t1.is_complete);
        assert_eq!(t1.role, "retake");

        let t2 = group.takes.iter().find(|t| t.take_id == "t2").unwrap();
        assert_eq!(t2.filler_count, 1);
        assert_eq!(t2.role, "retake");
    }

    #[test]
    fn test_detect_retake_groups_cjk_within_single_asset() {
        let takes = vec![
            TakeTranscript {
                take_id: "cn1".into(),
                asset_id: "cn-aroll".into(),
                start_sec: 0.0,
                end_sec: 2.0,
                text: "大家好，欢迎使用呃 Viva 原生视频剪辑工具".into(),
                words: vec![],
            },
            TakeTranscript {
                take_id: "cn2".into(),
                asset_id: "cn-aroll".into(),
                start_sec: 3.0,
                end_sec: 5.5,
                text: "大家好，欢迎使用 Viva 原生视频剪辑工具".into(),
                words: vec![],
            },
        ];

        let groups = detect_retake_groups(&takes);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].suggested_take_id, "cn2");
        assert_eq!(groups[0].takes.len(), 2);
    }

    #[test]
    fn test_speech_deletion_multiple_non_adjacent_words_and_reanchor_fallback() {
        let vid = make_clip(
            "v1",
            0.0,
            8.0,
            ClipKind::Video {
                src: "@project/media/talk.mp4".to_string(),
                media_start: 0.0,
                muted: false,
            },
        );
        let mut broll = make_clip(
            "broll-1",
            2.0,
            1.5,
            ClipKind::Image {
                src: "@project/media/chart.png".to_string(),
            },
        );
        // Anchored directly to w2 which gets deleted -> should snap to next surviving word w3!
        broll.anchor_start = Some("asset:talk#w:w2".to_string());

        let mut doc = TimelineDocument {
            id: "multi-cut".into(),
            composition_id: "main".into(),
            title: "Multi Cut".into(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 8.0,
            main_magnet_track_id: Some("video-1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "overlay".into(),
                    name: "Overlay".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![broll],
                },
                Track {
                    id: "video-1".into(),
                    name: "V1".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![vid],
                },
            ],
        };

        let words = vec![
            TranscriptWord {
                word_id: "w1".into(),
                asset_id: "talk".into(),
                text: "First".into(),
                start_sec: 0.0,
                end_sec: 1.5,
                is_filler: false,
            },
            TranscriptWord {
                word_id: "w2".into(),
                asset_id: "talk".into(),
                text: "uh".into(),
                start_sec: 1.5,
                end_sec: 2.5,
                is_filler: true,
            },
            TranscriptWord {
                word_id: "w3".into(),
                asset_id: "talk".into(),
                text: "second".into(),
                start_sec: 2.5,
                end_sec: 4.5,
                is_filler: false,
            },
            TranscriptWord {
                word_id: "w4".into(),
                asset_id: "talk".into(),
                text: "um".into(),
                start_sec: 4.5,
                end_sec: 5.5,
                is_filler: true,
            },
            TranscriptWord {
                word_id: "w5".into(),
                asset_id: "talk".into(),
                text: "third".into(),
                start_sec: 5.5,
                end_sec: 8.0,
                is_filler: false,
            },
        ];

        let report = apply_speech_word_deletions(
            &mut doc,
            "talk",
            &["w2".to_string(), "w4".to_string()],
            &words,
            0.0,
        );
        assert_eq!(report.deleted_word_count, 2);
        assert_eq!(report.excised_spans.len(), 2);
        // 3 surviving segments: [0..1.5], [2.5..4.5] (dur 2.0), [5.5..8.0] (dur 2.5) -> total 6.0s.
        assert_eq!(doc.tracks[1].clips.len(), 3);
        assert!((doc.duration - 6.0).abs() < 1e-6);
        // B-roll anchored to deleted w2 re-anchors onto w3 at timeline 1.5s!
        let broll_after = &doc.tracks[0].clips[0];
        assert_eq!(broll_after.anchor_start.as_deref(), Some("asset:talk#w:w3"));
        assert!((broll_after.start - 1.5).abs() < 1e-6);
    }

    #[test]
    fn test_voice_ducking_span_merging_and_html_roundtrip() {
        let mut doc = TimelineDocument {
            id: "duck-test".to_string(),
            composition_id: "main".to_string(),
            title: "Duck Test".to_string(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 15.0,
            main_magnet_track_id: None,
            transitions: Vec::new(),
            markers: Vec::new(),
            tracks: vec![
                Track {
                    id: "speech-1".to_string(),
                    name: "Speech".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: Vec::new(),
                    clips: vec![
                        make_clip(
                            "sp-1",
                            1.0,
                            2.0,
                            ClipKind::Audio {
                                src: "v1.wav".into(),
                                media_start: 0.0,
                            },
                        ),
                        // 0.3s gap after sp-1 (<= 0.5s hold_gap_sec) -> merges!
                        make_clip(
                            "sp-2",
                            3.3,
                            1.7,
                            ClipKind::Audio {
                                src: "v2.wav".into(),
                                media_start: 0.0,
                            },
                        ),
                        // Muted video clip on speech track -> ignored!
                        make_clip(
                            "muted-broll",
                            5.1,
                            1.5,
                            ClipKind::Video {
                                src: "b.mp4".into(),
                                media_start: 0.0,
                                muted: true,
                            },
                        ),
                        // 2.0s gap after sp-2 (> 0.5s hold_gap_sec) -> distinct span!
                        make_clip(
                            "sp-3",
                            7.0,
                            2.5,
                            ClipKind::Video {
                                src: "v3.mp4".into(),
                                media_start: 0.0,
                                muted: false,
                            },
                        ),
                    ],
                },
                Track {
                    id: "bgm-1".to_string(),
                    name: "Music".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: Vec::new(),
                    clips: vec![make_clip(
                        "bgm",
                        0.0,
                        15.0,
                        ClipKind::Audio {
                            src: "bgm.wav".into(),
                            media_start: 0.0,
                        },
                    )],
                },
            ],
        };

        let spans = compute_voice_ducking_spans(&doc, &["speech-1".to_string()], 0.22, 0.5);
        assert_eq!(spans.len(), 2);
        assert!((spans[0].start - 1.0).abs() < 1e-6);
        assert!((spans[0].end - 5.0).abs() < 1e-6);
        assert!((spans[0].gain - 0.22).abs() < 1e-6);
        assert!((spans[1].start - 7.0).abs() < 1e-6);
        assert!((spans[1].end - 9.5).abs() < 1e-6);

        assert!(apply_voice_ducking_to_track(&mut doc, "bgm-1", spans));
        let html = doc.to_html();
        assert!(html.contains("data-fc-duck="));

        let reparsed = TimelineDocument::from_html(&html).expect("roundtrip parse failed");
        let bgm_track = reparsed.tracks.iter().find(|t| t.id == "bgm-1").unwrap();
        assert_eq!(bgm_track.duck_spans.len(), 2);
        assert!((bgm_track.duck_spans[0].start - 1.0).abs() < 1e-6);
        assert!((bgm_track.duck_spans[0].end - 5.0).abs() < 1e-6);
        assert!((bgm_track.duck_spans[1].start - 7.0).abs() < 1e-6);
        assert!((bgm_track.duck_spans[1].end - 9.5).abs() < 1e-6);
    }

    #[test]
    fn test_speech_split_slices_speed_curve_and_volume_envelope_with_exact_integral() {
        // Original clip: duration 4.0s, linear speed curve 1.0x -> 3.0x (total source consumed = 8.0s),
        // volume envelope 0.2 -> 1.0 with an interior key at t=1.0 (gain=0.6) and t=3.5 (gain=0.9).
        let mut vid = make_clip(
            "ramp-v1",
            0.0,
            4.0,
            ClipKind::Video {
                src: "@project/media/ramp-aroll.mp4".to_string(),
                media_start: 1.0,
                muted: false,
            },
        );
        vid.playback_rate = None;
        vid.speed_curve = Some(SpeedCurve {
            version: 1,
            reverse: false,
            keys: vec![
                SpeedKey {
                    t: 0.0,
                    rate: 1.0,
                    ease: "linear".into(),
                },
                SpeedKey {
                    t: 4.0,
                    rate: 3.0,
                    ease: "linear".into(),
                },
            ],
        });
        vid.volume_envelope = Some(VolumeEnvelope {
            version: 1,
            points: vec![
                VolumePoint { t: 0.0, gain: 0.2 },
                VolumePoint { t: 1.0, gain: 0.6 },
                VolumePoint { t: 3.5, gain: 0.9 },
                VolumePoint { t: 4.0, gain: 1.0 },
            ],
        });

        let mut doc = TimelineDocument {
            id: "curve-speech-test".into(),
            composition_id: "main".into(),
            title: "Curve Speech Test".into(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 4.0,
            main_magnet_track_id: Some("video-1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "video-1".into(),
                name: "V1".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![vid.clone()],
            }],
        };

        // Source media timeline of `ramp-v1` covers [1.0, 9.0]:
        //   local t=0..2 -> source offset 0..3.0 -> media [1.0, 4.0] (w1)
        //   local t=2..3 -> source offset 3.0..5.25 -> media [4.0, 6.25] (w2, deleted!)
        //   local t=3..4 -> source offset 5.25..8.0 -> media [6.25, 9.0] (w3)
        let words = vec![
            TranscriptWord {
                word_id: "w1".into(),
                asset_id: "ramp-aroll".into(),
                text: "Start".into(),
                start_sec: 1.0,
                end_sec: 4.0,
                is_filler: false,
            },
            TranscriptWord {
                word_id: "w2".into(),
                asset_id: "ramp-aroll".into(),
                text: "uh".into(),
                start_sec: 4.0,
                end_sec: 6.25,
                is_filler: true,
            },
            TranscriptWord {
                word_id: "w3".into(),
                asset_id: "ramp-aroll".into(),
                text: "Finish".into(),
                start_sec: 6.25,
                end_sec: 9.0,
                is_filler: false,
            },
        ];

        let report =
            apply_speech_word_deletions(&mut doc, "ramp-aroll", &["w2".to_string()], &words, 0.0);
        assert_eq!(report.deleted_word_count, 1);

        let clips = &doc.tracks[0].clips;
        assert_eq!(clips.len(), 2);

        // Piece 1: local [0.0, 2.0] -> duration 2.0, media_start 1.0
        let p1 = &clips[0];
        assert!((p1.start - 0.0).abs() < 1e-6);
        assert!((p1.duration - 2.0).abs() < 1e-6);
        if let ClipKind::Video { media_start, .. } = &p1.kind {
            assert!((*media_start - 1.0).abs() < 1e-6);
        } else {
            panic!("expected video");
        }
        let sc1 = p1.speed_curve.as_ref().expect("p1 speed_curve");
        assert_eq!(sc1.keys.len(), 2);
        assert!((sc1.keys[0].t - 0.0).abs() < 1e-6);
        assert!((sc1.keys[0].rate - 1.0).abs() < 1e-6);
        assert!((sc1.keys[1].t - 2.0).abs() < 1e-6);
        assert!((sc1.keys[1].rate - 2.0).abs() < 1e-6);
        assert!((sc1.consumed_source_duration(p1.duration) - 3.0).abs() < 1e-6);

        let ve1 = p1.volume_envelope.as_ref().expect("p1 volume_envelope");
        assert_eq!(ve1.points.len(), 3);
        assert!((ve1.points[0].t - 0.0).abs() < 1e-6);
        assert!((ve1.points[0].gain - 0.2).abs() < 1e-6);
        assert!((ve1.points[1].t - 1.0).abs() < 1e-6);
        assert!((ve1.points[1].gain - 0.6).abs() < 1e-6);
        assert!((ve1.points[2].t - 2.0).abs() < 1e-6);
        // Interpolated between (1.0, 0.6) and (3.5, 0.9) at t=2.0 -> 0.6 + 0.3 * (1.0/2.5) = 0.72
        assert!((ve1.points[2].gain - 0.72).abs() < 1e-6);

        // Piece 2: local [3.0, 4.0] rippled to start=2.0, duration=1.0,
        // media_start = 1.0 + integral_0^3 (1 + 0.5t) dt = 1.0 + 5.25 = 6.25 (NOT linear 1.0 + 3*2.0 = 7.0!)
        let p2 = &clips[1];
        assert!((p2.start - 2.0).abs() < 1e-6);
        assert!((p2.duration - 1.0).abs() < 1e-6);
        if let ClipKind::Video { media_start, .. } = &p2.kind {
            assert!(
                (*media_start - 6.25).abs() < 1e-5,
                "Expected exact integral media_start=6.25, got {media_start}"
            );
        } else {
            panic!("expected video");
        }
        let sc2 = p2.speed_curve.as_ref().expect("p2 speed_curve");
        assert_eq!(sc2.keys.len(), 2);
        assert!((sc2.keys[0].t - 0.0).abs() < 1e-6);
        assert!((sc2.keys[0].rate - 2.5).abs() < 1e-6);
        assert!((sc2.keys[1].t - 1.0).abs() < 1e-6);
        assert!((sc2.keys[1].rate - 3.0).abs() < 1e-6);
        assert!((sc2.consumed_source_duration(p2.duration) - 2.75).abs() < 1e-6);

        let ve2 = p2.volume_envelope.as_ref().expect("p2 volume_envelope");
        assert_eq!(ve2.points.len(), 3);
        assert!((ve2.points[0].t - 0.0).abs() < 1e-6);
        // Interpolated between (1.0, 0.6) and (3.5, 0.9) at t=3.0 -> 0.6 + 0.3 * (2.0/2.5) = 0.84
        assert!((ve2.points[0].gain - 0.84).abs() < 1e-6);
        // Interior key at orig t=3.5 shifted by -3.0 -> t=0.5, gain=0.9
        assert!((ve2.points[1].t - 0.5).abs() < 1e-6);
        assert!((ve2.points[1].gain - 0.9).abs() < 1e-6);
        assert!((ve2.points[2].t - 1.0).abs() < 1e-6);
        assert!((ve2.points[2].gain - 1.0).abs() < 1e-6);

        // Also test direct call to shared helper `slice_clip_curves_for_subspan`.
        let mut piece = vid.clone();
        piece.duration = 1.5;
        slice_clip_curves_for_subspan(&vid, &mut piece, 1.0, 1.5);
        // Integral over [0, 1.0] of (1 + 0.5t) = 1.0 * 0.5 * (1.0 + 1.5) = 1.25 -> media_start = 2.25.
        if let ClipKind::Video { media_start, .. } = &piece.kind {
            assert!((*media_start - 2.25).abs() < 1e-6);
        }
        let sc = piece.speed_curve.as_ref().unwrap();
        assert!((sc.keys[0].t - 0.0).abs() < 1e-6);
        assert!((sc.keys[0].rate - 1.5).abs() < 1e-6);
        assert!((sc.keys[1].t - 1.5).abs() < 1e-6);
        assert!((sc.keys[1].rate - 2.25).abs() < 1e-6);
    }

    #[test]
    fn test_nonlinear_easing_speed_curve_split_conserves_integral_and_reverse() {
        let total_dur = 7.0;
        let orig_media_start = 1.5;

        for reverse in [false, true] {
            let curve = SpeedCurve {
                version: 1,
                reverse,
                keys: vec![
                    SpeedKey {
                        t: 0.0,
                        rate: 0.5,
                        ease: "ease-in".into(),
                    },
                    SpeedKey {
                        t: 2.0,
                        rate: 3.0,
                        ease: "ease-in-out".into(),
                    },
                    SpeedKey {
                        t: 4.5,
                        rate: 0.4,
                        ease: "ease-out".into(),
                    },
                    SpeedKey {
                        t: 7.0,
                        rate: 2.5,
                        ease: "linear".into(),
                    },
                ],
            };

            // Verify `instantaneous_rate_at` matches the exact numeric derivative of
            // `consumed_source_duration` at interior points of every easing segment.
            let h = 1e-6;
            for tau in [0.35, 1.4, 2.75, 3.8, 5.2, 6.6] {
                let numeric_deriv = (curve.consumed_source_duration(tau + h)
                    - curve.consumed_source_duration(tau - h))
                    / (2.0 * h);
                let analytic = curve.instantaneous_rate_at(tau);
                assert!(
                    (analytic - numeric_deriv).abs() < 1e-6,
                    "instantaneous_rate_at({tau})={analytic} diverged from numeric derivative {numeric_deriv}"
                );
            }

            let mut orig = make_clip(
                "nl-ramp",
                0.0,
                total_dur,
                ClipKind::Video {
                    src: "@project/media/ramp.mp4".into(),
                    media_start: orig_media_start,
                    muted: true,
                },
            );
            orig.playback_rate = None;
            orig.speed_curve = Some(curve.clone());
            let orig_consumed = curve.consumed_source_duration(total_dur);

            let split_offsets = [
                0.13, 0.5, 1.17, 1.99, 2.0, 2.01, 2.73, 3.5, 4.49, 4.5, 5.12, 6.37, 6.89,
            ];
            for split_t in split_offsets {
                let mut left = orig.clone();
                left.id = "nl-left".into();
                left.start = 0.0;
                left.duration = split_t;
                slice_clip_curves_for_subspan(&orig, &mut left, 0.0, split_t);

                let mut right = orig.clone();
                right.id = "nl-right".into();
                right.start = split_t;
                right.duration = total_dur - split_t;
                slice_clip_curves_for_subspan(&orig, &mut right, split_t, total_dur - split_t);

                let left_sc = left.speed_curve.as_ref().expect("left speed_curve");
                let right_sc = right.speed_curve.as_ref().expect("right speed_curve");
                assert_eq!(left_sc.reverse, reverse);
                assert_eq!(right_sc.reverse, reverse);

                let left_consumed = left_sc.consumed_source_duration(left.duration);
                let right_consumed = right_sc.consumed_source_duration(right.duration);
                let err = ((left_consumed + right_consumed) - orig_consumed).abs();
                assert!(
                    err < 1e-5,
                    "reverse={reverse}, split_t={split_t}: left({left_consumed}) + right({right_consumed}) vs orig({orig_consumed}) drifted by {err}"
                );

                // Verify exact sub-span integrals match the original curve's cumulative integral.
                let expected_left = curve.consumed_source_duration(split_t);
                assert!(
                    (left_consumed - expected_left).abs() < 1e-7,
                    "reverse={reverse}, split_t={split_t}: left_consumed={left_consumed} vs expected={expected_left}"
                );

                // Verify source media_start continuity for both forward and reverse playback.
                let (
                    ClipKind::Video {
                        media_start: l_ms, ..
                    },
                    ClipKind::Video {
                        media_start: r_ms, ..
                    },
                ) = (&left.kind, &right.kind)
                else {
                    panic!("expected video clips");
                };
                if reverse {
                    assert!(
                        (*r_ms - orig_media_start).abs() < 1e-6,
                        "reverse right media_start should equal orig_media_start"
                    );
                    assert!(
                        (*l_ms - (orig_media_start + right_consumed)).abs() < 1e-5,
                        "reverse left media_start should equal orig + right_consumed"
                    );
                } else {
                    assert!(
                        (*l_ms - orig_media_start).abs() < 1e-6,
                        "forward left media_start should equal orig_media_start"
                    );
                    assert!(
                        (*r_ms - (orig_media_start + left_consumed)).abs() < 1e-5,
                        "forward right media_start should equal orig + left_consumed"
                    );
                }

                // Verify sliced clips pass TimelineDocument::validate without FC1801 errors.
                let check_doc = TimelineDocument {
                    id: "split-check".into(),
                    composition_id: "main".into(),
                    title: "Split Check".into(),
                    format_version: 2,
                    fps: 30,
                    width: 1920,
                    height: 1080,
                    duration: total_dur,
                    main_magnet_track_id: Some("v1".into()),
                    transitions: vec![],
                    markers: vec![],
                    tracks: vec![Track {
                        id: "v1".into(),
                        name: "V1".into(),
                        hidden: false,
                        muted: false,
                        locked: false,
                        duck_spans: vec![],
                        clips: vec![left, right],
                    }],
                };
                let diags = check_doc.validate(|_| true);
                assert!(
                    diags
                        .iter()
                        .all(|d| d.severity != crate::DiagnosticSeverity::Error),
                    "reverse={reverse}, split_t={split_t}: sliced curves raised errors: {diags:?}"
                );
            }
        }
    }
}
