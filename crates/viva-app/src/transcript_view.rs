//! Transcript Speech Cut Tab & Word-Level Excision Helpers.

use anyhow::{Result, bail};
use gpui::{ClickEvent, Context, MouseButton, MouseDownEvent, SharedString, div, prelude::*};
use gpui_kit_assets::IconName as LucideIcon;
use rust_i18n::t;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use viva_acp::save_media_map;
use viva_apple_sys::{extract_audio_to_wav, speech_transcribe_audio_file};
use viva_coreai::{CoreAiExecutionRequest, CoreAiRuntime, MediaAssetEntry, MediaMap};
use viva_render::resolve_media_path;
use viva_timeline::{
    SpeechEditReport, TimelineDocument, TranscriptWord, apply_speech_word_deletions,
    slice_clip_curves_for_subspan,
};

use crate::browser_view::{allocate_unique_clip_id, sanitize_slug};
use crate::ui::components::{
    Button, ButtonSize, ButtonVariant, EmptyState, IconButton, IconName, TaskProgress,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::ui::timeline::find_clip_for_time_span;
use crate::ui::timeline::style::lucide_icon;
use crate::workbench::VivaWorkbench;

const MIN_RETAINED_SLICE_SEC: f64 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExcisionOutcome {
    pub removed_clips: usize,
    pub split_clips: usize,
    pub trimmed_clips: usize,
    pub changed: bool,
}

/// Excises the time interval `[cut_start, cut_end]` from the main video track (`main_magnet_track_id`
/// or `"video-1"`) by splitting/trimming/removing overlapping clips while preserving non-linear
/// `SpeedCurve` and `VolumeEnvelope` via [`slice_clip_curves_for_subspan`], cleaning orphaned
/// transitions, and running Main-Track Magnet ripple compaction.
pub fn excise_time_span_on_main_track(
    doc: &mut TimelineDocument,
    cut_start: f64,
    cut_end: f64,
) -> ExcisionOutcome {
    let mut outcome = ExcisionOutcome {
        removed_clips: 0,
        split_clips: 0,
        trimmed_clips: 0,
        changed: false,
    };
    if !cut_start.is_finite() || !cut_end.is_finite() || cut_end <= cut_start + 1e-4 {
        return outcome;
    }

    let main_track_id = doc
        .main_magnet_track_id
        .clone()
        .unwrap_or_else(|| "video-1".to_string());
    let Some(track_idx) = doc.tracks.iter().position(|t| t.id == main_track_id) else {
        return outcome;
    };
    if doc.tracks[track_idx].locked {
        return outcome;
    }

    let mut used_ids: HashSet<String> = doc
        .tracks
        .iter()
        .flat_map(|t| t.clips.iter().map(|c| c.id.clone()))
        .collect();

    let original_clips = std::mem::take(&mut doc.tracks[track_idx].clips);
    let mut updated_clips = Vec::with_capacity(original_clips.len() + 1);

    for mut clip in original_clips {
        let c_start = clip.start;
        let c_end = clip.end();

        // Case 1: Disjoint from [cut_start, cut_end]
        if c_end <= cut_start + 1e-6 || c_start >= cut_end - 1e-6 {
            updated_clips.push(clip);
            continue;
        }

        outcome.changed = true;

        // Case 2: Completely covered by [cut_start, cut_end] -> drop
        if c_start >= cut_start - 1e-6 && c_end <= cut_end + 1e-6 {
            outcome.removed_clips += 1;
            continue;
        }

        // Case 3: Clip strictly straddles [cut_start, cut_end] -> split into left + right
        if c_start < cut_start && c_end > cut_end {
            let orig = clip;
            let left_dur = cut_start - c_start;
            let right_dur = c_end - cut_end;

            if left_dur >= MIN_RETAINED_SLICE_SEC {
                let mut left = orig.clone();
                left.duration = left_dur;
                slice_clip_curves_for_subspan(&orig, &mut left, 0.0, left_dur);
                left.fade_in = left.fade_in.map(|f| f.min(left_dur));
                left.fade_out = None;
                updated_clips.push(left);
            }
            if right_dur >= MIN_RETAINED_SLICE_SEC {
                let mut right = orig.clone();
                right.id = allocate_unique_clip_id(&mut used_ids, &orig.id, "cut");
                right.start = cut_end;
                right.duration = right_dur;
                slice_clip_curves_for_subspan(&orig, &mut right, cut_end - c_start, right_dur);
                right.fade_in = None;
                right.fade_out = right.fade_out.map(|f| f.min(right_dur));
                updated_clips.push(right);
            }
            outcome.split_clips += 1;
            continue;
        }

        // Case 4: Overlap trims the right tail of `clip`
        if c_start < cut_start && c_end > cut_start {
            let new_dur = cut_start - c_start;
            if new_dur >= MIN_RETAINED_SLICE_SEC {
                let orig = clip.clone();
                let trim_tail = (c_end - cut_start).max(0.0);
                clip.duration = new_dur;
                slice_clip_curves_for_subspan(&orig, &mut clip, 0.0, new_dur);
                clip.fade_in = clip.fade_in.map(|f| f.min(new_dur));
                clip.fade_out = clip.fade_out.and_then(|f| {
                    let rem = f - trim_tail;
                    if rem > 1e-4 {
                        Some(rem.min(new_dur))
                    } else {
                        None
                    }
                });
                updated_clips.push(clip);
                outcome.trimmed_clips += 1;
            } else {
                outcome.removed_clips += 1;
            }
            continue;
        }

        // Case 5: Overlap trims the left head of `clip`
        let new_dur = c_end - cut_end;
        if new_dur >= MIN_RETAINED_SLICE_SEC {
            let orig = clip.clone();
            let trim_delta = cut_end - c_start;
            clip.start = cut_end;
            clip.duration = new_dur;
            slice_clip_curves_for_subspan(&orig, &mut clip, trim_delta, new_dur);
            clip.fade_in = clip.fade_in.and_then(|f| {
                let rem = f - trim_delta;
                if rem > 1e-4 {
                    Some(rem.min(new_dur))
                } else {
                    None
                }
            });
            clip.fade_out = clip.fade_out.map(|f| f.min(new_dur));
            updated_clips.push(clip);
            outcome.trimmed_clips += 1;
        } else {
            outcome.removed_clips += 1;
        }
    }

    doc.tracks[track_idx].clips = updated_clips;

    if outcome.changed {
        let live_ids: HashSet<String> = doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter().map(|c| c.id.clone()))
            .collect();
        doc.transitions
            .retain(|tr| live_ids.contains(&tr.from) && live_ids.contains(&tr.to));
        doc.apply_main_track_magnet();
    }

    outcome
}

fn is_audio_or_video_asset(asset: &MediaAssetEntry) -> bool {
    let ext = Path::new(&asset.media_path)
        .extension()
        .or_else(|| Path::new(&asset.display_name).extension())
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    !matches!(
        ext.as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tiff" | "tif" | "heic" | "gif" | "svg"
    )
}

fn asset_words_to_transcript_words(
    asset: &MediaAssetEntry,
    target_asset_id: &str,
) -> Vec<TranscriptWord> {
    asset
        .words
        .iter()
        .map(|w| TranscriptWord {
            word_id: w.word_id.clone(),
            asset_id: target_asset_id.to_string(),
            text: w.text.clone(),
            start_sec: w.start_sec,
            end_sec: w.end_sec,
            is_filler: false,
        })
        .collect()
}

/// Runs canonical [`viva_timeline::apply_speech_word_deletions`] for `deleted_word_ids` on `asset_id`,
/// preserving paired `<video>`/`<audio>` `pair-<hex>` link groups and `data-fc-anchor` captions.
/// Falls back to matching via `asset.media_path` when clips reference `@project/media/...` directly.
pub fn excise_speech_words(
    doc: &mut TimelineDocument,
    media_map: &mut MediaMap,
    asset_id: &str,
    deleted_word_ids: &[String],
    breath_pad_sec: f64,
) -> Option<SpeechEditReport> {
    if deleted_word_ids.is_empty() {
        return None;
    }
    let asset = media_map.assets.get(asset_id)?.clone();
    if asset.words.is_empty() {
        return None;
    }

    let words_by_id = asset_words_to_transcript_words(&asset, asset_id);
    let mut report = apply_speech_word_deletions(
        doc,
        asset_id,
        deleted_word_ids,
        &words_by_id,
        breath_pad_sec,
    );

    if report.affected_clip_ids.is_empty()
        && !asset.media_path.is_empty()
        && asset.media_path != asset_id
    {
        let words_by_path = asset_words_to_transcript_words(&asset, &asset.media_path);
        let alt = apply_speech_word_deletions(
            doc,
            &asset.media_path,
            deleted_word_ids,
            &words_by_path,
            breath_pad_sec,
        );
        if !alt.affected_clip_ids.is_empty() {
            report = alt;
        }
    }

    if !report.affected_clip_ids.is_empty() {
        let del_set: HashSet<&str> = deleted_word_ids.iter().map(String::as_str).collect();
        if let Some(entry) = media_map.assets.get_mut(asset_id) {
            entry
                .words
                .retain(|w| !del_set.contains(w.word_id.as_str()));
        }
    }

    Some(report)
}

/// Runs Apple SpeechAnalyzer + CoreAI `sensevoice-small-int8` transcription on an audio/video asset,
/// automatically extracting 16 kHz mono WAV from container formats when needed, updates `media_map`,
/// and persists `.viva/media-map.json`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn transcribe_asset_audio_to_media_map(
    workspace_root: &Path,
    media_map: &mut MediaMap,
    asset_id: &str,
) -> Result<(usize, usize)> {
    transcribe_asset_audio_into_media_map_cancellable(workspace_root, media_map, asset_id, None)
}

fn transcribe_asset_audio_into_media_map_cancellable(
    workspace_root: &Path,
    media_map: &mut MediaMap,
    asset_id: &str,
    cancel_flag: Option<&AtomicBool>,
) -> Result<(usize, usize)> {
    let is_cancelled = || cancel_flag.is_some_and(|flag| flag.load(Ordering::Relaxed));
    if is_cancelled() {
        return Ok((0, 0));
    }

    let asset = media_map.assets.get(asset_id).cloned().ok_or_else(|| {
        anyhow::anyhow!(
            "{}",
            t!("timeline.transcript.err_asset_not_found", id = asset_id)
        )
    })?;

    let resolved =
        resolve_media_path(&asset.media_path, Some(workspace_root)).ok_or_else(|| {
            anyhow::anyhow!(
                "{}",
                t!(
                    "timeline.transcript.err_path_unresolved",
                    path = asset.media_path.as_str()
                )
            )
        })?;
    if !resolved.is_file() {
        let disp = resolved.display().to_string();
        bail!(
            "{}",
            t!("timeline.transcript.err_file_missing", path = disp.as_str())
        );
    }

    let ext = resolved
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let wav_path = if ext == "wav" {
        resolved.clone()
    } else {
        if is_cancelled() {
            return Ok((0, 0));
        }
        let cache_dir = workspace_root.join(".viva").join("asr-cache");
        std::fs::create_dir_all(&cache_dir)?;
        let out_wav = cache_dir.join(format!("{}.wav", sanitize_slug(asset_id)));
        extract_audio_to_wav(&resolved, &out_wav, 16_000.0, 1)?;
        out_wav
    };

    if is_cancelled() {
        return Ok((0, 0));
    }

    // Prefer macOS Speech.framework (`SpeechAnalyzer` / `SFSpeechRecognizer`) recognized text when
    // authorized on-device, feeding it into `sensevoice-small-int8` for forced word-level timestamps;
    // gracefully degrades to pure acoustic VAD + syllable segmentation on headless hosts.
    let native_text = speech_transcribe_audio_file(&wav_path, "zh-CN")
        .ok()
        .and_then(|res| {
            if res.authorized && res.available {
                res.full_text
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty())
            } else {
                None
            }
        })
        .or_else(|| {
            speech_transcribe_audio_file(&wav_path, "en-US")
                .ok()
                .and_then(|res| {
                    if res.authorized && res.available {
                        res.full_text
                            .map(|t| t.trim().to_string())
                            .filter(|t| !t.is_empty())
                    } else {
                        None
                    }
                })
        });

    if is_cancelled() {
        return Ok((0, 0));
    }

    // Clear stale speech.transcript observations for this asset before ingesting fresh output
    media_map
        .observations
        .retain(|o| !(o.asset_id == asset_id && o.analysis_key == "speech.transcript"));

    let req = CoreAiExecutionRequest {
        model_id: "sensevoice-small-int8".to_string(),
        input_path: Some(wav_path),
        output_path: None,
        text_prompt: native_text,
        language: Some("zh-CN".to_string()),
        custom_coreai_bundle: None,
    };

    CoreAiRuntime::execute_into_media_map(media_map, asset_id, &req)?;

    // Strictly guard disk persistence so a cancelled job can never overwrite `.viva/media-map.json`.
    if is_cancelled() {
        return Ok((0, 0));
    }
    save_media_map(workspace_root, media_map)?;

    let word_count = media_map
        .assets
        .get(asset_id)
        .map(|a| a.words.len())
        .unwrap_or(0);
    let obs_count = media_map
        .observations
        .iter()
        .filter(|o| o.asset_id == asset_id && o.analysis_key == "speech.transcript")
        .count();

    Ok((word_count, obs_count))
}

/// Excises a `MediaObservation` sentence from the timeline. When the observation's asset has
/// `WordTimestamp`s that match timeline clips, executes canonical [`apply_speech_word_deletions`]
/// so paired `<video>`/`<audio>` `pair-<hex>` links and `data-fc-anchor` captions stay intact;
/// otherwise falls back to main-track interval excision and shifts subsequent demo observations.
pub fn excise_transcript_observation(
    doc: &mut TimelineDocument,
    media_map: &mut MediaMap,
    obs_id: &str,
) -> Option<ExcisionOutcome> {
    let obs = media_map
        .observations
        .iter()
        .find(|o| o.id == obs_id)?
        .clone();

    if let Some(asset) = media_map.assets.get(&obs.asset_id).cloned()
        && !asset.words.is_empty()
    {
        let overlapping: Vec<_> = asset
            .words
            .iter()
            .filter(|w| w.end_sec > obs.start_sec + 1e-4 && w.start_sec < obs.end_sec - 1e-4)
            .collect();
        if !overlapping.is_empty() {
            let deleted_word_ids: Vec<String> =
                overlapping.iter().map(|w| w.word_id.clone()).collect();
            let words_by_id = asset_words_to_transcript_words(&asset, &obs.asset_id);
            let mut report = apply_speech_word_deletions(
                doc,
                &obs.asset_id,
                &deleted_word_ids,
                &words_by_id,
                0.04,
            );

            if report.affected_clip_ids.is_empty()
                && !asset.media_path.is_empty()
                && asset.media_path != obs.asset_id
            {
                let span_start = overlapping
                    .iter()
                    .map(|w| w.start_sec)
                    .fold(f64::INFINITY, f64::min);
                let span_end = overlapping
                    .iter()
                    .map(|w| w.end_sec)
                    .fold(0.0_f64, f64::max);
                let obs_dur = (obs.end_sec - obs.start_sec).max(1e-4);
                if (span_end - span_start) >= obs_dur * 0.6 {
                    let words_by_path = asset_words_to_transcript_words(&asset, &asset.media_path);
                    let alt = apply_speech_word_deletions(
                        doc,
                        &asset.media_path,
                        &deleted_word_ids,
                        &words_by_path,
                        0.04,
                    );
                    if !alt.affected_clip_ids.is_empty() {
                        report = alt;
                    }
                }
            }

            if !report.affected_clip_ids.is_empty() {
                let del_set: HashSet<&str> = deleted_word_ids.iter().map(String::as_str).collect();
                media_map.observations.retain(|o| o.id != obs_id);
                if let Some(entry) = media_map.assets.get_mut(&obs.asset_id) {
                    entry
                        .words
                        .retain(|w| !del_set.contains(w.word_id.as_str()));
                }
                return Some(ExcisionOutcome {
                    removed_clips: report.removed_clip_ids.len(),
                    split_clips: report.generated_clip_ids.len(),
                    trimmed_clips: report.affected_clip_ids.len(),
                    changed: true,
                });
            }
        }
    }

    let outcome = excise_time_span_on_main_track(doc, obs.start_sec, obs.end_sec);
    if !outcome.changed {
        return Some(outcome);
    }

    let cut_len = (obs.end_sec - obs.start_sec).max(0.0);
    media_map.observations.retain(|o| o.id != obs_id);
    for other in &mut media_map.observations {
        if other.asset_id == obs.asset_id && other.start_sec >= obs.end_sec - 1e-4 {
            other.start_sec = (other.start_sec - cut_len).max(0.0);
            other.end_sec = (other.end_sec - cut_len).max(other.start_sec);
        }
    }
    if let Some(asset) = media_map.assets.get_mut(&obs.asset_id) {
        asset
            .words
            .retain(|w| w.end_sec <= obs.start_sec + 1e-4 || w.start_sec >= obs.end_sec - 1e-4);
        for w in &mut asset.words {
            if w.start_sec >= obs.end_sec - 1e-4 {
                w.start_sec = (w.start_sec - cut_len).max(0.0);
                w.end_sec = (w.end_sec - cut_len).max(w.start_sec);
            }
        }
    }
    Some(outcome)
}

impl VivaWorkbench {
    pub(crate) fn excise_transcript_line(&mut self, obs_id: &str, cx: &mut Context<Self>) {
        self.stop_playback();
        self.sync_current_revision_media_map_snapshot();
        let Some(outcome) =
            excise_transcript_observation(&mut self.doc, &mut self.media_map, obs_id)
        else {
            self.status_banner =
                t!("timeline.transcript.status_phrase_not_found", id = obs_id).into_owned();
            cx.notify();
            return;
        };
        if !outcome.changed {
            self.status_banner = t!("timeline.transcript.status_phrase_no_overlap").into_owned();
            cx.notify();
            return;
        }
        let _ = save_media_map(&self.workspace.root, &self.media_map);
        self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
        self.timeline_ui.clear_transcript_selection();
        let msg = t!(
            "timeline.transcript.status_phrase_excised",
            split = outcome.split_clips,
            trimmed = outcome.trimmed_clips,
            removed = outcome.removed_clips
        )
        .into_owned();
        self.commit_doc(&msg);
        cx.notify();
    }

    pub(crate) fn excise_transcript_word(
        &mut self,
        asset_id: &str,
        word_id: &str,
        cx: &mut Context<Self>,
    ) {
        self.excise_transcript_words_batch(asset_id, &[word_id.to_string()], cx);
    }

    pub(crate) fn excise_transcript_words_batch(
        &mut self,
        asset_id: &str,
        word_ids: &[String],
        cx: &mut Context<Self>,
    ) {
        if word_ids.is_empty() {
            return;
        }
        self.stop_playback();
        self.sync_current_revision_media_map_snapshot();
        let Some(report) =
            excise_speech_words(&mut self.doc, &mut self.media_map, asset_id, word_ids, 0.04)
        else {
            let label = word_ids.first().map(String::as_str).unwrap_or("");
            self.status_banner =
                t!("timeline.transcript.status_word_not_found", word = label).into_owned();
            cx.notify();
            return;
        };
        if report.affected_clip_ids.is_empty() {
            self.status_banner = t!("timeline.transcript.status_word_no_hit").into_owned();
            cx.notify();
            return;
        }
        let _ = save_media_map(&self.workspace.root, &self.media_map);
        self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
        self.timeline_ui.clear_transcript_selection();
        let key = if word_ids.len() == 1 {
            "timeline.transcript.status_word_excised_one"
        } else {
            "timeline.transcript.status_word_excised_other"
        };
        let msg = t!(
            key,
            count = word_ids.len(),
            links = report.new_link_groups.len(),
            anchors = report.updated_anchors_count
        )
        .into_owned();
        self.commit_doc(&msg);
        cx.notify();
    }

    pub(crate) fn delete_selected_transcript_words(&mut self, cx: &mut Context<Self>) {
        let Some(resolved) = self
            .timeline_ui
            .resolve_transcript_selection(&self.media_map)
        else {
            return;
        };
        self.excise_transcript_words_batch(&resolved.asset_id, &resolved.word_ids, cx);
    }

    pub(crate) fn transcribe_asset_with_speech_analyzer(
        &mut self,
        asset_id: String,
        cx: &mut Context<Self>,
    ) {
        if self.background_job_busy || self.transcribing_asset_id.is_some() {
            self.status_banner = t!("timeline.transcript.busy").into_owned();
            cx.notify();
            return;
        }
        let Some(asset_name) = self
            .media_map
            .assets
            .get(&asset_id)
            .map(|a| a.display_name.clone())
        else {
            return;
        };

        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.background_job_busy = true;
        self.transcribing_asset_id = Some(asset_id.clone());
        self.timeline_ui.transcribe_cancel = Some(cancel_flag.clone());
        self.status_banner = t!("timeline.transcript.transcribing").into_owned();
        cx.notify();

        let workspace_root = self.workspace.root.clone();
        let mut working_map = self.media_map.clone();
        let target_id = asset_id.clone();
        let cancel_bg = cancel_flag.clone();
        let cancel_ui = cancel_flag;

        cx.spawn(async move |this, cx| {
            let outcome = cx
                .background_executor()
                .spawn(async move {
                    let counts = transcribe_asset_audio_into_media_map_cancellable(
                        &workspace_root,
                        &mut working_map,
                        &target_id,
                        Some(cancel_bg.as_ref()),
                    )?;
                    Ok::<(MediaMap, usize, usize), anyhow::Error>((working_map, counts.0, counts.1))
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                if cancel_ui.load(Ordering::Relaxed) {
                    if view
                        .timeline_ui
                        .transcribe_cancel
                        .as_ref()
                        .is_some_and(|flag| Arc::ptr_eq(flag, &cancel_ui))
                    {
                        view.timeline_ui.transcribe_cancel = None;
                    }
                    cx.notify();
                    return;
                }

                view.transcribing_asset_id = None;
                view.background_job_busy = false;
                if view
                    .timeline_ui
                    .transcribe_cancel
                    .as_ref()
                    .is_some_and(|flag| Arc::ptr_eq(flag, &cancel_ui))
                {
                    view.timeline_ui.transcribe_cancel = None;
                }
                match outcome {
                    Ok((updated_map, words, segments)) => {
                        view.media_map = updated_map;
                        view.sync_current_revision_media_map_snapshot();
                        let msg = format!("{asset_name}: {segments} · {words}");
                        view.status_banner = msg.clone();
                        view.chat.push_system(msg);
                    }
                    Err(e) => {
                        let msg = format!("{asset_name}: {e}");
                        view.status_banner = msg.clone();
                        view.chat.push_system(msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn select_transcript_word_and_sync(
        &mut self,
        asset_id: &str,
        word_id: &str,
        start_sec: f64,
        end_sec: f64,
        extend: bool,
        cx: &mut Context<Self>,
    ) {
        self.stop_playback();
        self.timeline_ui.select_word(asset_id, word_id, extend);
        let seek_target = self
            .timeline_ui
            .resolve_transcript_selection(&self.media_map)
            .map(|r| (r.start_sec, r.end_sec))
            .unwrap_or((start_sec, end_sec));
        self.playhead_sec = seek_target.0.clamp(0.0, self.doc.duration);
        if let Some(clip_id) = find_clip_for_time_span(&self.doc, seek_target.0, seek_target.1) {
            self.selected_clip_id = Some(clip_id);
        }
        self.refresh_preview();
        cx.notify();
    }

    /// Slim single-line transcript preview shown when the bottom panel is collapsed on the Transcript tab.
    pub(crate) fn render_transcript_collapsed_strip(&self, cx: &mut Context<Self>) -> gpui::Div {
        let theme = cx.viva_theme().clone();
        let active_line = self
            .media_map
            .observations
            .iter()
            .filter(|o| o.analysis_key == "speech.transcript")
            .find(|o| self.playhead_sec >= o.start_sec && self.playhead_sec <= o.end_sec)
            .map(|o| (o.start_sec, o.text.clone()));

        let mut row = div()
            .flex_1()
            .min_w_0()
            .h_full()
            .px(theme.spacing.sm)
            .flex()
            .items_center()
            .gap(theme.spacing.sm)
            .child(lucide_icon(
                LucideIcon::FileText,
                theme.icons.sm,
                theme.colors.text.tertiary,
            ));

        if let Some((start_sec, text)) = active_line {
            row = row
                .child(
                    div()
                        .flex_shrink_0()
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.accent_text)
                        .child(SharedString::from(format!("{start_sec:.1}s"))),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_size(theme.typography.label)
                        .text_color(theme.colors.text.primary)
                        .child(SharedString::from(text)),
                );
        } else {
            row = row.child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_size(theme.typography.label)
                    .text_color(theme.colors.text.tertiary)
                    .child(t!("timeline.transcript.empty_title").into_owned()),
            );
        }

        row
    }

    pub(crate) fn render_transcript_tab(&self, cx: &mut Context<Self>) -> gpui::Div {
        let theme = cx.viva_theme().clone();
        let mut panel = div()
            .w_full()
            .flex()
            .flex_col()
            .gap(theme.spacing.sm)
            .p(theme.spacing.md)
            .bg(theme.colors.bg.panel)
            .child(
                div()
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.secondary)
                    .child(t!("timeline.transcript.subtitle").into_owned()),
            );

        // Active transcription progress indicator (reuses shared TaskProgress pattern).
        if let Some(ref busy_id) = self.transcribing_asset_id {
            let busy_name = self
                .media_map
                .assets
                .get(busy_id)
                .map(|a| a.display_name.clone())
                .unwrap_or_else(|| busy_id.clone());
            panel = panel.child(
                TaskProgress::new(
                    "transcript-active-progress",
                    t!("timeline.transcript.transcribing").into_owned(),
                )
                .indeterminate()
                .detail(busy_name)
                .compact(true)
                .on_cancel(cx.listener(|this, _: &ClickEvent, _, cx| {
                    if let Some(flag) = this.timeline_ui.transcribe_cancel.take() {
                        flag.store(true, Ordering::Relaxed);
                    }
                    this.transcribing_asset_id = None;
                    this.background_job_busy = false;
                    this.status_banner = t!("timeline.transcript.cancelled").into_owned();
                    cx.notify();
                })),
            );
        }

        // Active word selection action bar (bound directly to timeline selection & text-based delete).
        if let Some(resolved) = self
            .timeline_ui
            .resolve_transcript_selection(&self.media_map)
        {
            let sel_key = if resolved.word_ids.len() == 1 {
                "timeline.transcript.selection_one"
            } else {
                "timeline.transcript.selection_other"
            };
            let start_label = format!("{:.2}s", resolved.start_sec);
            let end_label = format!("{:.2}s", resolved.end_sec);
            let sel_summary = t!(
                sel_key,
                count = resolved.word_ids.len(),
                start = start_label.as_str(),
                end = end_label.as_str()
            )
            .into_owned();
            let jump_start = resolved.start_sec;
            let jump_end = resolved.end_sec;

            panel = panel.child(
                div()
                    .px(theme.spacing.sm)
                    .py(theme.spacing.xs)
                    .rounded(theme.radii.md)
                    .bg(theme.colors.accent_muted)
                    .border_1()
                    .border_color(theme.colors.accent)
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(theme.spacing.sm)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .text_size(theme.typography.label)
                            .text_color(theme.colors.text.primary)
                            .child(lucide_icon(
                                LucideIcon::Scissors,
                                theme.icons.sm,
                                theme.colors.accent_text,
                            ))
                            .child(SharedString::from(sel_summary)),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(
                                Button::new("tr-sel-jump")
                                    .variant(ButtonVariant::Ghost)
                                    .size(ButtonSize::Sm)
                                    .label(t!("timeline.transcript.seek_selection").into_owned())
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        this.stop_playback();
                                        this.playhead_sec =
                                            jump_start.clamp(0.0, this.doc.duration);
                                        if let Some(cid) =
                                            find_clip_for_time_span(&this.doc, jump_start, jump_end)
                                        {
                                            this.selected_clip_id = Some(cid);
                                        }
                                        this.refresh_preview();
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("tr-sel-delete")
                                    .variant(ButtonVariant::Danger)
                                    .size(ButtonSize::Sm)
                                    .label(t!("timeline.transcript.delete_selected").into_owned())
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.delete_selected_transcript_words(cx);
                                    })),
                            )
                            .child(
                                Button::new("tr-sel-clear")
                                    .variant(ButtonVariant::Ghost)
                                    .size(ButtonSize::Sm)
                                    .label(t!("timeline.transcript.clear_selection").into_owned())
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.timeline_ui.clear_transcript_selection();
                                        cx.notify();
                                    })),
                            ),
                    ),
            );
        }

        // Audio/Video assets with one-click transcription button.
        let av_assets: Vec<_> = self
            .media_map
            .assets
            .values()
            .filter(|a| is_audio_or_video_asset(a))
            .collect();
        if !av_assets.is_empty() {
            let mut assets_row = div().flex().flex_col().gap(theme.spacing.xs);
            for asset in av_assets {
                let aid = asset.asset_id.clone();
                let is_busy = self.transcribing_asset_id.as_deref() == Some(aid.as_str());
                let meta = t!(
                    "timeline.transcript.asset_meta",
                    duration = format!("{:.1}", asset.duration_sec).as_str(),
                    count = asset.words.len()
                )
                .into_owned();
                assets_row = assets_row.child(render_asset_transcribe_row(
                    &theme,
                    &aid,
                    &asset.display_name,
                    &meta,
                    is_busy,
                    self.background_job_busy || self.transcribing_asset_id.is_some(),
                    cx,
                ));
            }
            panel = panel.child(assets_row);
        }

        let transcript_obs: Vec<_> = self
            .media_map
            .observations
            .iter()
            .filter(|o| o.analysis_key == "speech.transcript")
            .collect();

        if transcript_obs.is_empty() {
            let desc = if self.media_map.assets.values().any(is_audio_or_video_asset) {
                t!("timeline.transcript.empty_description").into_owned()
            } else {
                t!("timeline.transcript.no_media_hint").into_owned()
            };
            panel = panel.child(
                EmptyState::new(t!("timeline.transcript.empty_title").into_owned())
                    .icon(IconName::Mic)
                    .description(desc)
                    .compact(true),
            );
        } else {
            let mut obs_list = div().flex().flex_col().gap(theme.spacing.xs);
            for obs in transcript_obs {
                let jump_t = obs.start_sec;
                let end_t = obs.end_sec;
                let oid = obs.id.clone();
                let active = self.playhead_sec >= obs.start_sec && self.playhead_sec <= obs.end_sec;
                let speaker = obs
                    .speaker
                    .clone()
                    .unwrap_or_else(|| t!("timeline.transcript.speaker_default").into_owned());

                obs_list = obs_list.child(
                    div()
                        .id(SharedString::from(format!("tr-obs-{}", obs.id)))
                        .p(theme.spacing.sm)
                        .rounded(theme.radii.md)
                        .cursor_pointer()
                        .bg(if active {
                            theme.colors.accent_muted
                        } else {
                            theme.colors.bg.elevated
                        })
                        .hover(|s| s.bg(theme.colors.bg.hover))
                        .border_1()
                        .border_color(if active {
                            theme.colors.accent
                        } else {
                            theme.colors.border.subtle
                        })
                        .flex()
                        .flex_col()
                        .gap(theme.spacing.xs)
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                this.stop_playback();
                                this.playhead_sec = jump_t.clamp(0.0, this.doc.duration);
                                if let Some(cid) = find_clip_for_time_span(&this.doc, jump_t, end_t)
                                {
                                    this.selected_clip_id = Some(cid);
                                }
                                this.refresh_preview();
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(theme.spacing.sm)
                                .child(
                                    div()
                                        .text_size(theme.typography.caption)
                                        .text_color(if active {
                                            theme.colors.accent_text
                                        } else {
                                            theme.colors.text.secondary
                                        })
                                        .child(SharedString::from(format!(
                                            "{speaker} · {:.2}s – {:.2}s",
                                            obs.start_sec, obs.end_sec
                                        ))),
                                )
                                .child(
                                    Button::new(SharedString::from(format!("excise-{oid}")))
                                        .variant(ButtonVariant::Ghost)
                                        .size(ButtonSize::Sm)
                                        .label(t!("timeline.transcript.remove_phrase").into_owned())
                                        .on_click(cx.listener(
                                            move |this, _: &ClickEvent, _, cx| {
                                                this.excise_transcript_line(&oid, cx);
                                            },
                                        )),
                                ),
                        )
                        .child(
                            div()
                                .text_size(theme.typography.body)
                                .text_color(theme.colors.text.primary)
                                .child(SharedString::from(obs.text.clone())),
                        ),
                );
            }
            panel = panel.child(obs_list);
        }

        // Word-level interactive transcript editor (click to select + seek, Shift+click range, remove word).
        let mut words_section = div().flex().flex_wrap().gap(theme.spacing.xs);
        let mut word_total = 0_usize;
        for asset in self.media_map.assets.values() {
            let selected_set = self
                .timeline_ui
                .selected_word_id_set(&self.media_map, &asset.asset_id);
            for w in &asset.words {
                word_total += 1;
                let wt = w.start_sec;
                let wend = w.end_sec;
                let aid = asset.asset_id.clone();
                let wid_raw = w.word_id.clone();
                let aid_del = asset.asset_id.clone();
                let wid_del = w.word_id.clone();
                let wid = format!("word-chip-{}-{}", asset.asset_id, w.word_id);
                let del_id = format!("word-del-{}-{}", asset.asset_id, w.word_id);
                let is_playhead_active =
                    self.playhead_sec >= w.start_sec && self.playhead_sec <= w.end_sec;
                let is_selected = selected_set.contains(&w.word_id);

                let (chip_bg, chip_border, chip_fg) = if is_selected {
                    (
                        theme.colors.accent,
                        theme.colors.accent,
                        theme.colors.text.on_accent,
                    )
                } else if is_playhead_active {
                    (
                        theme.colors.accent_muted,
                        theme.colors.accent_text,
                        theme.colors.text.primary,
                    )
                } else {
                    (
                        theme.colors.bg.elevated,
                        theme.colors.border.subtle,
                        theme.colors.text.primary,
                    )
                };

                words_section = words_section.child(
                    div()
                        .id(SharedString::from(wid))
                        .px(theme.spacing.sm)
                        .py(theme.spacing.xs)
                        .rounded(theme.radii.sm)
                        .cursor_pointer()
                        .flex()
                        .items_center()
                        .gap(theme.spacing.xs)
                        .bg(chip_bg)
                        .hover(|s| {
                            if is_selected {
                                s.bg(theme.colors.accent_hover)
                            } else {
                                s.bg(theme.colors.bg.hover)
                            }
                        })
                        .border_1()
                        .border_color(chip_border)
                        .text_size(theme.typography.label)
                        .text_color(chip_fg)
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                                this.select_transcript_word_and_sync(
                                    &aid,
                                    &wid_raw,
                                    wt,
                                    wend,
                                    event.modifiers.shift,
                                    cx,
                                );
                                cx.stop_propagation();
                            }),
                        )
                        .child(SharedString::from(w.text.clone()))
                        .child(
                            IconButton::new(SharedString::from(del_id), IconName::X)
                                .variant(ButtonVariant::Ghost)
                                .size(ButtonSize::Sm)
                                .tooltip(t!("timeline.transcript.remove_word").into_owned())
                                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                    this.excise_transcript_word(&aid_del, &wid_del, cx);
                                    cx.stop_propagation();
                                })),
                        ),
                );
            }
        }

        if word_total > 0 {
            panel = panel
                .child(
                    div()
                        .pt(theme.spacing.sm)
                        .border_t_1()
                        .border_color(theme.colors.border.subtle)
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.secondary)
                        .child(
                            t!("timeline.transcript.words_header", count = word_total).into_owned(),
                        ),
                )
                .child(words_section);
        }

        panel
    }
}

fn render_asset_transcribe_row(
    theme: &VivaTheme,
    asset_id: &str,
    display_name: &str,
    meta: &str,
    is_busy: bool,
    any_busy: bool,
    cx: &mut Context<VivaWorkbench>,
) -> gpui::Div {
    let aid = asset_id.to_string();
    div()
        .px(theme.spacing.sm)
        .py(theme.spacing.xs)
        .rounded(theme.radii.md)
        .bg(theme.colors.bg.elevated)
        .border_1()
        .border_color(theme.colors.border.subtle)
        .flex()
        .items_center()
        .justify_between()
        .gap(theme.spacing.sm)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .items_center()
                .gap(theme.spacing.sm)
                .child(lucide_icon(
                    LucideIcon::Mic,
                    theme.icons.sm,
                    theme.colors.text.secondary,
                ))
                .child(
                    div()
                        .min_w_0()
                        .truncate()
                        .text_size(theme.typography.label)
                        .text_color(theme.colors.text.primary)
                        .child(SharedString::from(display_name.to_string())),
                )
                .child(
                    div()
                        .flex_shrink_0()
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.tertiary)
                        .child(SharedString::from(meta.to_string())),
                ),
        )
        .child(
            Button::new(SharedString::from(format!("asr-run-{aid}")))
                .variant(ButtonVariant::Primary)
                .size(ButtonSize::Sm)
                .icon(IconName::Mic)
                .disabled(any_busy && !is_busy)
                .loading(is_busy)
                .label(if is_busy {
                    t!("timeline.transcript.transcribing").into_owned()
                } else {
                    t!("timeline.transcript.transcribe_action").into_owned()
                })
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.transcribe_asset_with_speech_analyzer(aid.clone(), cx);
                })),
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn cancelled_transcription_does_not_persist_media_map() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "viva-transcript-cancel-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("create temp workspace");

        let mut map = MediaMap::default();
        map.assets.insert(
            "a1".to_string(),
            MediaAssetEntry {
                asset_id: "a1".to_string(),
                display_name: "clip.wav".to_string(),
                media_path: "media/clip.wav".to_string(),
                duration_sec: 3.0,
                width: None,
                height: None,
                words: Vec::new(),
                analyzed_spans: Vec::new(),
                issued_receipts: HashSet::new(),
            },
        );

        let cancel = AtomicBool::new(true);
        let res =
            transcribe_asset_audio_into_media_map_cancellable(&root, &mut map, "a1", Some(&cancel))
                .expect("cancelled transcription should return Ok((0, 0))");
        assert_eq!(res, (0, 0));
        assert!(
            !root.join(".viva").join("media-map.json").exists(),
            "cancelled transcription must never write .viva/media-map.json"
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
