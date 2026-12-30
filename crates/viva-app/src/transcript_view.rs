//! Transcript Speech Cut Tab & Word-Level Excision Helpers.

use anyhow::{Result, bail};
use gpui::{Context, MouseButton, MouseDownEvent, SharedString, div, prelude::*, rgb};
use std::collections::HashSet;
use std::path::Path;
use viva_acp::save_media_map;
use viva_apple_sys::{extract_audio_to_wav, speech_transcribe_audio_file};
use viva_coreai::{CoreAiExecutionRequest, CoreAiRuntime, MediaAssetEntry, MediaMap};
use viva_render::resolve_media_path;
use viva_timeline::{
    SpeechEditReport, TimelineDocument, TranscriptWord, apply_speech_word_deletions,
    slice_clip_curves_for_subspan,
};

use crate::browser_view::{allocate_unique_clip_id, sanitize_slug};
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
pub fn transcribe_asset_audio_to_media_map(
    workspace_root: &Path,
    media_map: &mut MediaMap,
    asset_id: &str,
) -> Result<(usize, usize)> {
    let asset = media_map
        .assets
        .get(asset_id)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("未在素材图谱中找到素材 '{asset_id}'"))?;

    let resolved = resolve_media_path(&asset.media_path, Some(workspace_root))
        .ok_or_else(|| anyhow::anyhow!("无法解析素材路径: {}", asset.media_path))?;
    if !resolved.is_file() {
        bail!(
            "本地音视频文件不存在 ({})，请先在素材库导入真实文件后再转写",
            resolved.display()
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
        let cache_dir = workspace_root.join(".viva").join("asr-cache");
        std::fs::create_dir_all(&cache_dir)?;
        let out_wav = cache_dir.join(format!("{}.wav", sanitize_slug(asset_id)));
        extract_audio_to_wav(&resolved, &out_wav, 16_000.0, 1)?;
        out_wav
    };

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
            self.status_banner = format!("未找到口播字幕句段 {obs_id}");
            cx.notify();
            return;
        };
        if !outcome.changed {
            self.status_banner = "该句段未与主画面轨 V1 重叠（或 V1 已锁定），未执行剔除".into();
            cx.notify();
            return;
        }
        let _ = save_media_map(&self.workspace.root, &self.media_map);
        self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
        self.commit_doc(&format!(
            "口播粗剪剔除 {obs_id} (分割 {} / 裁切 {} / 移除 {} · 主轨磁吸对齐)",
            outcome.split_clips, outcome.trimmed_clips, outcome.removed_clips
        ));
        cx.notify();
    }

    pub(crate) fn excise_transcript_word(
        &mut self,
        asset_id: &str,
        word_id: &str,
        cx: &mut Context<Self>,
    ) {
        self.stop_playback();
        self.sync_current_revision_media_map_snapshot();
        let Some(report) = excise_speech_words(
            &mut self.doc,
            &mut self.media_map,
            asset_id,
            &[word_id.to_string()],
            0.04,
        ) else {
            self.status_banner = format!("未找到逐词时间戳 {asset_id}#{word_id}");
            cx.notify();
            return;
        };
        if report.affected_clip_ids.is_empty() {
            self.status_banner = format!("词 {word_id} 未命中当前时间线片段（或轨道已锁定）");
            cx.notify();
            return;
        }
        let _ = save_media_map(&self.workspace.root, &self.media_map);
        self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
        self.commit_doc(&format!(
            "逐词口播粗剪剔除 {word_id} (联动音画对 {} · 重对齐锚点 {})",
            report.new_link_groups.len(),
            report.updated_anchors_count
        ));
        cx.notify();
    }

    pub(crate) fn transcribe_asset_with_speech_analyzer(
        &mut self,
        asset_id: String,
        cx: &mut Context<Self>,
    ) {
        if self.transcribing_asset_id.is_some() {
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

        self.transcribing_asset_id = Some(asset_id.clone());
        self.status_banner =
            format!("正在使用 Apple SpeechAnalyzer + SenseVoice 转写 {asset_name} ...");
        cx.notify();

        let workspace_root = self.workspace.root.clone();
        let mut working_map = self.media_map.clone();
        let target_id = asset_id.clone();

        cx.spawn(async move |this, cx| {
            let outcome = cx
                .background_executor()
                .spawn(async move {
                    let counts = transcribe_asset_audio_to_media_map(
                        &workspace_root,
                        &mut working_map,
                        &target_id,
                    )?;
                    Ok::<(MediaMap, usize, usize), anyhow::Error>((
                        working_map,
                        counts.0,
                        counts.1,
                    ))
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.transcribing_asset_id = None;
                match outcome {
                    Ok((updated_map, words, segments)) => {
                        view.media_map = updated_map;
                        view.sync_current_revision_media_map_snapshot();
                        let msg = format!(
                            "原生语音转写完成 [{asset_name}]：{segments} 句段 · {words} 逐词时间戳已持久化至 .viva/media-map.json"
                        );
                        view.status_banner = msg.clone();
                        view.chat.push_system(msg);
                    }
                    Err(e) => {
                        let msg = format!("语音转写失败 [{asset_name}]: {e}");
                        view.status_banner = msg.clone();
                        view.chat.push_system(msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn render_transcript_tab(&self, cx: &mut Context<Self>) -> gpui::Div {
        let mut panel = div().flex().flex_col().gap_2().p_3().child(
            div()
                .text_xs()
                .text_color(rgb(0x7DD3FC))
                .child("口播文字粗剪 · 一键原生语音转写 / 点击句子跳转 / ✂ 逐句或逐词联动剔除"),
        );

        // Audio/Video assets with one-click SpeechAnalyzer + SenseVoice transcription
        let av_assets: Vec<_> = self
            .media_map
            .assets
            .values()
            .filter(|a| is_audio_or_video_asset(a))
            .collect();
        if !av_assets.is_empty() {
            let mut asr_box = div().flex().flex_col().gap_1p5();
            for asset in av_assets {
                let aid = asset.asset_id.clone();
                let is_busy = self.transcribing_asset_id.as_deref() == Some(aid.as_str());
                asr_box = asr_box.child(
                    div()
                        .p_2()
                        .rounded_md()
                        .bg(rgb(0x111827))
                        .border_1()
                        .border_color(rgb(0x1E293B))
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div().flex().items_center().justify_between().gap_1().child(
                                div().text_xs().text_color(rgb(0xE2E8F0)).child(
                                    SharedString::from(format!(
                                        "{} ({:.1}s · {} 词)",
                                        asset.display_name,
                                        asset.duration_sec,
                                        asset.words.len()
                                    )),
                                ),
                            ),
                        )
                        .child(
                            div()
                                .id(SharedString::from(format!("asr-run-{aid}")))
                                .px_2()
                                .py_1()
                                .rounded_sm()
                                .cursor_pointer()
                                .bg(rgb(if is_busy { 0x334155 } else { 0x0369A1 }))
                                .hover(|s| s.bg(rgb(0x0284C7)))
                                .text_xs()
                                .text_color(rgb(0xFFFFFF))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                        this.transcribe_asset_with_speech_analyzer(aid.clone(), cx);
                                        cx.stop_propagation();
                                    }),
                                )
                                .child(if is_busy {
                                    "⏳ 正在转写 (SpeechAnalyzer)..."
                                } else {
                                    "🎙 原生语音转写 (SpeechAnalyzer)"
                                }),
                        ),
                );
            }
            panel = panel.child(asr_box);
        }

        let transcript_obs: Vec<_> = self
            .media_map
            .observations
            .iter()
            .filter(|o| o.analysis_key == "speech.transcript")
            .collect();

        if transcript_obs.is_empty() {
            panel = panel.child(
                div()
                    .p_3()
                    .rounded_md()
                    .bg(rgb(0x131926))
                    .border_1()
                    .border_color(rgb(0x1E293B))
                    .text_xs()
                    .text_color(rgb(0x64748B))
                    .child("暂无剩余口播句段（可点击上方 🎙 原生语音转写识别导入的音视频素材）"),
            );
        } else {
            for obs in transcript_obs {
                let jump_t = obs.start_sec;
                let oid = obs.id.clone();
                let active = self.playhead_sec >= obs.start_sec && self.playhead_sec <= obs.end_sec;
                let speaker = obs.speaker.as_deref().unwrap_or("Speaker");

                panel = panel.child(
                    div()
                        .id(SharedString::from(format!("tr-obs-{}", obs.id)))
                        .p_2p5()
                        .rounded_md()
                        .cursor_pointer()
                        .bg(rgb(if active { 0x172554 } else { 0x121826 }))
                        .hover(|s| s.bg(rgb(0x1B263B)))
                        .border_1()
                        .border_color(rgb(if active { 0x38BDF8 } else { 0x1E293B }))
                        .flex()
                        .flex_col()
                        .gap_1p5()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                this.stop_playback();
                                this.playhead_sec = jump_t.clamp(0.0, this.doc.duration);
                                this.refresh_preview();
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap_1()
                                .child(div().text_xs().text_color(rgb(0x38BDF8)).child(
                                    SharedString::from(format!(
                                        "{speaker} · {:.2}s – {:.2}s",
                                        obs.start_sec, obs.end_sec
                                    )),
                                ))
                                .child(
                                    div()
                                        .id(SharedString::from(format!("excise-{oid}")))
                                        .px_2()
                                        .py_0p5()
                                        .rounded_sm()
                                        .cursor_pointer()
                                        .bg(rgb(0x7F1D1D))
                                        .hover(|s| s.bg(rgb(0x991B1B)))
                                        .text_xs()
                                        .text_color(rgb(0xFEE2E2))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                                this.excise_transcript_line(&oid, cx);
                                                cx.stop_propagation();
                                            }),
                                        )
                                        .child("✂ 剔除此句"),
                                ),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(0xF1F5F9))
                                .child(SharedString::from(obs.text.clone())),
                        ),
                );
            }
        }

        // Word-level timestamp anchors from MediaMap assets (click to seek, × to excise via apply_speech_word_deletions)
        let mut words_section = div().flex().flex_wrap().gap_1();
        let mut word_total = 0_usize;
        for asset in self.media_map.assets.values() {
            for w in &asset.words {
                word_total += 1;
                let wt = w.start_sec;
                let asset_id_for_del = asset.asset_id.clone();
                let word_id_for_del = w.word_id.clone();
                let wid = format!("word-chip-{}-{}", asset.asset_id, w.word_id);
                let del_id = format!("word-del-{}-{}", asset.asset_id, w.word_id);
                let is_word_active =
                    self.playhead_sec >= w.start_sec && self.playhead_sec <= w.end_sec;
                words_section = words_section.child(
                    div()
                        .id(SharedString::from(wid))
                        .px_2()
                        .py_0p5()
                        .rounded_sm()
                        .cursor_pointer()
                        .flex()
                        .items_center()
                        .gap_1()
                        .bg(rgb(if is_word_active { 0x0284C7 } else { 0x161E2E }))
                        .hover(|s| s.bg(rgb(0x1E3A5F)))
                        .border_1()
                        .border_color(rgb(0x1E293B))
                        .text_xs()
                        .text_color(rgb(if is_word_active { 0xFFFFFF } else { 0xCBD5E1 }))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                this.stop_playback();
                                this.playhead_sec = wt.clamp(0.0, this.doc.duration);
                                this.refresh_preview();
                                cx.notify();
                            }),
                        )
                        .child(SharedString::from(format!(
                            "{} ({:.1}s)",
                            w.text, w.start_sec
                        )))
                        .child(
                            div()
                                .id(SharedString::from(del_id))
                                .px_1()
                                .rounded_sm()
                                .bg(rgb(0x7F1D1D))
                                .hover(|s| s.bg(rgb(0xB91C1C)))
                                .text_color(rgb(0xFEE2E2))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                        this.excise_transcript_word(
                                            &asset_id_for_del,
                                            &word_id_for_del,
                                            cx,
                                        );
                                        cx.stop_propagation();
                                    }),
                                )
                                .child("×"),
                        ),
                );
            }
        }

        if word_total > 0 {
            panel = panel
                .child(
                    div()
                        .mt_2()
                        .text_xs()
                        .text_color(rgb(0x94A3B8))
                        .child(format!(
                            "逐词锚点 WordTimestamp ({word_total} 词 · 点击跳转 / × 逐词剪除)"
                        )),
                )
                .child(words_section);
        }

        panel
    }
}
