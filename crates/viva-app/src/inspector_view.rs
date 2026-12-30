//! Left Browser (328 Effects, 46 CoreAI Models, Media Map + Native Local Import, Transcript Speech Cut)
//! & Right Clip Inspector (Interactive Parameter Controls for Every EffectInstance).

use anyhow::{Context as _, Result, bail};
use gpui::{
    Bounds, ClipboardItem, Context, CursorStyle, ElementInputHandler, EntityInputHandler,
    KeyDownEvent, MouseButton, MouseDownEvent, Pixels, SharedString, TextAlign, TextRun,
    UnderlineStyle, Window, canvas, div, fill, point, prelude::*, px, rgb, rgba, size,
};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use viva_acp::save_media_map;
use viva_apple_sys::{extract_audio_to_wav, probe_media_file, speech_transcribe_audio_file};
use viva_coreai::{
    CoreAiCapability, CoreAiExecutionRequest, CoreAiModelCatalog, CoreAiModelSpec, CoreAiRuntime,
    MediaAssetEntry, MediaMap, global_model_catalog,
};
use viva_effects::{EffectManifest, EffectParamKind, global_catalog};
use viva_render::resolve_media_path;
use viva_timeline::{
    Clip, ClipKind, SpeechEditReport, TimelineDocument, TranscriptWord,
    apply_speech_word_deletions, slice_clip_curves_for_subspan,
};

use crate::chat_composer::{
    effect_search_backspace, effect_search_clamp_char_boundary, effect_search_clear,
    effect_search_delete_forward, effect_search_index_for_mouse_position, effect_search_move_left,
    effect_search_move_right,
};
use crate::workbench::{
    CoreAiGroupFilter, EffectFilter, LeftTab, VivaWorkbench, action_btn, tab_btn,
};

#[derive(Debug, Clone)]
pub struct ParamSliderDragState {
    pub clip_id: String,
    pub fx_idx: usize,
    pub param_name: String,
    pub min: f64,
    pub max: f64,
    pub is_int: bool,
    pub bounds: Bounds<Pixels>,
}

/// Maps a mouse window-space X coordinate across `[bar_left_x, bar_left_x + bar_width]` into a
/// clamped `Float` or `Int` JSON parameter value inside `[min, max]`.
pub fn slider_x_to_param_value(
    mouse_x: f32,
    bar_left_x: f32,
    bar_width: f32,
    min: f64,
    max: f64,
    is_int: bool,
) -> serde_json::Value {
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    let ratio = ((mouse_x - bar_left_x) / bar_width.max(1.0)).clamp(0.0, 1.0) as f64;
    let raw = lo + ratio * (hi - lo);
    if is_int {
        serde_json::json!(raw.round().clamp(lo, hi) as i64)
    } else {
        let rounded = (raw * 1000.0).round() / 1000.0;
        serde_json::json!(rounded.clamp(lo, hi))
    }
}

/// Returns `true` when an effect manifest matches both the selected category filter and the
/// search query (matching ID, display name, description, or category label; whitespace splits AND
/// tokens, `|` splits OR alternatives inside a token).
pub fn effect_matches_search(manifest: &EffectManifest, filter: EffectFilter, query: &str) -> bool {
    if !filter.matches(manifest.category) {
        return false;
    }
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return true;
    }
    let haystack = format!(
        "{} {} {} {}",
        manifest.id,
        manifest.name,
        manifest.summary,
        manifest.category.display_zh()
    )
    .to_lowercase();

    trimmed.split_whitespace().all(|token| {
        token
            .split('|')
            .filter(|alt| !alt.is_empty())
            .any(|alt| haystack.contains(&alt.to_lowercase()))
    })
}

fn coreai_capability_label(cap: CoreAiCapability) -> &'static str {
    match cap {
        CoreAiCapability::Transcribe => "🎙 语音转写 (ASR)",
        CoreAiCapability::WordAlignment => "⏱ 逐词强制对齐",
        CoreAiCapability::VoiceActivity => "🔊 语音活动检测 (VAD)",
        CoreAiCapability::SpeakerDiarization => "👥 说话人分离",
        CoreAiCapability::SpeechSynthesis => "🗣 神经语音合成 (TTS)",
        CoreAiCapability::VoiceCloning => "🧬 音色克隆",
        CoreAiCapability::AudioUnderstanding => "👂 声音事件识别",
        CoreAiCapability::MusicTagging => "🎼 音乐曲风标签",
        CoreAiCapability::BeatTracking => "🥁 音乐节拍卡点",
        CoreAiCapability::SpeechDenoise => "🔇 人声降噪隔离",
        CoreAiCapability::VocalSeparation => "🎚 人声伴奏分离",
        CoreAiCapability::VisualDecision => "🎬 镜头高光筛选",
        CoreAiCapability::VisualDescription => "📝 画面语义描述 (VLM)",
        CoreAiCapability::ImageTextEmbedding => "🔎 图文向量检索",
        CoreAiCapability::Ocr => "🔤 画面 OCR 取字",
        CoreAiCapability::FaceDetection => "🙂 人脸关键点检测",
        CoreAiCapability::FaceRecognition => "🎯 人物聚类跟随",
        CoreAiCapability::Matting => "✂️ 前景人像抠像",
        CoreAiCapability::SuperResolution => "✨ MetalFX 4× 超分",
        CoreAiCapability::NativeSystemRuntime => "⚙️ macOS 原生系统引擎",
    }
}

pub struct CoreAiCapabilityGroup<'a> {
    pub label: &'static str,
    pub models: Vec<(&'a CoreAiModelSpec, usize)>,
}

/// Groups CoreAI models cleanly by capability, optionally collapsing legacy ONNX/MLX/Python
/// compatibility aliases that share the same `(capability, display_name)`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn group_coreai_models_by_capability(
    all_models: &[CoreAiModelSpec],
    group_filter: CoreAiGroupFilter,
    show_legacy_aliases: bool,
) -> Vec<CoreAiCapabilityGroup<'_>> {
    let mut order: Vec<CoreAiCapability> = Vec::new();
    let mut buckets: Vec<Vec<(&CoreAiModelSpec, usize)>> = Vec::new();

    for spec in all_models {
        if !group_filter.matches(spec.capability) {
            continue;
        }
        let grp_idx = if let Some(pos) = order.iter().position(|c| *c == spec.capability) {
            pos
        } else {
            order.push(spec.capability);
            buckets.push(Vec::new());
            order.len() - 1
        };

        if !show_legacy_aliases
            && let Some(existing) = buckets[grp_idx]
                .iter_mut()
                .find(|(m, _)| m.display_name == spec.display_name)
        {
            existing.1 += 1;
            continue;
        }
        buckets[grp_idx].push((spec, 0));
    }

    order
        .into_iter()
        .zip(buckets)
        .map(|(cap, models)| CoreAiCapabilityGroup {
            label: coreai_capability_label(cap),
            models,
        })
        .collect()
}

/// Builds the grouped CoreAI operator cards for `LeftTab::CoreAi46` (Issue #48):
/// - When `show_legacy_aliases == false` (default): filters strictly to `!spec.is_legacy_alias`
///   (`catalog.primary_operators()`, exactly **10** canonical native macOS operators).
/// - When `show_legacy_aliases == true`: includes both the 10 primary operators and all legacy
///   compatibility model aliases from `catalog.all()`.
pub fn group_coreai_panel_operators<'a>(
    catalog: &'a CoreAiModelCatalog,
    group_filter: CoreAiGroupFilter,
    show_legacy_aliases: bool,
) -> Vec<CoreAiCapabilityGroup<'a>> {
    let mut order: Vec<CoreAiCapability> = Vec::new();
    let mut buckets: Vec<Vec<(&'a CoreAiModelSpec, usize)>> = Vec::new();
    let mut primary_ids: HashSet<&'a str> = HashSet::new();
    let mut seen_ids: HashSet<&'a str> = HashSet::new();

    for spec in catalog
        .primary_operators()
        .iter()
        .filter(|spec| !spec.is_legacy_alias)
    {
        primary_ids.insert(spec.id.as_str());
        if !group_filter.matches(spec.capability) || !seen_ids.insert(spec.id.as_str()) {
            continue;
        }
        let grp_idx = if let Some(pos) = order.iter().position(|c| *c == spec.capability) {
            pos
        } else {
            order.push(spec.capability);
            buckets.push(Vec::new());
            order.len() - 1
        };
        let alias_count = if show_legacy_aliases {
            0
        } else {
            catalog
                .all()
                .iter()
                .filter(|legacy| legacy.canonical_operator_id.as_deref() == Some(spec.id.as_str()))
                .count()
        };
        buckets[grp_idx].push((spec, alias_count));
    }

    if show_legacy_aliases {
        for spec in catalog.all() {
            if primary_ids.contains(spec.id.as_str())
                || !group_filter.matches(spec.capability)
                || !seen_ids.insert(spec.id.as_str())
            {
                continue;
            }
            let grp_idx = if let Some(pos) = order.iter().position(|c| *c == spec.capability) {
                pos
            } else {
                order.push(spec.capability);
                buckets.push(Vec::new());
                order.len() - 1
            };
            buckets[grp_idx].push((spec, 0));
        }
    }

    order
        .into_iter()
        .zip(buckets)
        .map(|(cap, models)| CoreAiCapabilityGroup {
            label: coreai_capability_label(cap),
            models,
        })
        .collect()
}

pub const STUDIO_COLOR_PALETTE: &[&str] = &[
    "#FFFFFF", "#38BDF8", "#F59E0B", "#EF4444", "#10B981", "#A855F7", "#F43F5E", "#0F172A",
];

const MIN_RETAINED_SLICE_SEC: f64 = 0.05;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExcisionOutcome {
    pub removed_clips: usize,
    pub split_clips: usize,
    pub trimmed_clips: usize,
    pub changed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedAssetInfo {
    pub asset_id: String,
    pub clip_id: String,
    pub display_name: String,
    pub media_kind: &'static str,
}

/// Produces the canonical default JSON value for an `EffectParamKind`.
pub fn default_param_value(kind: &EffectParamKind) -> serde_json::Value {
    match kind {
        EffectParamKind::Float { default, .. } => serde_json::json!(default),
        EffectParamKind::Int { default, .. } => serde_json::json!(default),
        EffectParamKind::Bool { default } => serde_json::json!(default),
        EffectParamKind::ColorHex { default } => serde_json::json!(default),
        EffectParamKind::Enum { default, .. } => serde_json::json!(default),
        EffectParamKind::String { default } => serde_json::json!(default),
    }
}

/// Computes a clean step size for floating-point parameters based on their `[min, max]` range.
pub fn float_step_for_range(min: f64, max: f64) -> f64 {
    let span = (max - min).abs();
    if span <= 1e-9 {
        0.0
    } else if span <= 1.0 {
        0.05
    } else if span <= 5.0 {
        0.1
    } else if span <= 20.0 {
        0.5
    } else if span <= 100.0 {
        5.0
    } else if span <= 360.0 {
        15.0
    } else {
        (span / 20.0).round().max(1.0)
    }
}

/// Steps and clamps an effect parameter value strictly within the bounds defined by `EffectParamKind`.
pub fn clamp_and_step_param(
    kind: &EffectParamKind,
    current: Option<&serde_json::Value>,
    delta_steps: i32,
) -> serde_json::Value {
    match kind {
        EffectParamKind::Float { min, max, default } => {
            let (lo, hi) = if min <= max {
                (*min, *max)
            } else {
                (*max, *min)
            };
            let base = current.and_then(|v| v.as_f64()).unwrap_or(*default);
            let step = float_step_for_range(lo, hi);
            let stepped = (base + step * delta_steps as f64).clamp(lo, hi);
            let rounded = (stepped * 10_000.0).round() / 10_000.0;
            serde_json::json!(rounded.clamp(lo, hi))
        }
        EffectParamKind::Int { min, max, default } => {
            let (lo, hi) = if min <= max {
                (*min, *max)
            } else {
                (*max, *min)
            };
            let base = current
                .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
                .unwrap_or(*default);
            let span = (hi - lo).max(0);
            let step = if span <= 20 {
                1
            } else if span <= 100 {
                5
            } else {
                (span / 20).max(1)
            };
            let stepped = base
                .saturating_add(step.saturating_mul(delta_steps as i64))
                .clamp(lo, hi);
            serde_json::json!(stepped)
        }
        EffectParamKind::Bool { default } => {
            let base = current.and_then(|v| v.as_bool()).unwrap_or(*default);
            let next = if delta_steps % 2 != 0 { !base } else { base };
            serde_json::json!(next)
        }
        EffectParamKind::Enum { options, default } => {
            if options.is_empty() {
                return serde_json::json!(default);
            }
            let base = current.and_then(|v| v.as_str()).unwrap_or(default.as_str());
            let cur_idx = options.iter().position(|opt| opt == base).unwrap_or(0) as isize;
            let len = options.len() as isize;
            let next_idx = (cur_idx + delta_steps as isize).rem_euclid(len) as usize;
            serde_json::json!(options[next_idx])
        }
        EffectParamKind::ColorHex { default } => {
            let base = current.and_then(|v| v.as_str()).unwrap_or(default.as_str());
            let mut palette: Vec<String> = Vec::with_capacity(STUDIO_COLOR_PALETTE.len() + 1);
            if !STUDIO_COLOR_PALETTE
                .iter()
                .any(|c| c.eq_ignore_ascii_case(default))
            {
                palette.push(default.clone());
            }
            for &hex in STUDIO_COLOR_PALETTE {
                palette.push(hex.to_string());
            }
            let cur_idx = palette
                .iter()
                .position(|c| c.eq_ignore_ascii_case(base))
                .unwrap_or(0) as isize;
            let next_idx =
                (cur_idx + delta_steps as isize).rem_euclid(palette.len() as isize) as usize;
            serde_json::json!(palette[next_idx])
        }
        EffectParamKind::String { default } => {
            let base = current.and_then(|v| v.as_str()).unwrap_or(default.as_str());
            serde_json::json!(base)
        }
    }
}

/// Parses `#RRGGBB` (or `RRGGBB`) hex strings into a 24-bit `0xRRGGBB` integer for GPUI `rgb()`.
pub fn parse_hex_color_rgb(hex: &str) -> u32 {
    let trimmed = hex.trim().trim_start_matches('#');
    if trimmed.len() >= 6 {
        u32::from_str_radix(&trimmed[..6], 16).unwrap_or(0x38BDF8)
    } else {
        0x38BDF8
    }
}

fn allocate_unique_clip_id(used_ids: &mut HashSet<String>, base_id: &str, suffix: &str) -> String {
    let candidate = format!("{base_id}-{suffix}");
    if used_ids.insert(candidate.clone()) {
        return candidate;
    }
    let mut n = 2_usize;
    loop {
        let next = format!("{base_id}-{suffix}{n}");
        if used_ids.insert(next.clone()) {
            return next;
        }
        n += 1;
    }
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

/// Opens the native macOS file picker via `osascript` without any extra crate dependencies.
pub fn pick_local_media_via_osascript() -> Result<Option<PathBuf>> {
    let script = r#"POSIX path of (choose file with prompt "选择要导入到 Viva 时间线的本地素材 (.png/.jpg/.mp4/.mov/.wav)" of type {"public.image", "public.movie", "public.audio"})"#;
    let output = std::process::Command::new("osascript")
        .arg("-e")
        .arg(script)
        .output()
        .context("Failed to execute macOS osascript file picker")?;
    if !output.status.success() {
        // Exit code 1 with error -128 indicates user pressed Cancel
        return Ok(None);
    }
    let chosen = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if chosen.is_empty() {
        Ok(None)
    } else {
        Ok(Some(PathBuf::from(chosen)))
    }
}

fn sanitize_slug(raw: &str) -> String {
    let slug: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "media".to_string()
    } else {
        trimmed.chars().take(28).collect()
    }
}

/// Imports a real local media file (`.png/.jpg/.webp/.mp4/.mov/.wav/...`) into the project workspace's
/// `media/` directory, registers it in `MediaMap`, and appends a corresponding `Clip` onto the timeline.
pub fn import_local_media_file(
    workspace_root: &Path,
    doc: &mut TimelineDocument,
    media_map: &mut MediaMap,
    source_path: &Path,
) -> Result<ImportedAssetInfo> {
    if !source_path.is_file() {
        bail!("本地素材文件不存在: {}", source_path.display());
    }

    let file_name = source_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("imported-media")
        .to_string();
    let ext = source_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let media_dir = workspace_root.join("media");
    std::fs::create_dir_all(&media_dir)?;

    let mut dest_name = file_name.clone();
    let mut dest_path = media_dir.join(&dest_name);
    if dest_path.exists() && dest_path != source_path {
        let stem = source_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("media");
        let mut idx = 2_usize;
        loop {
            dest_name = if ext.is_empty() {
                format!("{stem}-{idx}")
            } else {
                format!("{stem}-{idx}.{ext}")
            };
            dest_path = media_dir.join(&dest_name);
            if !dest_path.exists() {
                break;
            }
            idx += 1;
        }
    }

    let project_src = if dest_path == source_path || std::fs::copy(source_path, &dest_path).is_ok()
    {
        format!("@project/media/{dest_name}")
    } else {
        source_path.to_string_lossy().to_string()
    };

    let (media_kind, default_dur, dims) = match ext.as_str() {
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tiff" | "tif" | "heic" => {
            let dims = image::image_dimensions(source_path).ok();
            ("image", 4.0_f64, dims.or(Some((1920, 1080))))
        }
        "wav" | "mp3" | "m4a" | "aac" | "flac" | "aiff" | "aif" | "ogg" => {
            let dur = probe_media_file(source_path)
                .ok()
                .map(|p| p.duration_sec)
                .filter(|d| d.is_finite() && *d > 0.05)
                .unwrap_or(6.0);
            ("audio", dur, None)
        }
        _ => {
            if let Ok(probed) = probe_media_file(source_path) {
                let dur = if probed.duration_sec.is_finite() && probed.duration_sec > 0.05 {
                    probed.duration_sec
                } else {
                    5.0
                };
                if probed.has_audio && !probed.has_video {
                    ("audio", dur, None)
                } else {
                    let dims = if probed.width > 0 && probed.height > 0 {
                        Some((probed.width, probed.height))
                    } else {
                        Some((1920, 1080))
                    };
                    ("video", dur, dims)
                }
            } else {
                ("video", 5.0_f64, Some((1920, 1080)))
            }
        }
    };

    let slug = sanitize_slug(
        source_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("asset"),
    );

    let mut asset_id = format!("local-{slug}");
    let mut suffix = 2_usize;
    while media_map.assets.contains_key(&asset_id) {
        asset_id = format!("local-{slug}-{suffix}");
        suffix += 1;
    }

    media_map.assets.insert(
        asset_id.clone(),
        MediaAssetEntry {
            asset_id: asset_id.clone(),
            display_name: file_name.clone(),
            media_path: project_src.clone(),
            duration_sec: default_dur,
            width: dims.map(|(w, _)| w),
            height: dims.map(|(_, h)| h),
            words: vec![],
            analyzed_spans: vec![],
            issued_receipts: HashSet::new(),
        },
    );

    let clip_id = append_media_clip_to_doc(
        doc,
        &slug,
        &file_name,
        &project_src,
        media_kind,
        default_dur,
    )?;

    let _ = save_media_map(workspace_root, media_map);

    Ok(ImportedAssetInfo {
        asset_id,
        clip_id,
        display_name: file_name,
        media_kind,
    })
}

fn append_media_clip_to_doc(
    doc: &mut TimelineDocument,
    slug: &str,
    display_name: &str,
    src: &str,
    media_kind: &str,
    duration: f64,
) -> Result<String> {
    let mut used_ids: HashSet<String> = doc
        .tracks
        .iter()
        .flat_map(|t| t.clips.iter().map(|c| c.id.clone()))
        .collect();
    let clip_id = allocate_unique_clip_id(&mut used_ids, "clip", slug);

    let target_track_idx = if media_kind == "audio" {
        doc.tracks
            .iter()
            .position(|t| t.id == "bgm-1" && !t.locked)
            .or_else(|| doc.tracks.iter().rposition(|t| !t.locked))
    } else {
        let main_id = doc
            .main_magnet_track_id
            .clone()
            .unwrap_or_else(|| "video-1".to_string());
        doc.tracks
            .iter()
            .position(|t| t.id == main_id && !t.locked)
            .or_else(|| doc.tracks.iter().position(|t| !t.locked))
    }
    .context("所有轨道均已锁定，请先解锁至少一条轨道后再导入素材")?;

    let start = doc.tracks[target_track_idx]
        .clips
        .iter()
        .map(|c| c.end())
        .fold(0.0_f64, f64::max);

    let kind = match media_kind {
        "image" => ClipKind::Image {
            src: src.to_string(),
        },
        "audio" => ClipKind::Audio {
            src: src.to_string(),
            media_start: 0.0,
        },
        _ => ClipKind::Video {
            src: src.to_string(),
            media_start: 0.0,
            muted: false,
        },
    };

    doc.tracks[target_track_idx].clips.push(Clip {
        id: clip_id.clone(),
        label: Some(display_name.to_string()),
        start,
        duration,
        playback_rate: if media_kind == "image" {
            None
        } else {
            Some(1.0)
        },
        volume: if media_kind == "image" {
            None
        } else {
            Some(1.0)
        },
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
        kind,
    });

    if doc.main_magnet_track_id.as_deref() == Some(doc.tracks[target_track_idx].id.as_str()) {
        doc.apply_main_track_magnet();
    } else {
        doc.recompute_duration();
    }

    Ok(clip_id)
}

impl VivaWorkbench {
    pub(crate) fn step_effect_param(
        &mut self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        delta_steps: i32,
        cx: &mut Context<Self>,
    ) {
        let mut updated_desc = None;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法修改特效参数", track.name);
                    cx.notify();
                    return;
                }
                if let Some(fx) = clip.effects.get_mut(fx_idx)
                    && let Some(manifest) = global_catalog().get(&fx.effect_type)
                    && let Some(spec) = manifest.params.iter().find(|p| p.name == param_name)
                {
                    let next_val =
                        clamp_and_step_param(&spec.kind, fx.params.get(param_name), delta_steps);
                    fx.params.insert(param_name.to_string(), next_val.clone());
                    updated_desc = Some(format!(
                        "调整 {} 的 {} = {}",
                        manifest.name, spec.label, next_val
                    ));
                }
                break;
            }
        }
        if let Some(msg) = updated_desc {
            self.commit_doc_coalesced(&msg, clip_id, param_name);
            cx.notify();
        }
    }

    pub(crate) fn set_effect_param_value(
        &mut self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        value: serde_json::Value,
        cx: &mut Context<Self>,
    ) {
        self.set_effect_param_value_inner(clip_id, fx_idx, param_name, value, false, cx);
    }

    pub(crate) fn set_effect_param_value_coalesced(
        &mut self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        value: serde_json::Value,
        cx: &mut Context<Self>,
    ) {
        self.set_effect_param_value_inner(clip_id, fx_idx, param_name, value, true, cx);
    }

    fn set_effect_param_value_inner(
        &mut self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        value: serde_json::Value,
        coalesce: bool,
        cx: &mut Context<Self>,
    ) {
        let mut updated_desc = None;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法修改特效参数", track.name);
                    cx.notify();
                    return;
                }
                if let Some(fx) = clip.effects.get_mut(fx_idx) {
                    if fx.params.get(param_name) == Some(&value) {
                        return;
                    }
                    fx.params.insert(param_name.to_string(), value.clone());
                    updated_desc = Some(format!(
                        "设置 {} 参数 {} = {}",
                        fx.effect_type, param_name, value
                    ));
                }
                break;
            }
        }
        if let Some(msg) = updated_desc {
            if coalesce {
                self.commit_doc_coalesced(&msg, clip_id, param_name);
            } else {
                self.commit_doc(&msg);
            }
            cx.notify();
        }
    }

    pub(crate) fn set_clip_volume_coalesced(
        &mut self,
        clip_id: &str,
        volume: f64,
        hot_restart_now: bool,
        cx: &mut Context<Self>,
    ) {
        let clamped = ((volume.clamp(0.0, 2.0)) * 100.0).round() / 100.0;
        let mut changed = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法调整音量", track.name);
                    cx.notify();
                    return;
                }
                let prev = clip.volume.unwrap_or(1.0);
                if (prev - clamped).abs() < 1e-4 {
                    return;
                }
                clip.volume = Some(clamped);
                changed = true;
                break;
            }
        }
        if changed {
            self.commit_doc_coalesced(
                &format!("调整片段 {clip_id} 音量 = {:.0}%", clamped * 100.0),
                clip_id,
                "__clip_volume__",
            );
            if hot_restart_now && self.is_playing {
                self.hot_restart_playback_audio(cx);
            }
            cx.notify();
        }
    }

    pub(crate) fn step_clip_volume(&mut self, clip_id: &str, delta: f64, cx: &mut Context<Self>) {
        let current = self
            .doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == clip_id)
            .and_then(|c| c.volume)
            .unwrap_or(1.0);
        self.set_clip_volume_coalesced(clip_id, current + delta, true, cx);
    }

    pub(crate) fn handle_effect_search_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let ks = &event.keystroke;
        let mods = ks.modifiers;
        let key = ks.key.as_str();
        let composing = self.effect_search_marked_range.is_some();

        // Escape blurs search back to NLE shortcuts only when not composing CJK IME preedit
        if key == "escape" && !composing {
            window.focus(&self.focus_handle, cx);
            cx.stop_propagation();
            cx.notify();
            return;
        }

        // Cmd+V paste via EntityInputHandler
        if mods.platform && key == "v" {
            if let Some(item) = cx.read_from_clipboard()
                && let Some(text) = item.text()
            {
                self.replace_text_in_range(None, &text, window, cx);
            }
            cx.stop_propagation();
            return;
        }

        // Cmd+C copy full search query
        if mods.platform && key == "c" {
            if !self.effect_search_query.is_empty() {
                cx.write_to_clipboard(ClipboardItem::new_string(self.effect_search_query.clone()));
            }
            cx.stop_propagation();
            return;
        }

        // Cmd+X cut full search query
        if mods.platform && key == "x" {
            if !self.effect_search_query.is_empty() {
                cx.write_to_clipboard(ClipboardItem::new_string(self.effect_search_query.clone()));
                effect_search_clear(
                    &mut self.effect_search_query,
                    &mut self.effect_search_cursor,
                    &mut self.effect_search_marked_range,
                );
                window.notify_text_input_changed(&self.effect_search_focus_handle);
                cx.notify();
            }
            cx.stop_propagation();
            return;
        }

        // Cmd+Backspace clears the search query
        if mods.platform && key == "backspace" {
            effect_search_clear(
                &mut self.effect_search_query,
                &mut self.effect_search_cursor,
                &mut self.effect_search_marked_range,
            );
            window.notify_text_input_changed(&self.effect_search_focus_handle);
            cx.stop_propagation();
            cx.notify();
            return;
        }

        // Cmd+Left / Cmd+Right jump to start/end when not composing
        if mods.platform && key == "left" && !composing {
            self.effect_search_cursor = 0;
            window.notify_text_selection_changed(&self.effect_search_focus_handle);
            cx.stop_propagation();
            cx.notify();
            return;
        }
        if mods.platform && key == "right" && !composing {
            self.effect_search_cursor = self.effect_search_query.len();
            window.notify_text_selection_changed(&self.effect_search_focus_handle);
            cx.stop_propagation();
            cx.notify();
            return;
        }

        // Navigation & deletion keys ONLY when no IME composition is active
        if !composing && !mods.platform && !mods.control && !mods.alt {
            match key {
                "backspace" => {
                    effect_search_backspace(
                        &mut self.effect_search_query,
                        &mut self.effect_search_cursor,
                        &mut self.effect_search_marked_range,
                    );
                    window.notify_text_input_changed(&self.effect_search_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }
                "delete" => {
                    effect_search_delete_forward(
                        &mut self.effect_search_query,
                        &mut self.effect_search_cursor,
                        &mut self.effect_search_marked_range,
                    );
                    window.notify_text_input_changed(&self.effect_search_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }
                "left" => {
                    effect_search_move_left(
                        &self.effect_search_query,
                        &mut self.effect_search_cursor,
                    );
                    window.notify_text_selection_changed(&self.effect_search_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }
                "right" => {
                    effect_search_move_right(
                        &self.effect_search_query,
                        &mut self.effect_search_cursor,
                    );
                    window.notify_text_selection_changed(&self.effect_search_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }
                "home" => {
                    self.effect_search_cursor = 0;
                    window.notify_text_selection_changed(&self.effect_search_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }
                "end" => {
                    self.effect_search_cursor = self.effect_search_query.len();
                    window.notify_text_selection_changed(&self.effect_search_focus_handle);
                    cx.stop_propagation();
                    cx.notify();
                }
                "enter" => {
                    cx.stop_propagation();
                }
                _ => {}
            }
        }

        // Deliberately do NOT insert `ks.key_char` or call `cx.stop_propagation()` for printable
        // or IME keys: `handle_stage_key_down` ignores keys while `effect_search_focus_handle` is
        // focused, so GPUI routes keystrokes through macOS `NSTextInputClient` ->
        // `EntityInputHandler` with native Chinese IME and zero ASCII double-insertion.
    }

    pub(crate) fn toggle_effect_enabled(
        &mut self,
        clip_id: &str,
        fx_idx: usize,
        cx: &mut Context<Self>,
    ) {
        let mut updated_desc = None;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法切换特效", track.name);
                    cx.notify();
                    return;
                }
                if let Some(fx) = clip.effects.get_mut(fx_idx) {
                    fx.enabled = !fx.enabled;
                    updated_desc = Some(format!(
                        "{}特效 {}",
                        if fx.enabled { "启用" } else { "禁用" },
                        fx.effect_type
                    ));
                }
                break;
            }
        }
        if let Some(msg) = updated_desc {
            self.commit_doc(&msg);
            cx.notify();
        }
    }

    pub(crate) fn remove_effect(&mut self, clip_id: &str, fx_idx: usize, cx: &mut Context<Self>) {
        let mut removed_type = None;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法移除特效", track.name);
                    cx.notify();
                    return;
                }
                if fx_idx < clip.effects.len() {
                    let removed = clip.effects.remove(fx_idx);
                    removed_type = Some(removed.effect_type);
                }
                break;
            }
        }
        if let Some(fx_type) = removed_type {
            self.commit_doc(&format!("从 {clip_id} 移除特效 {fx_type}"));
            cx.notify();
        }
    }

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

    pub(crate) fn trigger_local_media_import(&mut self, cx: &mut Context<Self>) {
        self.status_banner = "正在打开 macOS 本地素材选择器...".into();
        cx.notify();

        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move { pick_local_media_via_osascript() })
                .await;

            let _ = this.update(cx, |view, cx| match picked {
                Ok(Some(path)) => {
                    match import_local_media_file(
                        &view.workspace.root,
                        &mut view.doc,
                        &mut view.media_map,
                        &path,
                    ) {
                        Ok(info) => {
                            view.selected_clip_id = Some(info.clip_id.clone());
                            if let Some(clip) = view
                                .doc
                                .tracks
                                .iter()
                                .flat_map(|t| t.clips.iter())
                                .find(|c| c.id == info.clip_id)
                            {
                                view.playhead_sec = (clip.start + 0.2).min(view.doc.duration);
                            }
                            view.chat.push_system(format!(
                                "已导入本地素材 {} ({}) -> 片段 {}",
                                info.display_name, info.media_kind, info.clip_id
                            ));
                            view.commit_doc(&format!(
                                "导入本地素材 {} ({})",
                                info.display_name, info.media_kind
                            ));
                            view.refresh_missing_waveforms(cx);
                        }
                        Err(e) => {
                            view.status_banner = format!("导入本地素材失败: {e}");
                        }
                    }
                    cx.notify();
                }
                Ok(None) => {
                    view.status_banner = "已取消导入本地素材".into();
                    cx.notify();
                }
                Err(e) => {
                    view.status_banner = format!("打开系统文件选择器失败: {e}");
                    cx.notify();
                }
            });
        })
        .detach();
    }

    pub(crate) fn append_existing_asset_to_timeline(
        &mut self,
        asset_id: &str,
        cx: &mut Context<Self>,
    ) {
        let Some(asset) = self.media_map.assets.get(asset_id).cloned() else {
            return;
        };
        let ext = Path::new(&asset.media_path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let media_kind = match ext.as_str() {
            "png" | "jpg" | "jpeg" | "webp" => "image",
            "wav" | "mp3" | "m4a" | "aac" | "flac" => "audio",
            _ => "video",
        };
        let slug = sanitize_slug(&asset.asset_id);
        let dur = asset.duration_sec.clamp(1.0, 6.0);
        match append_media_clip_to_doc(
            &mut self.doc,
            &slug,
            &asset.display_name,
            &asset.media_path,
            media_kind,
            dur,
        ) {
            Ok(clip_id) => {
                self.selected_clip_id = Some(clip_id.clone());
                self.commit_doc(&format!(
                    "追加素材 {} 为片段 {}",
                    asset.display_name, clip_id
                ));
                self.refresh_missing_waveforms(cx);
            }
            Err(e) => {
                self.status_banner = format!("追加素材失败: {e}");
            }
        }
        cx.notify();
    }

    pub(crate) fn render_left_browser(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let effects_cat = global_catalog();
        let models_cat = global_model_catalog();

        let body = match self.left_tab {
            LeftTab::Assets => {
                let mut list = div().flex().flex_col().gap_2().p_3().child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(0x94A3B8))
                                .child(format!("工程素材库 ({} 项)", self.media_map.assets.len())),
                        )
                        .child(action_btn(
                            "btn-import-local-media",
                            "＋ 导入本地素材",
                            0x0284C7,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.trigger_local_media_import(cx);
                            }),
                        )),
                );

                for asset in self.media_map.assets.values() {
                    let span_count = asset.analyzed_spans.len();
                    let word_count = asset.words.len();
                    let aid = asset.asset_id.clone();
                    list = list.child(
                        div()
                            .p_2p5()
                            .rounded_md()
                            .bg(rgb(0x131926))
                            .border_1()
                            .border_color(rgb(0x1E293B))
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_color(rgb(0xF1F5F9))
                                            .text_xs()
                                            .child(SharedString::from(asset.display_name.clone())),
                                    )
                                    .child(
                                        div()
                                            .id(SharedString::from(format!("asset-add-{aid}")))
                                            .px_1p5()
                                            .py_0p5()
                                            .rounded_sm()
                                            .cursor_pointer()
                                            .bg(rgb(0x1E293B))
                                            .hover(|s| s.bg(rgb(0x0284C7)))
                                            .text_xs()
                                            .text_color(rgb(0x7DD3FC))
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(
                                                    move |this, _: &MouseDownEvent, _, cx| {
                                                        this.append_existing_asset_to_timeline(
                                                            &aid, cx,
                                                        );
                                                    },
                                                ),
                                            )
                                            .child("+ 上轨"),
                                    ),
                            )
                            .child(div().text_xs().text_color(rgb(0x94A3B8)).child(format!(
                                "{:.1}s · {}×{} · 逐词锚点 {} 个 · 已分析图层 {}",
                                asset.duration_sec,
                                asset.width.unwrap_or(1920),
                                asset.height.unwrap_or(1080),
                                word_count,
                                span_count
                            ))),
                    );
                }
                list
            }
            LeftTab::Transcript => {
                let mut panel = div().flex().flex_col().gap_2().p_3().child(
                    div().text_xs().text_color(rgb(0x7DD3FC)).child(
                        "口播文字粗剪 · 一键原生语音转写 / 点击句子跳转 / ✂ 逐句或逐词联动剔除",
                    ),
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
                                .child(div().flex().items_center().justify_between().gap_1().child(
                                    div().text_xs().text_color(rgb(0xE2E8F0)).child(
                                        SharedString::from(format!(
                                            "{} ({:.1}s · {} 词)",
                                            asset.display_name,
                                            asset.duration_sec,
                                            asset.words.len()
                                        )),
                                    ),
                                ))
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
                                                this.transcribe_asset_with_speech_analyzer(
                                                    aid.clone(),
                                                    cx,
                                                );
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
                            .child(
                                "暂无剩余口播句段（可点击上方 🎙 原生语音转写识别导入的音视频素材）",
                            ),
                    );
                } else {
                    for obs in transcript_obs {
                        let jump_t = obs.start_sec;
                        let oid = obs.id.clone();
                        let active =
                            self.playhead_sec >= obs.start_sec && self.playhead_sec <= obs.end_sec;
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
                                                    cx.listener(
                                                        move |this, _: &MouseDownEvent, _, cx| {
                                                            this.excise_transcript_line(&oid, cx);
                                                            cx.stop_propagation();
                                                        },
                                                    ),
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
            LeftTab::Effects328 => {
                let search_focused = self.effect_search_focus_handle.is_focused(window);
                let search_composing = self.effect_search_marked_range.is_some();
                let has_query = !self.effect_search_query.trim().is_empty();
                let search_wb_pre = cx.entity();
                let search_wb_paint = cx.entity();

                let search_canvas = canvas(
                    move |bounds, window, cx| {
                        let view = search_wb_pre.read(cx);
                        let focused = view.effect_search_focus_handle.is_focused(window);
                        let content = view.effect_search_query.clone();
                        let marked_range = view.effect_search_marked_range.clone();
                        let cursor_idx =
                            effect_search_clamp_char_boundary(&content, view.effect_search_cursor);
                        let prev_scroll_x = view.effect_search_last_scroll_x;
                        let style = window.text_style();
                        let font_size = style.font_size.to_pixels(window.rem_size());

                        let is_placeholder = content.is_empty();
                        let (display_text, text_color) = if is_placeholder {
                            let ph = if focused {
                                "输入中英文关键词筛选特效 (支持拼音 IME · Esc 退出)..."
                            } else {
                                "点击搜索 328 特效 (模糊 / blur / lut / glow / eq)..."
                            };
                            (SharedString::from(ph), rgb(0x64748B).into())
                        } else {
                            (SharedString::from(content), rgb(0xF8FAFC).into())
                        };

                        let base_run = TextRun {
                            len: display_text.len(),
                            font: style.font(),
                            color: text_color,
                            background_color: None,
                            underline: None,
                            strikethrough: None,
                        };

                        let runs = if !is_placeholder
                            && let Some(mr) = marked_range
                            && mr.start < mr.end
                            && mr.end <= display_text.len()
                        {
                            vec![
                                TextRun {
                                    len: mr.start,
                                    ..base_run.clone()
                                },
                                TextRun {
                                    len: mr.end - mr.start,
                                    background_color: Some(rgba(0x38BDF824).into()),
                                    underline: Some(UnderlineStyle {
                                        color: Some(rgb(0x38BDF8).into()),
                                        thickness: px(1.5),
                                        wavy: false,
                                    }),
                                    ..base_run.clone()
                                },
                                TextRun {
                                    len: display_text.len() - mr.end,
                                    ..base_run
                                },
                            ]
                            .into_iter()
                            .filter(|r| r.len > 0)
                            .collect()
                        } else {
                            vec![base_run]
                        };

                        let line =
                            window
                                .text_system()
                                .shape_line(display_text, font_size, &runs, None);
                        let cursor_raw_x = if is_placeholder {
                            px(0.0)
                        } else {
                            line.x_for_index(cursor_idx)
                        };
                        let visible_w = (bounds.size.width - px(4.0)).max(px(1.0));
                        let mut scroll_x = if is_placeholder {
                            px(0.0)
                        } else {
                            prev_scroll_x.max(px(0.0))
                        };
                        if !is_placeholder {
                            if cursor_raw_x - scroll_x > visible_w {
                                scroll_x = cursor_raw_x - visible_w;
                            } else if cursor_raw_x < scroll_x {
                                scroll_x = cursor_raw_x;
                            }
                            let max_scroll = (line.width - visible_w).max(px(0.0));
                            scroll_x = scroll_x.clamp(px(0.0), max_scroll);
                        }
                        let caret_x = (cursor_raw_x - scroll_x).clamp(px(0.0), bounds.size.width);
                        let cursor_quad = fill(
                            Bounds::new(
                                point(bounds.left() + caret_x, bounds.top() + px(2.0)),
                                size(px(1.5), (bounds.size.height - px(4.0)).max(px(12.0))),
                            ),
                            rgb(0x38BDF8),
                        );
                        (line, cursor_quad, scroll_x, is_placeholder)
                    },
                    move |bounds, (line, cursor_quad, scroll_x, is_placeholder), window, cx| {
                        let focus_handle =
                            search_wb_paint.read(cx).effect_search_focus_handle.clone();
                        window.handle_input(
                            &focus_handle,
                            ElementInputHandler::new(bounds, search_wb_paint.clone()),
                            cx,
                        );
                        let text_origin = point(bounds.origin.x - scroll_x, bounds.origin.y);
                        let line_height = bounds.size.height.max(window.line_height());
                        let _ = line.paint_background(
                            text_origin,
                            line_height,
                            TextAlign::Left,
                            None,
                            window,
                            cx,
                        );
                        let _ =
                            line.paint(text_origin, line_height, TextAlign::Left, None, window, cx);
                        if focus_handle.is_focused(window) {
                            window.paint_quad(cursor_quad);
                        }
                        search_wb_paint.update(cx, |view, _cx| {
                            view.effect_search_last_bounds = Some(bounds);
                            view.effect_search_last_scroll_x = scroll_x;
                            view.effect_search_last_layout =
                                if is_placeholder { None } else { Some(line) };
                        });
                    },
                )
                .flex_1()
                .h(px(18.0));

                let mut search_bar = div().px_3().pt_2().flex().items_center().gap_1().child(
                    div()
                        .id("fx-search-input")
                        .key_context("EffectSearch")
                        .track_focus(&self.effect_search_focus_handle)
                        .flex_1()
                        .h(px(26.0))
                        .px_2()
                        .overflow_hidden()
                        .rounded_sm()
                        .cursor(CursorStyle::IBeam)
                        .bg(rgb(if search_focused { 0x0B1526 } else { 0x111827 }))
                        .border_1()
                        .border_color(rgb(if search_composing {
                            0xF59E0B
                        } else if search_focused {
                            0x38BDF8
                        } else {
                            0x1E293B
                        }))
                        .flex()
                        .items_center()
                        .gap_1()
                        .text_xs()
                        .line_height(px(18.0))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, event: &MouseDownEvent, window, cx| {
                                window.focus(&this.effect_search_focus_handle, cx);
                                window.request_virtual_keyboard();
                                this.effect_search_cursor = effect_search_index_for_mouse_position(
                                    &this.effect_search_query,
                                    this.effect_search_last_bounds,
                                    this.effect_search_last_layout.as_ref(),
                                    this.effect_search_last_scroll_x,
                                    event.position,
                                );
                                window.notify_text_selection_changed(
                                    &this.effect_search_focus_handle,
                                );
                                cx.stop_propagation();
                                cx.notify();
                            }),
                        )
                        .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                            this.handle_effect_search_key_down(event, window, cx);
                        }))
                        .child(div().text_xs().text_color(rgb(0x64748B)).child("🔍"))
                        .child(search_canvas),
                );
                if has_query {
                    search_bar = search_bar.child(mini_btn(
                        "fx-search-clear".to_string(),
                        "✕",
                        0x334155,
                        cx.listener(|this, _: &MouseDownEvent, window, cx| {
                            effect_search_clear(
                                &mut this.effect_search_query,
                                &mut this.effect_search_cursor,
                                &mut this.effect_search_marked_range,
                            );
                            window.notify_text_input_changed(&this.effect_search_focus_handle);
                            cx.stop_propagation();
                            cx.notify();
                        }),
                    ));
                }

                // Quick search preset pills for 1-click narrowing
                let quick_presets: [(&str, &str); 7] = [
                    ("模糊", "blur"),
                    ("调色/LUT", "lut|color|lumetri"),
                    ("颗粒/发光", "grain|glow"),
                    ("抠像", "key|matte"),
                    ("文字", "text"),
                    ("转场", "dissolve|wipe"),
                    ("音频EQ", "eq|reverb|comp"),
                ];
                let mut preset_bar = div().flex().flex_wrap().gap_1().px_3().pt_1p5();
                for (label, kw) in quick_presets {
                    let active = self.effect_search_query.eq_ignore_ascii_case(kw);
                    let kw_str = kw.to_string();
                    preset_bar = preset_bar.child(
                        div()
                            .id(SharedString::from(format!("fx-preset-{kw}")))
                            .px_1p5()
                            .py_0p5()
                            .rounded_sm()
                            .cursor_pointer()
                            .bg(rgb(if active { 0x0369A1 } else { 0x131A29 }))
                            .border_1()
                            .border_color(rgb(if active { 0x38BDF8 } else { 0x1E293B }))
                            .text_xs()
                            .text_color(rgb(if active { 0xFFFFFF } else { 0x94A3B8 }))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _: &MouseDownEvent, window, cx| {
                                    if this.effect_search_query.eq_ignore_ascii_case(&kw_str) {
                                        effect_search_clear(
                                            &mut this.effect_search_query,
                                            &mut this.effect_search_cursor,
                                            &mut this.effect_search_marked_range,
                                        );
                                    } else {
                                        this.effect_search_query = kw_str.clone();
                                        this.effect_search_cursor = this.effect_search_query.len();
                                        this.effect_search_marked_range = None;
                                    }
                                    window.notify_text_input_changed(
                                        &this.effect_search_focus_handle,
                                    );
                                    cx.stop_propagation();
                                    cx.notify();
                                }),
                            )
                            .child(label),
                    );
                }

                let filters = [
                    EffectFilter::All,
                    EffectFilter::ColorAndOcio,
                    EffectFilter::KeyingAndMatte,
                    EffectFilter::DistortAndBlur,
                    EffectFilter::Sim3DVr,
                    EffectFilter::Transitions,
                    EffectFilter::AudioDsp,
                ];
                let mut filter_bar = div().flex().flex_wrap().gap_1().px_3().pt_1p5();
                for f in filters {
                    let active = self.effect_filter == f;
                    filter_bar = filter_bar.child(
                        div()
                            .id(SharedString::from(format!("fx-filter-{:?}", f)))
                            .px_2()
                            .py_0p5()
                            .rounded_sm()
                            .cursor_pointer()
                            .bg(rgb(if active { 0x0284C7 } else { 0x161E2E }))
                            .text_color(rgb(if active { 0xFFFFFF } else { 0x94A3B8 }))
                            .text_xs()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                    this.effect_filter = f;
                                    cx.notify();
                                }),
                            )
                            .child(f.label()),
                    );
                }

                let filtered: Vec<_> = effects_cat
                    .all()
                    .iter()
                    .filter(|m| {
                        effect_matches_search(m, self.effect_filter, &self.effect_search_query)
                    })
                    .collect();

                let mut rows = div().flex().flex_col().gap_1p5().p_3().child(
                    div().text_xs().text_color(rgb(0x64748B)).child(format!(
                        "匹配 {} / 328 个特效节点（点击直接挂载到选中片段）",
                        filtered.len()
                    )),
                );
                for m in filtered {
                    let fx_id = m.id.clone();
                    rows = rows.child(
                        div()
                            .id(SharedString::from(format!("fx-item-{}", m.id)))
                            .p_2()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(0x121723))
                            .hover(|s| s.bg(rgb(0x1B2436)))
                            .border_1()
                            .border_color(rgb(0x1E293B))
                            .flex()
                            .flex_col()
                            .gap_0p5()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                    this.apply_effect_to_selected(&fx_id, cx);
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_color(rgb(0xE2E8F0))
                                            .text_xs()
                                            .child(SharedString::from(m.name.clone())),
                                    )
                                    .child(
                                        div().text_xs().text_color(rgb(0x38BDF8)).child("+ 挂载"),
                                    ),
                            )
                            .child(div().text_xs().text_color(rgb(0x64748B)).child(
                                SharedString::from(format!(
                                    "{} · {}",
                                    m.id,
                                    m.category.display_zh()
                                )),
                            )),
                    );
                }
                div()
                    .flex()
                    .flex_col()
                    .child(search_bar)
                    .child(preset_bar)
                    .child(filter_bar)
                    .child(rows)
            }
            LeftTab::CoreAi46 => {
                let groups_filters = [
                    CoreAiGroupFilter::All,
                    CoreAiGroupFilter::SpeechAndAsr,
                    CoreAiGroupFilter::AudioAndMusic,
                    CoreAiGroupFilter::VisionAndVlm,
                    CoreAiGroupFilter::FaceMattingSr,
                    CoreAiGroupFilter::NativeRuntime,
                ];
                let mut group_bar = div().flex().flex_wrap().gap_1().px_3().pt_2();
                for gf in groups_filters {
                    let active = self.coreai_group_filter == gf;
                    group_bar = group_bar.child(
                        div()
                            .id(SharedString::from(format!("ai-grp-{:?}", gf)))
                            .px_2()
                            .py_0p5()
                            .rounded_sm()
                            .cursor_pointer()
                            .bg(rgb(if active { 0x0284C7 } else { 0x161E2E }))
                            .text_color(rgb(if active { 0xFFFFFF } else { 0x94A3B8 }))
                            .text_xs()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                    this.coreai_group_filter = gf;
                                    cx.notify();
                                }),
                            )
                            .child(gf.label()),
                    );
                }

                let grouped = group_coreai_panel_operators(
                    models_cat,
                    self.coreai_group_filter,
                    self.show_legacy_coreai_aliases,
                );
                let visible_count: usize = grouped.iter().map(|g| g.models.len()).sum();
                let primary_ids: HashSet<&str> = models_cat
                    .primary_operators()
                    .iter()
                    .filter(|s| !s.is_legacy_alias)
                    .map(|s| s.id.as_str())
                    .collect();
                let extra_legacy_count = models_cat
                    .all()
                    .iter()
                    .filter(|s| !primary_ids.contains(s.id.as_str()))
                    .count();
                let toggle_label = if self.show_legacy_coreai_aliases {
                    "仅显示 10 大原生算子".to_string()
                } else {
                    format!("显示历史兼容别名 ({extra_legacy_count})")
                };

                let mut rows = div().flex().flex_col().gap_2().p_3().child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_1()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .truncate()
                                .text_xs()
                                .text_color(rgb(0x7DD3FC))
                                .child(if self.show_legacy_coreai_aliases {
                                    format!(
                                        "Apple CoreAI / ANE · {} 项 (含历史兼容别名)",
                                        visible_count
                                    )
                                } else {
                                    format!("Apple CoreAI / ANE · {} 大原生算子", visible_count)
                                }),
                        )
                        .child(mini_btn(
                            "btn-coreai-aliases".to_string(),
                            toggle_label,
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.show_legacy_coreai_aliases = !this.show_legacy_coreai_aliases;
                                cx.notify();
                            }),
                        )),
                );

                for group in grouped {
                    rows = rows.child(div().pt_1().text_xs().text_color(rgb(0x94A3B8)).child(
                        SharedString::from(format!("{} ({})", group.label, group.models.len())),
                    ));
                    for (m, alias_count) in group.models {
                        let mid = m.id.clone();
                        let is_running = self.active_coreai_model.as_deref() == Some(m.id.as_str());
                        let mut title_row =
                            div().flex().items_center().justify_between().gap_1().child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .truncate()
                                    .text_xs()
                                    .text_color(rgb(0xF1F5F9))
                                    .child(SharedString::from(m.display_name.clone())),
                            );
                        if is_running {
                            title_row = title_row.child(
                                div()
                                    .flex_shrink_0()
                                    .px_1()
                                    .rounded_sm()
                                    .bg(rgb(0x0284C7))
                                    .text_xs()
                                    .text_color(rgb(0xFFFFFF))
                                    .child("⏳ 运行中"),
                            );
                        } else if m.is_legacy_alias {
                            title_row = title_row.child(
                                div()
                                    .flex_shrink_0()
                                    .px_1()
                                    .rounded_sm()
                                    .bg(rgb(0x334155))
                                    .text_xs()
                                    .text_color(rgb(0xCBD5E1))
                                    .child("历史别名"),
                            );
                        } else if alias_count > 0 {
                            title_row = title_row.child(
                                div()
                                    .flex_shrink_0()
                                    .px_1()
                                    .rounded_sm()
                                    .bg(rgb(0x1E293B))
                                    .text_xs()
                                    .text_color(rgb(0x94A3B8))
                                    .child(SharedString::from(format!("+{alias_count} 别名"))),
                            );
                        }
                        rows = rows.child(
                            div()
                                .id(SharedString::from(format!("model-{}", m.id)))
                                .p_2()
                                .rounded_md()
                                .cursor_pointer()
                                .bg(rgb(if is_running { 0x0F2942 } else { 0x121723 }))
                                .hover(|s| s.bg(rgb(0x1B2436)))
                                .border_1()
                                .border_color(rgb(if is_running { 0x38BDF8 } else { 0x1E293B }))
                                .flex()
                                .flex_col()
                                .gap_0p5()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                        this.run_coreai_demo(mid.clone(), cx);
                                        cx.stop_propagation();
                                    }),
                                )
                                .child(title_row)
                                .child(div().text_xs().text_color(rgb(0x38BDF8)).child(
                                    SharedString::from(format!("{} · {}", m.id, m.apple_framework)),
                                ))
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(0x64748B))
                                        .child(SharedString::from(m.summary_zh.clone())),
                                ),
                        );
                    }
                }
                div().flex().flex_col().child(group_bar).child(rows)
            }
        };

        div()
            .w(px(344.0))
            .h_full()
            .flex()
            .flex_col()
            .bg(rgb(0x0D111A))
            .border_r_1()
            .border_color(rgb(0x1E293B))
            .child(
                div()
                    .h(px(40.0))
                    .px_1p5()
                    .flex()
                    .items_center()
                    .gap_1()
                    .border_b_1()
                    .border_color(rgb(0x1E293B))
                    .child(tab_btn(
                        "tab-fx",
                        "特效(328)",
                        self.left_tab == LeftTab::Effects328,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.left_tab = LeftTab::Effects328;
                            cx.notify();
                        }),
                    ))
                    .child(tab_btn(
                        "tab-ai",
                        "CoreAI",
                        self.left_tab == LeftTab::CoreAi46,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.left_tab = LeftTab::CoreAi46;
                            cx.notify();
                        }),
                    ))
                    .child(tab_btn(
                        "tab-assets",
                        "素材库",
                        self.left_tab == LeftTab::Assets,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.left_tab = LeftTab::Assets;
                            cx.notify();
                        }),
                    ))
                    .child(tab_btn(
                        "tab-transcript",
                        "口播粗剪",
                        self.left_tab == LeftTab::Transcript,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.left_tab = LeftTab::Transcript;
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .id("left-browser-scroll")
                    .flex_1()
                    .overflow_scroll()
                    .child(body),
            )
    }

    pub(crate) fn render_clip_inspector(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let selected_clip = self.selected_clip_id.as_ref().and_then(|id| {
            self.doc
                .tracks
                .iter()
                .flat_map(|t| t.clips.iter())
                .find(|c| &c.id == id)
        });

        let mut content = div().p_3().flex().flex_col().gap_2();

        // Dismissible QA Review Result Card (`self.last_qa`)
        if let Some(ref qa) = self.last_qa {
            let mut qa_card = div()
                .p_2()
                .rounded_md()
                .bg(rgb(if qa.passed { 0x0B1E1B } else { 0x241217 }))
                .border_1()
                .border_color(rgb(if qa.passed { 0x059669 } else { 0xDC2626 }))
                .flex()
                .flex_col()
                .gap_1p5()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_1()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .items_center()
                                .gap_1p5()
                                .child(
                                    div()
                                        .flex_shrink_0()
                                        .px_1p5()
                                        .py_0p5()
                                        .rounded_sm()
                                        .bg(rgb(if qa.passed { 0x065F46 } else { 0x991B1B }))
                                        .text_xs()
                                        .text_color(rgb(if qa.passed {
                                            0xECFDF5
                                        } else {
                                            0xFEE2E2
                                        }))
                                        .child(if qa.passed {
                                            "✓ 质检通过"
                                        } else {
                                            "✗ 存在错误"
                                        }),
                                )
                                .child(
                                    div()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .whitespace_nowrap()
                                        .truncate()
                                        .text_xs()
                                        .text_color(rgb(0xE2E8F0))
                                        .child("成片质检报告"),
                                ),
                        )
                        .child(mini_btn(
                            "btn-qa-dismiss".to_string(),
                            "✕ 收起",
                            0x334155,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.last_qa = None;
                                cx.notify();
                            }),
                        )),
                )
                .child(div().text_xs().text_color(rgb(0xCBD5E1)).child(format!(
                    "抽样 {} 帧 · 平均亮度 {:.1}/255 · 告警 {} 项",
                    qa.frames_sampled,
                    qa.mean_luma,
                    qa.issues.len()
                )));

            if let Some(ref audio) = qa.audio {
                qa_card = qa_card.child(div().text_xs().text_color(rgb(0x7DD3FC)).child(format!(
                    "🔊 {:.1} LUFS · True Peak {:.1} dBFS · 削波 {} 样本",
                    audio.integrated_lufs, audio.true_peak_dbfs, audio.clipping_sample_count
                )));
            }

            if qa.issues.is_empty() {
                qa_card = qa_card.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x6EE7B7))
                        .child("未检测到黑帧、冻结、频闪或音频异常"),
                );
            } else {
                for (iidx, issue) in qa.issues.iter().enumerate() {
                    let jump_t = issue.start_sec;
                    let check_tag = issue.check.clone();
                    let sev_bg = match issue.severity.as_str() {
                        "error" => 0x991B1B,
                        "warning" => 0x92400E,
                        _ => 0x1E293B,
                    };
                    qa_card = qa_card.child(
                        div()
                            .id(SharedString::from(format!("qa-issue-{iidx}")))
                            .p_1p5()
                            .rounded_sm()
                            .cursor_pointer()
                            .bg(rgb(0x111622))
                            .hover(|s| s.bg(rgb(0x1B2436)))
                            .border_1()
                            .border_color(rgb(0x1E293B))
                            .flex()
                            .flex_col()
                            .gap_0p5()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                    this.stop_playback();
                                    this.playhead_sec = jump_t.clamp(0.0, this.doc.duration);
                                    this.status_banner =
                                        format!("跳转至质检告警 [{check_tag}] ({jump_t:.2}s)");
                                    this.refresh_preview();
                                    cx.stop_propagation();
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap_1()
                                    .child(
                                        div()
                                            .px_1()
                                            .rounded_sm()
                                            .bg(rgb(sev_bg))
                                            .text_xs()
                                            .text_color(rgb(0xF8FAFC))
                                            .child(SharedString::from(format!(
                                                "{} · {}",
                                                issue.severity, issue.check
                                            ))),
                                    )
                                    .child(
                                        div()
                                            .flex_shrink_0()
                                            .font_family("Menlo")
                                            .text_xs()
                                            .text_color(rgb(0x38BDF8))
                                            .child(SharedString::from(format!(
                                                "{:.2}s ↗",
                                                issue.start_sec
                                            ))),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0xCBD5E1))
                                    .child(SharedString::from(issue.detail.clone())),
                            ),
                    );
                }
            }

            content = content.child(qa_card);
        }

        if let Some(clip) = selected_clip {
            let clip_id = clip.id.clone();
            content = content
                .child(div().text_xs().text_color(rgb(0x38BDF8)).child(format!(
                    "片段检查器 · {} ({:.2}s – {:.2}s, 时长 {:.2}s)",
                    clip.id,
                    clip.start,
                    clip.end(),
                    clip.duration
                )))
                .child(div().text_xs().text_color(rgb(0xCBD5E1)).child(format!(
                    "已挂载特效 ({}) · 逐词锚点: {}",
                    clip.effects.len(),
                    clip.anchor_start.as_deref().unwrap_or("无")
                )))
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap_1()
                        .child(action_btn(
                            "lut-apple2",
                            "Apple Log 2",
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.set_selected_lut_preset("sdr-apple2", cx);
                            }),
                        ))
                        .child(action_btn(
                            "lut-sony",
                            "Sony S-Log3",
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.set_selected_lut_preset("sdr-sony", cx);
                            }),
                        ))
                        .child(action_btn(
                            "lut-dlog",
                            "DJI D-Log M",
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.set_selected_lut_preset("sdr-dlogm-pocket3", cx);
                            }),
                        ))
                        .child(action_btn(
                            "lut-clog",
                            "Canon C-Log3",
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.set_selected_lut_preset("sdr-clog3", cx);
                            }),
                        )),
                );

            // Live audio volume slider for `<audio>` and `<video>` clips (hot-updates during playback)
            if matches!(clip.kind, ClipKind::Audio { .. } | ClipKind::Video { .. }) {
                let vol = clip.volume.unwrap_or(1.0).clamp(0.0, 2.0);
                let vol_ratio = (vol / 2.0).clamp(0.0, 1.0) as f32;
                let cid_vm = clip_id.clone();
                let cid_vp = clip_id.clone();
                let cid_vr = clip_id.clone();

                content = content.child(
                    div()
                        .p_2()
                        .rounded_md()
                        .bg(rgb(0x131A29))
                        .border_1()
                        .border_color(rgb(0x243047))
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap_2()
                                .text_xs()
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .whitespace_nowrap()
                                        .truncate()
                                        .text_color(rgb(0x94A3B8))
                                        .child("🔊 片段音量"),
                                )
                                .child(
                                    div()
                                        .flex_shrink_0()
                                        .flex()
                                        .items_center()
                                        .gap_1()
                                        .child(div().text_color(rgb(0x38BDF8)).child(
                                            SharedString::from(format!("{:.0}%", vol * 100.0)),
                                        ))
                                        .child(mini_btn(
                                            format!("vol-sub-{clip_id}"),
                                            "-",
                                            0x1E293B,
                                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                                this.step_clip_volume(&cid_vm, -0.1, cx);
                                            }),
                                        ))
                                        .child(mini_btn(
                                            format!("vol-add-{clip_id}"),
                                            "+",
                                            0x1E293B,
                                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                                this.step_clip_volume(&cid_vp, 0.1, cx);
                                            }),
                                        ))
                                        .child(mini_btn(
                                            format!("vol-rst-{clip_id}"),
                                            "↺",
                                            0x161E2E,
                                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                                this.set_clip_volume_coalesced(
                                                    &cid_vr, 1.0, true, cx,
                                                );
                                            }),
                                        )),
                                ),
                        )
                        .child(self.render_draggable_slider(
                            &clip_id,
                            usize::MAX,
                            "__clip_volume__",
                            0.0,
                            2.0,
                            vol_ratio,
                            false,
                            cx,
                        )),
                );
            }

            let catalog = global_catalog();
            for (fx_idx, fx) in clip.effects.iter().enumerate() {
                let manifest = catalog.get(&fx.effect_type);
                let fx_title = manifest
                    .map(|m| m.name.clone())
                    .unwrap_or_else(|| fx.effect_type.clone());
                let cid_toggle = clip_id.clone();
                let cid_remove = clip_id.clone();

                let mut fx_card = div()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(if fx.enabled { 0x131A29 } else { 0x0F131C }))
                    .border_1()
                    .border_color(rgb(if fx.enabled { 0x243047 } else { 0x1E293B }))
                    .flex()
                    .flex_col()
                    .gap_1p5()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_1()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .truncate()
                                    .text_xs()
                                    .text_color(rgb(if fx.enabled { 0xF1F5F9 } else { 0x64748B }))
                                    .child(SharedString::from(fx_title)),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .child(mini_btn(
                                        format!("fx-en-{clip_id}-{fx_idx}"),
                                        if fx.enabled { "开" } else { "关" },
                                        if fx.enabled { 0x065F46 } else { 0x334155 },
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.toggle_effect_enabled(&cid_toggle, fx_idx, cx);
                                        }),
                                    ))
                                    .child(mini_btn(
                                        format!("fx-rm-{clip_id}-{fx_idx}"),
                                        "×",
                                        0x7F1D1D,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.remove_effect(&cid_remove, fx_idx, cx);
                                        }),
                                    )),
                            ),
                    );

                if let Some(m) = manifest {
                    for spec in &m.params {
                        fx_card = fx_card.child(self.render_param_row(
                            &clip_id,
                            fx_idx,
                            &spec.name,
                            &spec.label,
                            &spec.kind,
                            &fx.params,
                            cx,
                        ));
                    }
                } else {
                    for (k, v) in &fx.params {
                        fx_card = fx_card.child(
                            div()
                                .text_xs()
                                .text_color(rgb(0x94A3B8))
                                .child(SharedString::from(format!("{k}: {v}"))),
                        );
                    }
                }

                content = content.child(fx_card);
            }
        } else {
            content =
                content.child(div().text_xs().text_color(rgb(0x64748B)).child(
                    "未选中片段：点击下方时间线任意片段可实时调节所有特效参数与相机 Log LUT",
                ));
        }

        div()
            .id("inspector-scroll")
            .flex_1()
            .min_h(px(200.0))
            .overflow_scroll()
            .border_b_1()
            .border_color(rgb(0x1E293B))
            .child(content)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_param_row(
        &self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        param_label: &str,
        kind: &EffectParamKind,
        params: &BTreeMap<String, serde_json::Value>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let current = params.get(param_name);

        match kind {
            EffectParamKind::Float { min, max, default } => {
                let val = current.and_then(|v| v.as_f64()).unwrap_or(*default);
                let ratio = if (*max - *min).abs() > 1e-6 {
                    ((val - *min) / (*max - *min)).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let cid_m = clip_id.to_string();
                let cid_p = clip_id.to_string();
                let cid_r = clip_id.to_string();
                let pn_m = param_name.to_string();
                let pn_p = param_name.to_string();
                let pn_r = param_name.to_string();
                let def_val = serde_json::json!(default);

                div()
                    .flex()
                    .flex_col()
                    .gap_0p5()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .text_xs()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .truncate()
                                    .text_color(rgb(0x94A3B8))
                                    .child(SharedString::from(param_label.to_string())),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_color(rgb(0x38BDF8))
                                            .child(SharedString::from(format!("{val:.2}"))),
                                    )
                                    .child(mini_btn(
                                        format!("p-sub-{clip_id}-{fx_idx}-{param_name}"),
                                        "-",
                                        0x1E293B,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.step_effect_param(&cid_m, fx_idx, &pn_m, -1, cx);
                                        }),
                                    ))
                                    .child(mini_btn(
                                        format!("p-add-{clip_id}-{fx_idx}-{param_name}"),
                                        "+",
                                        0x1E293B,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.step_effect_param(&cid_p, fx_idx, &pn_p, 1, cx);
                                        }),
                                    ))
                                    .child(mini_btn(
                                        format!("p-rst-{clip_id}-{fx_idx}-{param_name}"),
                                        "↺",
                                        0x161E2E,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.set_effect_param_value(
                                                &cid_r,
                                                fx_idx,
                                                &pn_r,
                                                def_val.clone(),
                                                cx,
                                            );
                                        }),
                                    )),
                            ),
                    )
                    .child(self.render_draggable_slider(
                        clip_id,
                        fx_idx,
                        param_name,
                        *min,
                        *max,
                        ratio as f32,
                        false,
                        cx,
                    ))
            }
            EffectParamKind::Int { min, max, default } => {
                let val = current
                    .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
                    .unwrap_or(*default);
                let ratio = if *max > *min {
                    ((val - *min) as f64 / (*max - *min) as f64).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let cid_m = clip_id.to_string();
                let cid_p = clip_id.to_string();
                let cid_r = clip_id.to_string();
                let pn_m = param_name.to_string();
                let pn_p = param_name.to_string();
                let pn_r = param_name.to_string();
                let def_val = serde_json::json!(default);

                div()
                    .flex()
                    .flex_col()
                    .gap_0p5()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .text_xs()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .truncate()
                                    .text_color(rgb(0x94A3B8))
                                    .child(SharedString::from(param_label.to_string())),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_color(rgb(0x38BDF8))
                                            .child(SharedString::from(format!("{val}"))),
                                    )
                                    .child(mini_btn(
                                        format!("p-isub-{clip_id}-{fx_idx}-{param_name}"),
                                        "-",
                                        0x1E293B,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.step_effect_param(&cid_m, fx_idx, &pn_m, -1, cx);
                                        }),
                                    ))
                                    .child(mini_btn(
                                        format!("p-iadd-{clip_id}-{fx_idx}-{param_name}"),
                                        "+",
                                        0x1E293B,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.step_effect_param(&cid_p, fx_idx, &pn_p, 1, cx);
                                        }),
                                    ))
                                    .child(mini_btn(
                                        format!("p-irst-{clip_id}-{fx_idx}-{param_name}"),
                                        "↺",
                                        0x161E2E,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.set_effect_param_value(
                                                &cid_r,
                                                fx_idx,
                                                &pn_r,
                                                def_val.clone(),
                                                cx,
                                            );
                                        }),
                                    )),
                            ),
                    )
                    .child(self.render_draggable_slider(
                        clip_id,
                        fx_idx,
                        param_name,
                        *min as f64,
                        *max as f64,
                        ratio as f32,
                        true,
                        cx,
                    ))
            }
            EffectParamKind::Bool { default } => {
                let val = current.and_then(|v| v.as_bool()).unwrap_or(*default);
                let cid_t = clip_id.to_string();
                let pn_t = param_name.to_string();

                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .truncate()
                            .text_color(rgb(0x94A3B8))
                            .child(SharedString::from(param_label.to_string())),
                    )
                    .child(mini_btn(
                        format!("p-bool-{clip_id}-{fx_idx}-{param_name}"),
                        if val { "开启 ON" } else { "关闭 OFF" },
                        if val { 0x0284C7 } else { 0x1E293B },
                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                            this.step_effect_param(&cid_t, fx_idx, &pn_t, 1, cx);
                        }),
                    ))
            }
            EffectParamKind::Enum { options, default } => {
                let val = current
                    .and_then(|v| v.as_str())
                    .unwrap_or(default.as_str())
                    .to_string();
                let cid_prev = clip_id.to_string();
                let cid_next = clip_id.to_string();
                let pn_prev = param_name.to_string();
                let pn_next = param_name.to_string();

                let mut row = div().flex().flex_col().gap_1().child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .text_xs()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .truncate()
                                .text_color(rgb(0x94A3B8))
                                .child(SharedString::from(param_label.to_string())),
                        )
                        .child(
                            div()
                                .flex_shrink_0()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child(mini_btn(
                                    format!("p-eprev-{clip_id}-{fx_idx}-{param_name}"),
                                    "<",
                                    0x1E293B,
                                    cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                        this.step_effect_param(&cid_prev, fx_idx, &pn_prev, -1, cx);
                                    }),
                                ))
                                .child(
                                    div()
                                        .max_w(px(120.0))
                                        .overflow_hidden()
                                        .whitespace_nowrap()
                                        .truncate()
                                        .text_color(rgb(0x38BDF8))
                                        .child(SharedString::from(val.clone())),
                                )
                                .child(mini_btn(
                                    format!("p-enext-{clip_id}-{fx_idx}-{param_name}"),
                                    ">",
                                    0x1E293B,
                                    cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                        this.step_effect_param(&cid_next, fx_idx, &pn_next, 1, cx);
                                    }),
                                )),
                        ),
                );

                if options.len() <= 5 {
                    let mut pills = div().flex().flex_wrap().gap_1();
                    for (oidx, opt) in options.iter().enumerate() {
                        let cid_opt = clip_id.to_string();
                        let pn_opt = param_name.to_string();
                        let opt_val = serde_json::json!(opt);
                        let is_active = opt == &val;
                        pills = pills.child(
                            div()
                                .id(SharedString::from(format!(
                                    "p-eopt-{clip_id}-{fx_idx}-{param_name}-{oidx}"
                                )))
                                .px_1p5()
                                .py_0p5()
                                .rounded_sm()
                                .cursor_pointer()
                                .bg(rgb(if is_active { 0x0284C7 } else { 0x161E2E }))
                                .text_xs()
                                .text_color(rgb(if is_active { 0xFFFFFF } else { 0x94A3B8 }))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                        this.set_effect_param_value(
                                            &cid_opt,
                                            fx_idx,
                                            &pn_opt,
                                            opt_val.clone(),
                                            cx,
                                        );
                                        cx.stop_propagation();
                                    }),
                                )
                                .child(SharedString::from(opt.clone())),
                        );
                    }
                    row = row.child(pills);
                }
                row
            }
            EffectParamKind::ColorHex { default } => {
                let val = current
                    .and_then(|v| v.as_str())
                    .unwrap_or(default.as_str())
                    .to_string();
                let swatch_rgb = parse_hex_color_rgb(&val);
                let mut swatches = div().flex().flex_wrap().items_center().gap_1();
                for (sidx, &hex) in STUDIO_COLOR_PALETTE.iter().enumerate() {
                    let cid_c = clip_id.to_string();
                    let pn_c = param_name.to_string();
                    let c_val = serde_json::json!(hex);
                    let is_active = val.eq_ignore_ascii_case(hex);
                    swatches = swatches.child(
                        div()
                            .id(SharedString::from(format!(
                                "p-col-{clip_id}-{fx_idx}-{param_name}-{sidx}"
                            )))
                            .w(px(16.0))
                            .h(px(16.0))
                            .rounded_sm()
                            .cursor_pointer()
                            .bg(rgb(parse_hex_color_rgb(hex)))
                            .border_2()
                            .border_color(rgb(if is_active { 0x38BDF8 } else { 0x1E293B }))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                    this.set_effect_param_value(
                                        &cid_c,
                                        fx_idx,
                                        &pn_c,
                                        c_val.clone(),
                                        cx,
                                    );
                                    cx.stop_propagation();
                                }),
                            ),
                    );
                }

                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .text_xs()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .truncate()
                                    .text_color(rgb(0x94A3B8))
                                    .child(SharedString::from(param_label.to_string())),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .child(
                                        div()
                                            .w(px(12.0))
                                            .h(px(12.0))
                                            .rounded_sm()
                                            .bg(rgb(swatch_rgb))
                                            .border_1()
                                            .border_color(rgb(0x475569)),
                                    )
                                    .child(
                                        div()
                                            .text_color(rgb(0xCBD5E1))
                                            .child(SharedString::from(val)),
                                    ),
                            ),
                    )
                    .child(swatches)
            }
            EffectParamKind::String { default } => {
                let val = current
                    .and_then(|v| v.as_str())
                    .unwrap_or(default.as_str())
                    .to_string();
                let cid_r = clip_id.to_string();
                let pn_r = param_name.to_string();
                let def_val = serde_json::json!(default);

                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .truncate()
                            .text_color(rgb(0x94A3B8))
                            .child(SharedString::from(param_label.to_string())),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(
                                div()
                                    .max_w(px(140.0))
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .truncate()
                                    .text_color(rgb(0xCBD5E1))
                                    .child(SharedString::from(val)),
                            )
                            .child(mini_btn(
                                format!("p-srst-{clip_id}-{fx_idx}-{param_name}"),
                                "↺",
                                0x161E2E,
                                cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                    this.set_effect_param_value(
                                        &cid_r,
                                        fx_idx,
                                        &pn_r,
                                        def_val.clone(),
                                        cx,
                                    );
                                }),
                            )),
                    )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_draggable_slider(
        &self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        min: f64,
        max: f64,
        ratio: f32,
        is_int: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        const SLIDER_W: f32 = 312.0;
        let clamped_ratio = ratio.clamp(0.0, 1.0);
        let fill_w = (clamped_ratio * SLIDER_W).clamp(2.0, SLIDER_W);
        let thumb_left = (clamped_ratio * SLIDER_W - 5.0).clamp(0.0, SLIDER_W - 10.0);

        let slider_key = format!("{clip_id}:{fx_idx}:{param_name}");
        let bounds_map_ref = self.slider_bounds_map.clone();
        let key_for_prepaint = slider_key.clone();
        let key_for_down = slider_key.clone();
        let cid_for_down = clip_id.to_string();
        let pname_for_down = param_name.to_string();

        div()
            .on_children_prepainted(move |bounds_list, _, _| {
                if let Some(first) = bounds_list.first().copied() {
                    bounds_map_ref
                        .lock()
                        .insert(key_for_prepaint.clone(), first);
                }
            })
            .child(
                div()
                    .id(SharedString::from(format!("slider-{slider_key}")))
                    .relative()
                    .w(px(SLIDER_W))
                    .h(px(14.0))
                    .flex()
                    .items_center()
                    .cursor(CursorStyle::ResizeLeftRight)
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                            window.focus(&this.focus_handle, cx);
                            let maybe_bounds =
                                this.slider_bounds_map.lock().get(&key_for_down).copied();
                            if let Some(bounds) = maybe_bounds {
                                let val = slider_x_to_param_value(
                                    f32::from(event.position.x),
                                    f32::from(bounds.origin.x),
                                    f32::from(bounds.size.width),
                                    min,
                                    max,
                                    is_int,
                                );
                                this.active_slider_drag = Some(ParamSliderDragState {
                                    clip_id: cid_for_down.clone(),
                                    fx_idx,
                                    param_name: pname_for_down.clone(),
                                    min,
                                    max,
                                    is_int,
                                    bounds,
                                });
                                if pname_for_down == "__clip_volume__" {
                                    if let Some(vol) = val.as_f64() {
                                        this.set_clip_volume_coalesced(
                                            &cid_for_down,
                                            vol,
                                            true,
                                            cx,
                                        );
                                    }
                                } else {
                                    this.set_effect_param_value_coalesced(
                                        &cid_for_down,
                                        fx_idx,
                                        &pname_for_down,
                                        val,
                                        cx,
                                    );
                                }
                            }
                            cx.stop_propagation();
                        }),
                    )
                    .child(
                        div()
                            .w(px(SLIDER_W))
                            .h(px(5.0))
                            .rounded_sm()
                            .bg(rgb(0x1E293B))
                            .child(div().w(px(fill_w)).h_full().rounded_sm().bg(rgb(0x38BDF8))),
                    )
                    .child(
                        div()
                            .absolute()
                            .left(px(thumb_left))
                            .top(px(2.0))
                            .w(px(10.0))
                            .h(px(10.0))
                            .rounded_full()
                            .bg(rgb(0xE0F2FE))
                            .border_1()
                            .border_color(rgb(0x0284C7)),
                    ),
            )
    }
}

fn mini_btn<F>(
    id: String,
    label: impl Into<SharedString>,
    bg_hex: u32,
    handler: F,
) -> impl IntoElement
where
    F: Fn(&MouseDownEvent, &mut Window, &mut gpui::App) + 'static,
{
    div()
        .id(SharedString::from(id))
        .flex_shrink_0()
        .whitespace_nowrap()
        .px_1p5()
        .py_0p5()
        .rounded_sm()
        .cursor_pointer()
        .bg(rgb(bg_hex))
        .hover(|s| s.opacity(0.85))
        .text_xs()
        .text_color(rgb(0xF8FAFC))
        .on_mouse_down(MouseButton::Left, move |event, window, cx| {
            handler(event, window, cx);
            cx.stop_propagation();
        })
        .child(label.into())
}
