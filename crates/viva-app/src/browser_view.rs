//! Left Browser (328 Effects, 46 CoreAI Models, Media Map + Native Local Import).

use anyhow::{Context as _, Result, bail};
use gpui::{
    Bounds, ClipboardItem, Context, CursorStyle, ElementInputHandler, EntityInputHandler,
    KeyDownEvent, MouseButton, MouseDownEvent, SharedString, TextAlign, TextRun, UnderlineStyle,
    Window, canvas, div, fill, point, prelude::*, px, rgb, rgba, size,
};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use viva_acp::save_media_map;
use viva_apple_sys::probe_media_file;
use viva_coreai::{
    CoreAiCapability, CoreAiModelCatalog, CoreAiModelSpec, MediaAssetEntry, MediaMap,
    global_model_catalog,
};
use viva_effects::{EffectManifest, global_catalog};
use viva_timeline::{Clip, ClipKind, TimelineDocument};

use crate::chat_composer::{
    effect_search_backspace, effect_search_clamp_char_boundary, effect_search_clear,
    effect_search_delete_forward, effect_search_index_for_mouse_position, effect_search_move_left,
    effect_search_move_right,
};
use crate::workbench::{
    CoreAiGroupFilter, EffectFilter, LeftTab, VivaWorkbench, action_btn, tab_btn,
};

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedAssetInfo {
    pub asset_id: String,
    pub clip_id: String,
    pub display_name: String,
    pub media_kind: &'static str,
}

pub(crate) fn allocate_unique_clip_id(
    used_ids: &mut HashSet<String>,
    base_id: &str,
    suffix: &str,
) -> String {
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

pub(crate) fn sanitize_slug(raw: &str) -> String {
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
            LeftTab::Transcript => self.render_transcript_tab(cx),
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
