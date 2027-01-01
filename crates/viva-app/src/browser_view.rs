//! Media library import helpers, effect catalog search, and CoreAI operator grouping.

use anyhow::{Context as _, Result, bail};
use gpui::Context;
use rust_i18n::t;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use viva_acp::save_media_map;
use viva_apple_sys::probe_media_file;
use viva_coreai::{
    CoreAiCapability, CoreAiModelCatalog, CoreAiModelSpec, MediaAssetEntry, MediaMap,
};
use viva_effects::EffectManifest;
use viva_timeline::{Clip, ClipKind, TimelineDocument};

use crate::ui::drawers::CenterSurface;
use crate::ui::drawers::catalog::{format_duration_compact, is_supported_media_file};
use crate::workbench::{CoreAiGroupFilter, EffectFilter, VivaWorkbench};

/// Returns `true` when an effect manifest matches both the selected category filter and the
/// search query (matching ID, display name, description, or category label; whitespace splits AND
/// tokens, `|` splits OR alternatives inside a token).
#[cfg_attr(not(test), allow(dead_code))]
pub fn effect_matches_search(manifest: &EffectManifest, filter: EffectFilter, query: &str) -> bool {
    crate::ui::drawers::catalog::effect_matches_query(manifest, filter, query)
}

fn coreai_capability_label(cap: CoreAiCapability) -> &'static str {
    match cap {
        CoreAiCapability::Transcribe => "Transcribe speech",
        CoreAiCapability::WordAlignment => "Sync words to audio",
        CoreAiCapability::VoiceActivity => "Remove silences",
        CoreAiCapability::SpeakerDiarization => "Identify speakers",
        CoreAiCapability::SpeechSynthesis => "Text to speech",
        CoreAiCapability::VoiceCloning => "Voice cloning",
        CoreAiCapability::AudioUnderstanding => "Detect sound events",
        CoreAiCapability::MusicTagging => "Tag music style",
        CoreAiCapability::BeatTracking => "Detect beats",
        CoreAiCapability::SpeechDenoise => "Clean up voice",
        CoreAiCapability::VocalSeparation => "Separate voice & music",
        CoreAiCapability::VisualDecision => "Find highlights",
        CoreAiCapability::VisualDescription => "Describe scenes",
        CoreAiCapability::ImageTextEmbedding => "Visual search",
        CoreAiCapability::Ocr => "Read text on screen",
        CoreAiCapability::FaceDetection => "Track faces",
        CoreAiCapability::FaceRecognition => "Follow people",
        CoreAiCapability::Matting => "Remove background",
        CoreAiCapability::SuperResolution => "Enhance resolution (4x)",
        CoreAiCapability::NativeSystemRuntime => "Built-in on Mac",
    }
}

pub struct CoreAiCapabilityGroup<'a> {
    #[allow(dead_code)]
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
    let prompt = t!("drawers.assets.picker_prompt")
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let script = format!(
        r#"POSIX path of (choose file with prompt "{prompt}" of type {{"public.image", "public.movie", "public.audio"}})"#
    );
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

/// Opens the native macOS folder picker via `osascript` without any extra crate dependencies.
pub fn pick_folder_via_osascript(prompt: &str) -> Result<Option<PathBuf>> {
    let escaped = prompt.replace('\\', "\\\\").replace('"', "\\\"");
    let script = format!(r#"POSIX path of (choose folder with prompt "{escaped}")"#);
    let output = std::process::Command::new("osascript")
        .arg("-e")
        .arg(script)
        .output()
        .context("Failed to execute macOS osascript folder picker")?;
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
        bail!(
            "{}",
            t!(
                "drawers.assets.import_file_missing",
                path = source_path.display()
            )
        );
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

/// Imports a supported local media file into `<workspace_root>/media/`, probes its duration and
/// resolution via Apple native `AVURLAsset` (`probe_media_file`) / `image`, registers it in
/// `media_map`, and saves `.viva/media-map.json` — **WITHOUT** appending any clip to
/// `TimelineDocument`.
pub fn import_local_media_to_library_only(
    workspace_root: &Path,
    media_map: &mut MediaMap,
    src_path: &Path,
) -> Result<MediaAssetEntry> {
    if !src_path.is_file() {
        bail!(
            "{}",
            t!(
                "drawers.assets.import_file_missing",
                path = src_path.display()
            )
        );
    }
    if !is_supported_media_file(src_path) {
        bail!("{}", t!("drawers.assets.import_unsupported"));
    }

    let file_name = src_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("imported-media")
        .to_string();
    let ext = src_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let media_dir = workspace_root.join("media");
    std::fs::create_dir_all(&media_dir)?;

    let mut dest_name = file_name.clone();
    let mut dest_path = media_dir.join(&dest_name);
    if dest_path.exists() && dest_path != src_path {
        let stem = src_path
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

    let project_src = if dest_path == src_path || std::fs::copy(src_path, &dest_path).is_ok() {
        format!("@project/media/{dest_name}")
    } else {
        src_path.to_string_lossy().to_string()
    };

    let (default_dur, dims) = match ext.as_str() {
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tiff" | "tif" | "heic" => {
            let dims = image::image_dimensions(src_path).ok();
            (4.0_f64, dims.or(Some((1920, 1080))))
        }
        "wav" | "mp3" | "m4a" | "aac" | "flac" | "aiff" | "aif" | "ogg" => {
            let dur = probe_media_file(src_path)
                .ok()
                .map(|p| p.duration_sec)
                .filter(|d| d.is_finite() && *d > 0.05)
                .unwrap_or(6.0);
            (dur, None)
        }
        _ => {
            if let Ok(probed) = probe_media_file(src_path) {
                let dur = if probed.duration_sec.is_finite() && probed.duration_sec > 0.05 {
                    probed.duration_sec
                } else {
                    5.0
                };
                if probed.has_audio && !probed.has_video {
                    (dur, None)
                } else {
                    let dims = if probed.width > 0 && probed.height > 0 {
                        Some((probed.width, probed.height))
                    } else {
                        Some((1920, 1080))
                    };
                    (dur, dims)
                }
            } else {
                (5.0_f64, Some((1920, 1080)))
            }
        }
    };

    let slug = sanitize_slug(
        src_path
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

    let entry = MediaAssetEntry {
        asset_id: asset_id.clone(),
        display_name: file_name,
        media_path: project_src,
        duration_sec: default_dur,
        width: dims.map(|(w, _)| w),
        height: dims.map(|(_, h)| h),
        words: vec![],
        analyzed_spans: vec![],
        issued_receipts: HashSet::new(),
    };
    media_map.assets.insert(asset_id, entry.clone());
    save_media_map(workspace_root, media_map)?;
    Ok(entry)
}

/// Inserts an existing `MediaAssetEntry` onto the appropriate unlocked track at `playhead_sec`,
/// honoring optional Source Monitor `in_sec` (`media_start`) and `out_sec` (`out_sec - in_sec`).
pub fn insert_media_clip_at_time(
    doc: &mut TimelineDocument,
    asset: &MediaAssetEntry,
    playhead_sec: f64,
    in_sec: Option<f64>,
    out_sec: Option<f64>,
) -> Result<String> {
    let ext = Path::new(&asset.media_path)
        .extension()
        .or_else(|| Path::new(&asset.display_name).extension())
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let media_kind = match ext.as_str() {
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tiff" | "tif" | "heic" | "gif" => "image",
        "wav" | "mp3" | "m4a" | "aac" | "flac" | "aiff" | "aif" | "ogg" | "opus" => "audio",
        _ => "video",
    };

    let media_start = in_sec.filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0);
    let fallback_dur = if asset.duration_sec.is_finite() && asset.duration_sec > 0.05 {
        asset.duration_sec
    } else if media_kind == "image" {
        4.0
    } else {
        5.0
    };
    let duration = match out_sec.filter(|v| v.is_finite() && *v > media_start + 0.05) {
        Some(out) => (out - media_start).max(0.1),
        None => {
            if in_sec.is_some() && fallback_dur > media_start + 0.05 {
                (fallback_dur - media_start).max(0.1)
            } else {
                fallback_dur.max(0.1)
            }
        }
    };

    let mut used_ids: HashSet<String> = doc
        .tracks
        .iter()
        .flat_map(|t| t.clips.iter().map(|c| c.id.clone()))
        .collect();
    let slug = sanitize_slug(&asset.asset_id);
    let clip_id = allocate_unique_clip_id(&mut used_ids, "clip", &slug);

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
    .with_context(|| t!("drawers.assets.error_all_tracks_locked").into_owned())?;

    let start = if playhead_sec.is_finite() {
        playhead_sec.max(0.0)
    } else {
        0.0
    };

    let kind = match media_kind {
        "image" => ClipKind::Image {
            src: asset.media_path.clone(),
        },
        "audio" => ClipKind::Audio {
            src: asset.media_path.clone(),
            media_start,
        },
        _ => ClipKind::Video {
            src: asset.media_path.clone(),
            media_start,
            muted: false,
        },
    };

    doc.tracks[target_track_idx].clips.push(Clip {
        id: clip_id.clone(),
        label: Some(asset.display_name.clone()),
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
    .with_context(|| t!("drawers.assets.error_all_tracks_locked").into_owned())?;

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
    /// Imports a single local media file into the project's media library (`MediaMap`) only,
    /// without appending any clip to the active `TimelineDocument`, then refreshes poster
    /// thumbnails.
    pub(crate) fn import_media_to_library_only_path(
        &mut self,
        src_path: &Path,
        cx: &mut Context<Self>,
    ) {
        match import_local_media_to_library_only(
            &self.workspace.root,
            &mut self.media_map,
            src_path,
        ) {
            Ok(entry) => {
                let asset_id = entry.asset_id.clone();
                self.status_banner = t!(
                    "drawers.assets.import_library_success",
                    name = entry.display_name.as_str()
                )
                .into_owned();
                self.sync_current_revision_media_map_snapshot();
                self.refresh_asset_thumbnails(cx);
                self.enqueue_auto_ingest_for_assets(&[asset_id], cx);
            }
            Err(err) => {
                let name = src_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("media");
                self.status_banner =
                    t!("drawers.assets.import_failed", name = name, error = err).into_owned();
            }
        }
        cx.notify();
    }

    /// Opens the native macOS file picker and imports the chosen file into the project's media
    /// library only (without modifying the timeline).
    pub(crate) fn import_local_media_via_dialog_library_only(&mut self, cx: &mut Context<Self>) {
        self.status_banner = t!("drawers.assets.import_opening_picker").into_owned();
        cx.notify();

        cx.spawn(async move |this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move { pick_local_media_via_osascript() })
                .await;

            let _ = this.update(cx, |view, cx| match picked {
                Ok(Some(path)) => {
                    view.import_media_to_library_only_path(&path, cx);
                }
                Ok(None) => {
                    view.status_banner = t!("drawers.assets.import_cancelled").into_owned();
                    cx.notify();
                }
                Err(e) => {
                    view.status_banner =
                        t!("drawers.assets.import_picker_failed", error = e).into_owned();
                    cx.notify();
                }
            });
        })
        .detach();
    }

    /// Inserts `asset_id` at `self.playhead_sec` honoring optional Source Monitor `in_sec`/`out_sec`,
    /// commits a revision, selects the new clip, and returns to `CenterSurface::Composition`.
    pub(crate) fn insert_asset_at_playhead(
        &mut self,
        asset_id: &str,
        in_sec: Option<f64>,
        out_sec: Option<f64>,
        cx: &mut Context<Self>,
    ) {
        let Some(asset) = self.media_map.assets.get(asset_id).cloned() else {
            return;
        };
        let insert_t = self.playhead_sec;
        match insert_media_clip_at_time(&mut self.doc, &asset, insert_t, in_sec, out_sec) {
            Ok(clip_id) => {
                self.selected_clip_id = Some(clip_id.clone());
                if let Some(clip) = self
                    .doc
                    .tracks
                    .iter()
                    .flat_map(|t| t.clips.iter())
                    .find(|c| c.id == clip_id)
                {
                    self.playhead_sec = clip.start.clamp(0.0, self.doc.duration);
                }
                let commit_msg = t!(
                    "drawers.source_monitor.inserted_commit_msg",
                    name = asset.display_name.as_str(),
                    clip_id = clip_id.as_str()
                )
                .into_owned();
                self.commit_doc(&commit_msg);
                let time_label = format_duration_compact(self.playhead_sec);
                self.status_banner = t!(
                    "drawers.source_monitor.inserted_status",
                    name = asset.display_name.as_str(),
                    time = time_label.as_str()
                )
                .into_owned();
                self.drawers_ui.active_center_surface = CenterSurface::Composition;
                self.refresh_preview();
                self.refresh_missing_waveforms(cx);
            }
            Err(e) => {
                self.status_banner = t!("drawers.assets.append_failed", error = e).into_owned();
            }
        }
        cx.notify();
    }

    pub(crate) fn trigger_local_media_import(&mut self, cx: &mut Context<Self>) {
        self.status_banner = t!("drawers.assets.import_opening_picker").into_owned();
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
                            view.chat.push_system(
                                t!(
                                    "drawers.assets.import_imported_clip",
                                    name = info.display_name,
                                    kind = info.media_kind,
                                    clip_id = info.clip_id
                                )
                                .into_owned(),
                            );
                            let commit_msg = t!(
                                "drawers.assets.import_commit_msg",
                                name = info.display_name,
                                kind = info.media_kind
                            )
                            .into_owned();
                            view.commit_doc(&commit_msg);
                            view.refresh_missing_waveforms(cx);
                            view.refresh_asset_thumbnails(cx);
                            view.enqueue_auto_ingest_for_assets(&[info.asset_id], cx);
                        }
                        Err(e) => {
                            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("media");
                            view.status_banner =
                                t!("drawers.assets.import_failed", name = name, error = e)
                                    .into_owned();
                        }
                    }
                    cx.notify();
                }
                Ok(None) => {
                    view.status_banner = t!("drawers.assets.import_cancelled").into_owned();
                    cx.notify();
                }
                Err(e) => {
                    view.status_banner =
                        t!("drawers.assets.import_picker_failed", error = e).into_owned();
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
                let commit_msg = t!(
                    "drawers.assets.append_commit_msg",
                    name = asset.display_name,
                    clip_id = clip_id
                )
                .into_owned();
                self.commit_doc(&commit_msg);
                self.refresh_missing_waveforms(cx);
            }
            Err(e) => {
                self.status_banner = t!("drawers.assets.append_failed", error = e).into_owned();
            }
        }
        cx.notify();
    }
}
