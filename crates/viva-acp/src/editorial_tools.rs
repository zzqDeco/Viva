//! Expanded Flova-parity editorial & workflow MCP tools (21 tools alongside 14 core tools = 35 total)
//! plus cross-process persistence for `.viva/media-map.json` and `.viva/artifacts.json`.

use crate::mcp_server::{McpToolSpec, VivaMcpDispatcher};
use crate::session_pool::resolve_sandboxed_write_path;
use crate::workflow_tools::{
    dispatch_workflow_tool, is_filler_token, load_speech_plan, workflow_tool_specs,
};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};
use viva_apple_sys::probe_media_file;
use viva_coreai::{
    AnalyzedSpan, MediaAssetEntry, MediaMap, MediaMapQuery, MediaObservation, compute_asset_sha256,
    image as viva_image,
};
use viva_effects::{RgbaFrame, global_catalog};
use viva_render::contact_sheet::{PlatformSafeZone, make_contact_sheet_with_root};
use viva_render::{CompositorOptions, RouteCCompositor, compare_frames_tile_diff, save_frame_png};
use viva_timeline::{
    Clip, ClipKind, DiagnosticSeverity, SpeedCurve, SpeedKey, TimelineDocument, Track,
    TranscriptWord, VoiceDuckSpan, WordAnchor, apply_speech_word_deletions,
    slice_clip_curves_for_subspan,
};

/// Persistent metadata entry for a registered Markdown script, storyboard, or editorial artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectArtifactEntry {
    pub artifact_id: String,
    pub kind: String,
    pub title: String,
    pub path: String,
    pub provenance: String,
    pub created_unix: u64,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct ArtifactRegistry {
    artifacts: BTreeMap<String, ProjectArtifactEntry>,
}

/// Path to the persisted Three-Valued Media Map shared across MCP processes.
pub fn media_map_path(project_root: &Path) -> PathBuf {
    project_root.join(".viva").join("media-map.json")
}

/// Path to the persisted editorial artifact registry shared across MCP processes.
pub fn artifacts_registry_path(project_root: &Path) -> PathBuf {
    project_root.join(".viva").join("artifacts.json")
}

/// Loads `.viva/media-map.json` if present, otherwise returns `MediaMap::demo_populated()`.
pub fn load_media_map(project_root: &Path) -> MediaMap {
    let path = media_map_path(project_root);
    if let Ok(bytes) = fs::read(&path)
        && let Ok(map) = serde_json::from_slice::<MediaMap>(&bytes)
    {
        return map;
    }
    MediaMap::demo_populated()
}

/// Persists `MediaMap` atomically to `.viva/media-map.json`.
pub fn save_media_map(project_root: &Path, media_map: &MediaMap) -> Result<PathBuf> {
    let path = media_map_path(project_root);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let data = serde_json::to_vec_pretty(media_map)?;
    fs::write(&tmp, data)?;
    fs::rename(&tmp, &path)?;
    Ok(path)
}

fn load_artifacts(project_root: &Path) -> ArtifactRegistry {
    let path = artifacts_registry_path(project_root);
    if let Ok(bytes) = fs::read(&path)
        && let Ok(reg) = serde_json::from_slice::<ArtifactRegistry>(&bytes)
    {
        return reg;
    }
    ArtifactRegistry::default()
}

fn save_artifacts(project_root: &Path, registry: &ArtifactRegistry) -> Result<PathBuf> {
    let path = artifacts_registry_path(project_root);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(registry)?)?;
    fs::rename(&tmp, &path)?;
    Ok(path)
}

/// Returns the 21 Flova-parity editorial & workflow MCP tool specifications added alongside the core 14 tools (35 total).
pub fn editorial_tool_specs() -> Vec<McpToolSpec> {
    let mut specs = vec![
        McpToolSpec {
            name: "import_local_media",
            description: "Validate an existing local video/audio/image path, probe dimensions and duration, register a MediaAssetEntry in MediaMap (.viva/media-map.json), and return its @project/... or @external/... mediaRef.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "asset_id": { "type": "string" },
                    "display_name": { "type": "string" },
                    "copy_to_project": { "type": "boolean" },
                    "duration_sec": { "type": "number", "minimum": 0.0 }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "list_project_items",
            description: "List project items across asset, sequence, component, and artifact categories with provenance metadata.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "enum": ["all", "asset", "sequence", "component", "artifact"] }
                },
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "get_transcript",
            description: "Return transcript segments and optional word-level timestamps (include_words) for a MediaMap asset.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string" },
                    "include_words": { "type": "boolean" },
                    "start_sec": { "type": "number" },
                    "end_sec": { "type": "number" }
                },
                "required": ["asset_id"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "apply_speech_edit",
            description: "Cut specified word IDs (or a saved plan_id from plan_speech_edit) via canonical viva_timeline::apply_speech_word_deletions preserving paired <video>+<audio> pair-<hex> links and reconciling data-fc-anchor captions, or cut raw time ranges on a dialogue track.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "plan_id": { "type": "string" },
                    "track_id": { "type": "string" },
                    "asset_id": { "type": "string" },
                    "word_ids": { "type": "array", "items": { "type": "string" } },
                    "cut_ranges": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "start_sec": { "type": "number" },
                                "end_sec": { "type": "number" }
                            },
                            "required": ["start_sec", "end_sec"],
                            "additionalProperties": false
                        }
                    },
                    "coordinate_space": { "type": "string", "enum": ["timeline", "source"] },
                    "pad_sec": { "type": "number", "minimum": 0.0 },
                    "apply_magnet": { "type": "boolean" },
                    "commit_message": { "type": "string" }
                },
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "apply_voice_ducking",
            description: "Compute dialogue intervals across speech tracks and write VoiceDuckSpan (data-fc-duck) onto the target BGM <section> track.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "bgm_track_id": { "type": "string" },
                    "speech_track_ids": { "type": "array", "items": { "type": "string" } },
                    "duck_gain": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "duck_db": { "type": "number", "maximum": 0.0 },
                    "pad_before_sec": { "type": "number", "minimum": 0.0 },
                    "pad_after_sec": { "type": "number", "minimum": 0.0 },
                    "merge_gap_sec": { "type": "number", "minimum": 0.0 },
                    "commit_message": { "type": "string" }
                },
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "make_contact_sheet",
            description: "Render a timestamped multi-frame grid PNG with platform safe-zone guides via canonical viva_render::contact_sheet into outputs/contact-sheets/, issue an authentic viewing receipt_id in MediaMap (.viva/media-map.json), and return timestamps, sha256, and receipt_id.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string" },
                    "platform": {
                        "type": "string",
                        "enum": ["douyin", "xiaohongshu", "tiktok", "youtube", "bilibili"]
                    },
                    "columns": { "type": "integer", "minimum": 1, "maximum": 8 },
                    "rows": { "type": "integer", "minimum": 1, "maximum": 8 },
                    "start_sec": { "type": "number", "minimum": 0.0 },
                    "end_sec": { "type": "number", "minimum": 0.0 },
                    "tile_width": { "type": "integer", "minimum": 64, "maximum": 960 },
                    "tile_height": { "type": "integer", "minimum": 36, "maximum": 540 },
                    "output_name": { "type": "string" }
                },
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "record_observations",
            description: "Validate an authentic MediaMap viewing receipt_id before persisting visual.observation, screen.operations, or product.features observation records to .viva/media-map.json.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string" },
                    "receipt_id": { "type": "string" },
                    "analysis_key": { "type": "string" },
                    "start_sec": { "type": "number" },
                    "end_sec": { "type": "number" },
                    "text": { "type": "string" },
                    "speaker": { "type": "string" },
                    "mark_continuous": { "type": "boolean" },
                    "observations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "analysis_key": { "type": "string" },
                                "start_sec": { "type": "number" },
                                "end_sec": { "type": "number" },
                                "text": { "type": "string" },
                                "speaker": { "type": "string" },
                                "receipt_id": { "type": "string" }
                            },
                            "required": ["analysis_key", "start_sec", "end_sec", "text"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["asset_id"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "set_speed_curve",
            description: "Apply or clear a SpeedCurve (keys or reverse) on a <video> clip while strictly validating FC1805 (playback_rate conflict) and FC1807 (audio fade conflict).",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "clip_id": { "type": "string" },
                    "clear": { "type": "boolean" },
                    "reverse": { "type": "boolean" },
                    "keys": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "t": { "type": "number", "minimum": 0.0 },
                                "rate": { "type": "number", "exclusiveMinimum": 0.0 },
                                "ease": { "type": "string" }
                            },
                            "required": ["t", "rate"],
                            "additionalProperties": false
                        }
                    },
                    "clear_conflicting_attrs": { "type": "boolean" },
                    "strict_playback_rate": { "type": "boolean" },
                    "commit_message": { "type": "string" }
                },
                "required": ["clip_id"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "freeze_frame",
            description: "Extract a full-resolution PNG still at time_sec into outputs/freezes/, split the <video> clip at time_sec, insert an <img> freeze clip for duration_sec, and shift downstream clips.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "time_sec": { "type": "number", "minimum": 0.0 },
                    "duration_sec": { "type": "number", "exclusiveMinimum": 0.0 },
                    "clip_id": { "type": "string" },
                    "track_id": { "type": "string" },
                    "freeze_clip_id": { "type": "string" },
                    "commit_message": { "type": "string" }
                },
                "required": ["time_sec"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "restore_revision",
            description: "Restore the active HTML timeline to a saved immutable snapshot by revision_id.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "revision_id": { "type": "string" },
                    "save_restore_snapshot": { "type": "boolean" }
                },
                "required": ["revision_id"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "register_artifact",
            description: "Write or register a Markdown script/storyboard under outputs/scripts/*.md and return its artifact:<id> identifier.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string" },
                    "name": { "type": "string" },
                    "path": { "type": "string" },
                    "title": { "type": "string" },
                    "kind": { "type": "string" },
                    "content": { "type": "string" },
                    "provenance": { "type": "string" }
                },
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "check_determinism",
            description: "Render a clip or active timeline across canonical and shuffled timestamps to verify pixel determinism (FC3006).",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "clip_id": { "type": "string" },
                    "timestamps": { "type": "array", "items": { "type": "number", "minimum": 0.0 } },
                    "sample_count": { "type": "integer", "minimum": 2, "maximum": 16 },
                    "width": { "type": "integer", "minimum": 64, "maximum": 1920 },
                    "height": { "type": "integer", "minimum": 36, "maximum": 1080 },
                    "pixel_tolerance": { "type": "number", "minimum": 0.0 }
                },
                "additionalProperties": false
            }),
        },
    ];
    specs.extend(workflow_tool_specs());
    specs
}

/// Dispatches any of the 21 editorial & workflow MCP tools. Returns `None` if `name` is not handled here.
pub fn dispatch_editorial_tool(
    dispatcher: &mut VivaMcpDispatcher,
    name: &str,
    args: &Value,
) -> Option<Result<Value>> {
    match name {
        "import_local_media" => Some(tool_import_local_media(dispatcher, args)),
        "list_project_items" => Some(tool_list_project_items(dispatcher, args)),
        "get_transcript" => Some(tool_get_transcript(dispatcher, args)),
        "apply_speech_edit" => Some(tool_apply_speech_edit(dispatcher, args)),
        "apply_voice_ducking" => Some(tool_apply_voice_ducking(dispatcher, args)),
        "make_contact_sheet" => Some(tool_make_contact_sheet(dispatcher, args)),
        "record_observations" => Some(tool_record_observations(dispatcher, args)),
        "set_speed_curve" => Some(tool_set_speed_curve(dispatcher, args)),
        "freeze_frame" => Some(tool_freeze_frame(dispatcher, args)),
        "restore_revision" => Some(tool_restore_revision(dispatcher, args)),
        "register_artifact" => Some(tool_register_artifact(dispatcher, args)),
        "check_determinism" => Some(tool_check_determinism(dispatcher, args)),
        _ => dispatch_workflow_tool(dispatcher, name, args),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MediaKind {
    Video,
    Audio,
    Image,
}

impl MediaKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Image => "image",
        }
    }

    pub(crate) fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_ascii_lowercase().as_str() {
            "mp4" | "mov" | "m4v" | "mkv" | "webm" | "avi" | "mts" | "m2ts" | "ts" => {
                Some(Self::Video)
            }
            "wav" | "mp3" | "m4a" | "aac" | "flac" | "ogg" | "aif" | "aiff" | "caf" | "opus" => {
                Some(Self::Audio)
            }
            "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tiff" | "tif" | "heic" | "gif" => {
                Some(Self::Image)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ProbedMedia {
    pub(crate) width: Option<u32>,
    pub(crate) height: Option<u32>,
    pub(crate) duration_sec: f64,
    pub(crate) probe_method: &'static str,
}

/// Resolves `@project/...`, `@external/...`, absolute, or workspace-relative paths to an on-disk `PathBuf`.
pub(crate) fn resolve_media_ref_to_disk_path(project_root: &Path, media_ref: &str) -> PathBuf {
    if let Some(rel) = media_ref.strip_prefix("@project/") {
        project_root.join(rel)
    } else if let Some(ext) = media_ref.strip_prefix("@external/") {
        PathBuf::from(format!("/{ext}"))
    } else {
        let p = Path::new(media_ref);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            project_root.join(p)
        }
    }
}

fn tool_import_local_media(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'path'"))?;
    let input_path = {
        let p = Path::new(raw_path);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            dispatcher.workspace.root.join(p)
        }
    };
    if !input_path.exists() || !input_path.is_file() {
        bail!(
            "Local media file does not exist or is not a regular file: {}",
            input_path.display()
        );
    }

    let ext = input_path
        .extension()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow::anyhow!("Media file has no extension: {}", input_path.display()))?;
    let kind = MediaKind::from_extension(ext).ok_or_else(|| {
        anyhow::anyhow!("Unsupported media file extension '.{ext}' (expected video/audio/image)")
    })?;

    let canonical_root = fs::canonicalize(&dispatcher.workspace.root)
        .unwrap_or_else(|_| dispatcher.workspace.root.clone());
    let mut final_path = fs::canonicalize(&input_path).unwrap_or_else(|_| input_path.clone());

    let copy_to_project = args
        .get("copy_to_project")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if copy_to_project && !final_path.starts_with(&canonical_root) {
        let media_dir = canonical_root.join("media");
        fs::create_dir_all(&media_dir)?;
        let fname = final_path
            .file_name()
            .ok_or_else(|| anyhow::anyhow!("Media path missing filename"))?;
        let dest = media_dir.join(fname);
        fs::copy(&final_path, &dest)
            .with_context(|| format!("Failed to copy media into {}", dest.display()))?;
        final_path = fs::canonicalize(&dest).unwrap_or(dest);
    }

    let media_ref = if let Ok(rel) = final_path.strip_prefix(&canonical_root) {
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        format!("@project/{rel_str}")
    } else {
        let trimmed = final_path
            .to_string_lossy()
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_string();
        format!("@external/{trimmed}")
    };

    let duration_override = args.get("duration_sec").and_then(Value::as_f64);
    let probed = probe_local_media(&final_path, kind, duration_override)?;

    let display_name = args
        .get("display_name")
        .and_then(Value::as_str)
        .map(String::from)
        .unwrap_or_else(|| {
            final_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("media")
                .to_string()
        });

    let asset_id = if let Some(explicit) = args.get("asset_id").and_then(Value::as_str) {
        let clean = explicit.trim();
        if clean.is_empty() {
            bail!("asset_id cannot be empty");
        }
        clean.to_string()
    } else {
        let stem = final_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("asset");
        let base = slugify(stem);
        if dispatcher.media_map.assets.contains_key(&base)
            && dispatcher
                .media_map
                .assets
                .get(&base)
                .map(|a| a.media_path != media_ref)
                .unwrap_or(false)
        {
            format!("{base}-{}", short_hash_hex(&media_ref))
        } else {
            base
        }
    };

    let preserved_words = dispatcher
        .media_map
        .assets
        .get(&asset_id)
        .map(|a| a.words.clone())
        .unwrap_or_default();
    let preserved_spans = dispatcher
        .media_map
        .assets
        .get(&asset_id)
        .map(|a| a.analyzed_spans.clone())
        .unwrap_or_default();
    let preserved_receipts = dispatcher
        .media_map
        .assets
        .get(&asset_id)
        .map(|a| a.issued_receipts.clone())
        .unwrap_or_default();

    let entry = MediaAssetEntry {
        asset_id: asset_id.clone(),
        display_name: display_name.clone(),
        media_path: media_ref.clone(),
        duration_sec: probed.duration_sec,
        width: probed.width,
        height: probed.height,
        words: preserved_words,
        analyzed_spans: preserved_spans,
        issued_receipts: preserved_receipts,
    };
    dispatcher.media_map.assets.insert(asset_id.clone(), entry);
    let persisted = save_media_map(&dispatcher.workspace.root, &dispatcher.media_map)?;

    Ok(json!({
        "ok": true,
        "asset_id": asset_id,
        "media_ref": media_ref,
        "media_kind": kind.as_str(),
        "display_name": display_name,
        "resolved_path": final_path,
        "width": probed.width,
        "height": probed.height,
        "duration_sec": probed.duration_sec,
        "probe_method": probed.probe_method,
        "persisted_to": persisted
    }))
}

pub(crate) fn probe_local_media(
    path: &Path,
    kind: MediaKind,
    duration_override: Option<f64>,
) -> Result<ProbedMedia> {
    if kind == MediaKind::Image {
        let (w, h) = viva_image::image_dimensions(path)
            .with_context(|| format!("Failed to probe image dimensions of {}", path.display()))?;
        return Ok(ProbedMedia {
            width: Some(w),
            height: Some(h),
            duration_sec: duration_override.unwrap_or(0.0).max(0.0),
            probe_method: "image_header",
        });
    }

    // Primary path: canonical Apple AVFoundation `AVURLAsset` native probe via `viva-apple-sys`.
    if let Ok(info) = probe_media_file(path) {
        let valid_dur = info.duration_sec.is_finite() && info.duration_sec > 0.0;
        match kind {
            MediaKind::Video => {
                let has_dims = info.width > 0 && info.height > 0;
                if (info.has_video || has_dims) && (valid_dur || duration_override.is_some()) {
                    return Ok(ProbedMedia {
                        width: has_dims.then_some(info.width),
                        height: has_dims.then_some(info.height),
                        duration_sec: round3(duration_override.unwrap_or(info.duration_sec)),
                        probe_method: "avurlasset_native",
                    });
                }
            }
            MediaKind::Audio => {
                if (info.has_audio || valid_dur) && (valid_dur || duration_override.is_some()) {
                    return Ok(ProbedMedia {
                        width: None,
                        height: None,
                        duration_sec: round3(duration_override.unwrap_or(info.duration_sec)),
                        probe_method: "avurlasset_native",
                    });
                }
            }
            MediaKind::Image => {}
        }
    }

    if let Some(probed) = try_ffprobe(path, kind) {
        return Ok(ProbedMedia {
            width: probed.width,
            height: probed.height,
            duration_sec: duration_override.unwrap_or(probed.duration_sec),
            probe_method: "ffprobe",
        });
    }

    if kind == MediaKind::Audio
        && let Some(dur) = parse_wav_duration(path)
    {
        return Ok(ProbedMedia {
            width: None,
            height: None,
            duration_sec: duration_override.unwrap_or(dur),
            probe_method: "wav_header",
        });
    }

    if kind == MediaKind::Video
        && let Some((w, h, dur)) = parse_mp4_atoms(path)
    {
        return Ok(ProbedMedia {
            width: w,
            height: h,
            duration_sec: duration_override.unwrap_or(dur),
            probe_method: "mp4_atoms",
        });
    }

    if let Some(probed) = try_macos_mdls(path, kind) {
        return Ok(ProbedMedia {
            width: probed.width,
            height: probed.height,
            duration_sec: duration_override.unwrap_or(probed.duration_sec),
            probe_method: "mdls",
        });
    }

    let bytes = fs::metadata(path)?.len();
    let est_duration =
        duration_override.unwrap_or_else(|| ((bytes as f64) / 128_000.0).clamp(1.0, 3600.0));
    Ok(ProbedMedia {
        width: (kind == MediaKind::Video).then_some(1920),
        height: (kind == MediaKind::Video).then_some(1080),
        duration_sec: round3(est_duration),
        probe_method: "metadata_fallback",
    })
}

fn try_ffprobe(path: &Path, kind: MediaKind) -> Option<ProbedMedia> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let val: Value = serde_json::from_slice(&out.stdout).ok()?;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut stream_dur: Option<f64> = None;

    if let Some(streams) = val.get("streams").and_then(Value::as_array) {
        for s in streams {
            let codec_type = s.get("codec_type").and_then(Value::as_str).unwrap_or("");
            if codec_type == "video" && width.is_none() {
                width = s.get("width").and_then(Value::as_u64).map(|v| v as u32);
                height = s.get("height").and_then(Value::as_u64).map(|v| v as u32);
            }
            if stream_dur.is_none() {
                stream_dur = s
                    .get("duration")
                    .and_then(Value::as_str)
                    .and_then(|d| d.parse::<f64>().ok())
                    .filter(|d| d.is_finite() && *d >= 0.0);
            }
        }
    }

    let fmt_dur = val
        .pointer("/format/duration")
        .and_then(Value::as_str)
        .and_then(|d| d.parse::<f64>().ok())
        .filter(|d| d.is_finite() && *d >= 0.0);

    let duration_sec = fmt_dur.or(stream_dur)?;
    Some(ProbedMedia {
        width: if kind == MediaKind::Audio {
            None
        } else {
            width
        },
        height: if kind == MediaKind::Audio {
            None
        } else {
            height
        },
        duration_sec: round3(duration_sec),
        probe_method: "ffprobe",
    })
}

fn parse_wav_duration(path: &Path) -> Option<f64> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut offset = 12usize;
    let mut byte_rate: Option<u32> = None;
    let mut data_size: Option<u32> = None;

    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let body_start = offset + 8;
        if chunk_id == b"fmt " && body_start + 12 <= bytes.len() {
            byte_rate = Some(u32::from_le_bytes([
                bytes[body_start + 8],
                bytes[body_start + 9],
                bytes[body_start + 10],
                bytes[body_start + 11],
            ]));
        } else if chunk_id == b"data" {
            data_size = Some(chunk_len as u32);
        }
        let step = 8usize
            .saturating_add(chunk_len)
            .saturating_add(chunk_len & 1);
        if step == 0 {
            break;
        }
        offset = offset.saturating_add(step);
    }

    let br = byte_rate.filter(|&v| v > 0)?;
    let ds = data_size?;
    Some(round3(ds as f64 / br as f64))
}

fn parse_mp4_atoms(path: &Path) -> Option<(Option<u32>, Option<u32>, f64)> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 16 {
        return None;
    }
    let mut duration: Option<f64> = None;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    walk_iso_boxes(&bytes, &mut duration, &mut width, &mut height);
    duration.map(|d| (width, height, round3(d)))
}

fn walk_iso_boxes(
    slice: &[u8],
    duration: &mut Option<f64>,
    width: &mut Option<u32>,
    height: &mut Option<u32>,
) {
    let mut offset = 0usize;
    while offset + 8 <= slice.len() {
        let raw_size = u32::from_be_bytes([
            slice[offset],
            slice[offset + 1],
            slice[offset + 2],
            slice[offset + 3],
        ]) as usize;
        let kind = &slice[offset + 4..offset + 8];
        let (box_size, header_len) = if raw_size == 0 {
            (slice.len() - offset, 8)
        } else if raw_size == 1 && offset + 16 <= slice.len() {
            let ext = u64::from_be_bytes([
                slice[offset + 8],
                slice[offset + 9],
                slice[offset + 10],
                slice[offset + 11],
                slice[offset + 12],
                slice[offset + 13],
                slice[offset + 14],
                slice[offset + 15],
            ]) as usize;
            (ext, 16)
        } else {
            (raw_size, 8)
        };
        if box_size < header_len || offset + box_size > slice.len() {
            break;
        }
        let body = &slice[offset + header_len..offset + box_size];
        match kind {
            b"moov" | b"trak" => walk_iso_boxes(body, duration, width, height),
            b"mvhd" if !body.is_empty() => {
                let ver = body[0];
                if ver == 0 && body.len() >= 20 {
                    let timescale = u32::from_be_bytes([body[12], body[13], body[14], body[15]]);
                    let dur = u32::from_be_bytes([body[16], body[17], body[18], body[19]]);
                    if timescale > 0 {
                        *duration = Some(dur as f64 / timescale as f64);
                    }
                } else if ver == 1 && body.len() >= 32 {
                    let timescale = u32::from_be_bytes([body[20], body[21], body[22], body[23]]);
                    let dur = u64::from_be_bytes([
                        body[24], body[25], body[26], body[27], body[28], body[29], body[30],
                        body[31],
                    ]);
                    if timescale > 0 {
                        *duration = Some(dur as f64 / timescale as f64);
                    }
                }
            }
            b"tkhd" if !body.is_empty() => {
                let ver = body[0];
                let dim_off = if ver == 1 { 88 } else { 76 };
                if body.len() >= dim_off + 8 {
                    let w_fixed = u32::from_be_bytes([
                        body[dim_off],
                        body[dim_off + 1],
                        body[dim_off + 2],
                        body[dim_off + 3],
                    ]);
                    let h_fixed = u32::from_be_bytes([
                        body[dim_off + 4],
                        body[dim_off + 5],
                        body[dim_off + 6],
                        body[dim_off + 7],
                    ]);
                    let w_px = w_fixed >> 16;
                    let h_px = h_fixed >> 16;
                    if w_px > 0 && h_px > 0 {
                        *width = Some(w_px);
                        *height = Some(h_px);
                    }
                }
            }
            _ => {}
        }
        offset += box_size;
    }
}

fn try_macos_mdls(path: &Path, kind: MediaKind) -> Option<ProbedMedia> {
    let out = Command::new("mdls")
        .args([
            "-raw",
            "-name",
            "kMDItemDurationSeconds",
            "-name",
            "kMDItemPixelWidth",
            "-name",
            "kMDItemPixelHeight",
        ])
        .arg(path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let parts: Vec<&str> = text.split('\0').collect();
    if parts.len() < 3 {
        return None;
    }
    let dur = parts[0].trim().parse::<f64>().ok()?;
    let w = parts[1].trim().parse::<u32>().ok();
    let h = parts[2].trim().parse::<u32>().ok();
    Some(ProbedMedia {
        width: if kind == MediaKind::Audio { None } else { w },
        height: if kind == MediaKind::Audio { None } else { h },
        duration_sec: round3(dur),
        probe_method: "mdls",
    })
}

fn tool_list_project_items(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let filter = args.get("kind").and_then(Value::as_str).unwrap_or("all");
    let mut items: Vec<Value> = Vec::new();
    let mut counts = BTreeMap::from([
        ("asset", 0usize),
        ("sequence", 0usize),
        ("component", 0usize),
        ("artifact", 0usize),
    ]);

    // 1. Assets from MediaMap
    if matches!(filter, "all" | "asset") {
        for asset in dispatcher.media_map.assets.values() {
            let provenance = if asset.media_path.starts_with("@project/") {
                "project_media"
            } else if asset.media_path.starts_with("@external/") {
                "external_media"
            } else {
                "local_media"
            };
            items.push(json!({
                "kind": "asset",
                "id": asset.asset_id,
                "name": asset.display_name,
                "path": asset.media_path,
                "provenance": provenance,
                "metadata": {
                    "duration_sec": asset.duration_sec,
                    "width": asset.width,
                    "height": asset.height,
                    "word_count": asset.words.len(),
                    "analyzed_spans": asset.analyzed_spans.len(),
                    "receipt_count": asset.issued_receipts.len()
                }
            }));
            *counts.get_mut("asset").expect("asset key") += 1;
        }
    }

    // 2. Sequences under source/timelines/*.html
    if matches!(filter, "all" | "sequence") {
        let tl_dir = dispatcher.workspace.root.join("source/timelines");
        let active_path = dispatcher.workspace.active_timeline_path();
        if tl_dir.is_dir() {
            let mut entries: Vec<PathBuf> = fs::read_dir(&tl_dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("html"))
                .collect();
            entries.sort();
            for p in entries {
                let rel = p
                    .strip_prefix(&dispatcher.workspace.root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                let stem = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("sequence")
                    .to_string();
                let (title, duration_sec, bundle_hash) = fs::read_to_string(&p)
                    .ok()
                    .and_then(|h| TimelineDocument::from_html(&h).ok())
                    .map(|d| (d.title.clone(), d.duration, d.seal_bundle_hash()))
                    .unwrap_or_else(|| (stem.clone(), 0.0, String::new()));
                items.push(json!({
                    "kind": "sequence",
                    "id": format!("seq:{stem}"),
                    "name": title,
                    "path": rel,
                    "provenance": "workspace_timeline",
                    "metadata": {
                        "is_active": p == active_path,
                        "duration_sec": duration_sec,
                        "bundle_hash": bundle_hash
                    }
                }));
                *counts.get_mut("sequence").expect("sequence key") += 1;
            }
        }
    }

    // 3. Components in source/components/ and referenced by active timeline
    if matches!(filter, "all" | "component") {
        let mut seen_comp_paths = HashSet::new();
        let comp_dir = dispatcher.workspace.root.join("source/components");
        if comp_dir.is_dir() {
            let mut dirs: Vec<PathBuf> = fs::read_dir(&comp_dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .collect();
            dirs.sort();
            for p in dirs {
                let (id, rel_src) = if p.is_dir() && p.join("index.html").is_file() {
                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("comp");
                    (name.to_string(), format!("components/{name}/index.html"))
                } else if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("html") {
                    let name = p.file_stem().and_then(|s| s.to_str()).unwrap_or("comp");
                    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    (name.to_string(), format!("components/{fname}"))
                } else {
                    continue;
                };
                seen_comp_paths.insert(rel_src.clone());
                items.push(json!({
                    "kind": "component",
                    "id": format!("comp:{id}"),
                    "name": id,
                    "path": format!("source/{rel_src}"),
                    "provenance": "workspace_component",
                    "metadata": { "composition_src": rel_src }
                }));
                *counts.get_mut("component").expect("component key") += 1;
            }
        }
        if let Ok(doc) = dispatcher.workspace.load_active_timeline() {
            for track in &doc.tracks {
                for clip in &track.clips {
                    if let ClipKind::Component {
                        composition_src,
                        backend,
                        ..
                    } = &clip.kind
                        && seen_comp_paths.insert(composition_src.clone())
                    {
                        items.push(json!({
                            "kind": "component",
                            "id": format!("comp:{}", slugify(composition_src)),
                            "name": clip.label.clone().unwrap_or_else(|| clip.id.clone()),
                            "path": format!("source/{composition_src}"),
                            "provenance": "timeline_referenced_component",
                            "metadata": {
                                "clip_id": clip.id,
                                "backend": backend.as_str(),
                                "composition_src": composition_src
                            }
                        }));
                        *counts.get_mut("component").expect("component key") += 1;
                    }
                }
            }
        }
    }

    // 4. Artifacts from .viva/artifacts.json + discovered outputs/scripts/*.md
    if matches!(filter, "all" | "artifact") {
        let reg = load_artifacts(&dispatcher.workspace.root);
        let mut seen_paths = HashSet::new();
        for art in reg.artifacts.values() {
            seen_paths.insert(art.path.clone());
            items.push(json!({
                "kind": "artifact",
                "id": art.artifact_id,
                "name": art.title,
                "path": art.path,
                "provenance": art.provenance,
                "metadata": {
                    "artifact_kind": art.kind,
                    "created_unix": art.created_unix,
                    "size_bytes": art.size_bytes
                }
            }));
            *counts.get_mut("artifact").expect("artifact key") += 1;
        }
        let scripts_dir = dispatcher.workspace.root.join("outputs/scripts");
        if scripts_dir.is_dir() {
            let mut files: Vec<PathBuf> = fs::read_dir(&scripts_dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("md"))
                .collect();
            files.sort();
            for p in files {
                let rel = p
                    .strip_prefix(&dispatcher.workspace.root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                if seen_paths.contains(&rel) {
                    continue;
                }
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("script");
                let size_bytes = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                items.push(json!({
                    "kind": "artifact",
                    "id": format!("artifact:{}", slugify(stem)),
                    "name": stem,
                    "path": rel,
                    "provenance": "discovered_output",
                    "metadata": { "artifact_kind": "script", "size_bytes": size_bytes }
                }));
                *counts.get_mut("artifact").expect("artifact key") += 1;
            }
        }
    }

    Ok(json!({
        "filter": filter,
        "counts": counts,
        "total": items.len(),
        "items": items
    }))
}

fn tool_get_transcript(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let asset_id = args
        .get("asset_id")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'asset_id'"))?;
    let include_words = args
        .get("include_words")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let start_filter = args.get("start_sec").and_then(Value::as_f64);
    let end_filter = args.get("end_sec").and_then(Value::as_f64);

    let asset = dispatcher
        .media_map
        .assets
        .get(asset_id)
        .ok_or_else(|| anyhow::anyhow!("Asset '{asset_id}' not found in MediaMap"))?;

    let segments: Vec<&MediaObservation> = dispatcher
        .media_map
        .observations
        .iter()
        .filter(|o| o.asset_id == asset_id && o.analysis_key == "speech.transcript")
        .filter(|o| start_filter.map(|s| o.end_sec >= s).unwrap_or(true))
        .filter(|o| end_filter.map(|e| o.start_sec <= e).unwrap_or(true))
        .collect();

    let words: Vec<_> = asset
        .words
        .iter()
        .filter(|w| start_filter.map(|s| w.end_sec >= s).unwrap_or(true))
        .filter(|w| end_filter.map(|e| w.start_sec <= e).unwrap_or(true))
        .cloned()
        .collect();

    let full_text = if !segments.is_empty() {
        segments
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };

    let q_res = dispatcher.media_map.query(&MediaMapQuery {
        asset_id: Some(asset_id.to_string()),
        analysis_key: Some("speech.transcript".to_string()),
        text_contains: None,
        include_candidates_from_unknown: false,
    });

    let mut out = json!({
        "asset_id": asset.asset_id,
        "display_name": asset.display_name,
        "duration_sec": asset.duration_sec,
        "full_text": full_text,
        "segments": segments,
        "word_count": words.len(),
        "include_words": include_words,
        "truth": q_res.truth,
        "gaps": q_res.gaps
    });
    if include_words && let Some(obj) = out.as_object_mut() {
        obj.insert("words".to_string(), serde_json::to_value(&words)?);
    }
    Ok(out)
}

fn clip_matches_asset_key(src: &str, key: &str) -> bool {
    if src == key {
        return true;
    }
    if src.strip_prefix("asset:") == Some(key) {
        return true;
    }
    let norm_src = src.strip_prefix("@project/").unwrap_or(src);
    let norm_key = key.strip_prefix("@project/").unwrap_or(key);
    if norm_src == norm_key {
        return true;
    }
    let p = Path::new(norm_src);
    if p.file_name().and_then(|s| s.to_str()) == Some(norm_key) {
        return true;
    }
    if p.file_stem().and_then(|s| s.to_str()) == Some(norm_key) {
        return true;
    }
    false
}

/// Temporarily rewrites `data-fc-anchor` / `data-fc-anchor-end` strings whose `asset_id` equals
/// `from_asset_id` to `to_key`, returning `(track_idx, clip_idx, is_start)` handles so they can be
/// restored back to `from_asset_id` after `apply_speech_word_deletions` reconciles coordinates.
fn rewrite_anchor_asset_keys(
    doc: &mut TimelineDocument,
    from_asset_id: &str,
    to_key: &str,
) -> Vec<(usize, usize, bool)> {
    let mut rewritten = Vec::new();
    if from_asset_id == to_key {
        return rewritten;
    }
    for (ti, track) in doc.tracks.iter_mut().enumerate() {
        for (ci, clip) in track.clips.iter_mut().enumerate() {
            if let Some(ref raw) = clip.anchor_start
                && let Ok(mut anchor) = WordAnchor::parse(raw)
                && anchor.asset_id == from_asset_id
            {
                anchor.asset_id = to_key.to_string();
                clip.anchor_start = Some(anchor.format());
                rewritten.push((ti, ci, true));
            }
            if let Some(ref raw) = clip.anchor_end
                && let Ok(mut anchor) = WordAnchor::parse(raw)
                && anchor.asset_id == from_asset_id
            {
                anchor.asset_id = to_key.to_string();
                clip.anchor_end = Some(anchor.format());
                rewritten.push((ti, ci, false));
            }
        }
    }
    rewritten
}

fn restore_anchor_asset_keys(
    doc: &mut TimelineDocument,
    rewritten: &[(usize, usize, bool)],
    from_key: &str,
    orig_asset_id: &str,
) {
    for &(ti, ci, is_start) in rewritten {
        if let Some(clip) = doc.tracks.get_mut(ti).and_then(|t| t.clips.get_mut(ci)) {
            let slot = if is_start {
                &mut clip.anchor_start
            } else {
                &mut clip.anchor_end
            };
            if let Some(ref raw) = *slot
                && let Ok(mut anchor) = WordAnchor::parse(raw)
                && anchor.asset_id == from_key
            {
                anchor.asset_id = orig_asset_id.to_string();
                *slot = Some(anchor.format());
            }
        }
    }
}

fn clip_consumed_source_duration(clip: &Clip) -> f64 {
    let dur = if clip.duration.is_finite() {
        clip.duration.max(0.0)
    } else {
        0.0
    };
    if let Some(ref curve) = clip.speed_curve {
        let consumed = curve.consumed_source_duration(dur);
        if consumed.is_finite() && consumed >= 0.0 {
            return consumed;
        }
    }
    let rate = clip
        .playback_rate
        .filter(|r| r.is_finite() && *r > 1e-4)
        .unwrap_or(1.0);
    dur * rate
}

fn compute_clip_source_time(clip: &Clip, local_offset: f64) -> f64 {
    let media_start = clip_media_source(clip)
        .map(|(_, ms)| if ms.is_finite() { ms.max(0.0) } else { 0.0 })
        .unwrap_or(0.0);
    let dur = if clip.duration.is_finite() {
        clip.duration.max(0.0)
    } else {
        0.0
    };
    let clamped_local = if local_offset.is_finite() {
        local_offset.clamp(0.0, dur)
    } else {
        0.0
    };
    if let Some(ref curve) = clip.speed_curve {
        let offset = curve.consumed_source_duration(clamped_local);
        if curve.reverse {
            let total_span = curve.consumed_source_duration(dur);
            (media_start + (total_span - offset).max(0.0)).max(0.0)
        } else {
            (media_start + offset).max(0.0)
        }
    } else {
        let rate = clip.playback_rate.filter(|r| r.is_finite()).unwrap_or(1.0);
        if rate < 0.0 {
            (media_start + (dur - clamped_local) * rate.abs()).max(0.0)
        } else {
            (media_start + clamped_local * rate).max(0.0)
        }
    }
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
        let rate = clip
            .playback_rate
            .filter(|r| r.is_finite() && *r > 1e-4)
            .unwrap_or(1.0);
        let l0 = (off0 / rate).clamp(0.0, clip.duration);
        let l1 = (off1 / rate).clamp(l0, clip.duration);
        (l0, l1)
    }
}

/// Reconciles `data-fc-anchor` (`anchor_start`) and `data-fc-anchor-end` (`anchor_end`) clips
/// across all unlocked tracks against surviving `MediaMap` `WordTimestamp` spans using
/// `TimelineDocument::reconcile_word_anchor_spans`, aligning `anchor_start` to each word's start
/// timestamp and `anchor_end` to each word's end timestamp in timeline coordinates.
fn reconcile_media_map_word_anchors(doc: &mut TimelineDocument, media_map: &MediaMap) -> usize {
    let has_anchored = doc.tracks.iter().any(|t| {
        !t.locked
            && t.clips
                .iter()
                .any(|c| c.anchor_start.is_some() || c.anchor_end.is_some())
    });
    if !has_anchored || media_map.assets.is_empty() {
        return 0;
    }

    struct MappedClipSpan<'a> {
        tl_start: f64,
        clip_duration: f64,
        media_start: f64,
        media_end: f64,
        rate: f64,
        speed_curve: Option<&'a SpeedCurve>,
        src: &'a str,
        is_main_or_video: bool,
    }

    let map_media_instant_to_tl = |span: &MappedClipSpan<'_>, media_t: f64| -> f64 {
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

    let mut word_spans: HashMap<(String, String), (f64, f64)> = HashMap::new();
    let main_magnet_id = doc.main_magnet_track_id.as_deref();

    for asset in media_map.assets.values() {
        if asset.words.is_empty() {
            continue;
        }
        let mut spans: Vec<MappedClipSpan<'_>> = Vec::new();
        for track in &doc.tracks {
            let is_main = main_magnet_id == Some(track.id.as_str());
            for clip in &track.clips {
                if clip.disabled {
                    continue;
                }
                if let Some((src, media_start)) = clip_media_source(clip)
                    && (clip_matches_asset_key(src, &asset.asset_id)
                        || clip_matches_asset_key(src, &asset.media_path))
                {
                    let consumed = clip_consumed_source_duration(clip);
                    let rate = clip
                        .playback_rate
                        .filter(|r| r.is_finite() && *r > 1e-4)
                        .unwrap_or(1.0);
                    spans.push(MappedClipSpan {
                        tl_start: clip.start,
                        clip_duration: clip.duration,
                        media_start,
                        media_end: media_start + consumed,
                        rate,
                        speed_curve: clip.speed_curve.as_ref(),
                        src,
                        is_main_or_video: is_main || matches!(clip.kind, ClipKind::Video { .. }),
                    });
                }
            }
        }
        if spans.is_empty() {
            continue;
        }
        spans.sort_by(|a, b| {
            b.is_main_or_video.cmp(&a.is_main_or_video).then_with(|| {
                a.tl_start
                    .partial_cmp(&b.tl_start)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        });

        for w in &asset.words {
            if w.end_sec <= w.start_sec {
                continue;
            }
            let start_span = spans
                .iter()
                .find(|s| w.start_sec >= s.media_start - 1e-4 && w.start_sec <= s.media_end + 1e-4);
            let end_span = spans
                .iter()
                .find(|s| w.end_sec >= s.media_start - 1e-4 && w.end_sec <= s.media_end + 1e-4)
                .or(start_span);
            let Some(s_span) = start_span else {
                continue;
            };
            let e_span = end_span.unwrap_or(s_span);
            let tl_start = map_media_instant_to_tl(s_span, w.start_sec);
            let tl_end = map_media_instant_to_tl(e_span, w.end_sec);
            let (norm_start, norm_end) =
                if s_span.speed_curve.is_some_and(|c| c.reverse) && std::ptr::eq(s_span, e_span) {
                    (tl_start.min(tl_end), tl_start.max(tl_end))
                } else {
                    (tl_start, tl_end.max(tl_start))
                };

            let span_val = (norm_start, norm_end);
            word_spans.insert((asset.asset_id.clone(), w.word_id.clone()), span_val);
            if asset.media_path != asset.asset_id {
                word_spans.insert((asset.media_path.clone(), w.word_id.clone()), span_val);
            }
            if let Some(stripped) = asset.media_path.strip_prefix("@project/") {
                word_spans.insert((stripped.to_string(), w.word_id.clone()), span_val);
            }
            if s_span.src != asset.asset_id && s_span.src != asset.media_path {
                word_spans.insert((s_span.src.to_string(), w.word_id.clone()), span_val);
            }
        }
    }

    if word_spans.is_empty() {
        return 0;
    }
    doc.reconcile_word_anchor_spans(&word_spans)
}

fn word_exists_on_timeline(doc: &TimelineDocument, asset: &MediaAssetEntry, word_id: &str) -> bool {
    let Some(w) = asset.words.iter().find(|w| w.word_id == word_id) else {
        return false;
    };
    for track in &doc.tracks {
        for clip in &track.clips {
            if clip.disabled {
                continue;
            }
            if let Some((src, m0)) = clip_media_source(clip)
                && (clip_matches_asset_key(src, &asset.asset_id)
                    || clip_matches_asset_key(src, &asset.media_path))
            {
                let m1 = m0 + clip_consumed_source_duration(clip);
                if w.end_sec > m0 + 1e-4 && w.start_sec < m1 - 1e-4 {
                    return true;
                }
            }
        }
    }
    false
}

/// Resolves any same-track `FC1108` overlaps introduced when `apply_speech_word_deletions` shifts
/// `data-fc-anchor` captions/overlays earlier after speech excision.
fn reconcile_anchored_track_overlaps(
    doc: &mut TimelineDocument,
    edited_assets: &[&MediaAssetEntry],
) {
    let mut anchored_track_indices = Vec::new();
    for (ti, track) in doc.tracks.iter().enumerate() {
        if !track.locked
            && track
                .clips
                .iter()
                .any(|c| c.anchor_start.is_some() || c.anchor_end.is_some())
        {
            anchored_track_indices.push(ti);
        }
    }

    for ti in anchored_track_indices {
        let mut sorted: Vec<Clip> = doc.tracks[ti].clips.clone();
        sorted.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.id.cmp(&b.id))
        });

        let has_overlap = sorted
            .windows(2)
            .any(|pair| pair[0].end() > pair[1].start + 1e-4);
        if !has_overlap {
            continue;
        }

        // First, drop orphaned anchored clips whose word no longer exists on surviving timeline media.
        let mut orphaned_ids: HashSet<String> = HashSet::new();
        for clip in &sorted {
            if let Some(ref raw) = clip.anchor_start
                && let Ok(anchor) = WordAnchor::parse(raw)
                && let Some(asset) = edited_assets
                    .iter()
                    .find(|a| a.asset_id == anchor.asset_id || a.media_path == anchor.asset_id)
                && !word_exists_on_timeline(doc, asset, &anchor.word_id)
            {
                orphaned_ids.insert(clip.id.clone());
            }
        }
        if !orphaned_ids.is_empty() {
            sorted.retain(|c| !orphaned_ids.contains(&c.id));
        }

        // Then resolve any remaining same-track overlap by trimming the earlier clip cleanly
        // at the next clip's start (or nudging if both share an identical start timestamp).
        let mut resolved: Vec<Clip> = Vec::with_capacity(sorted.len());
        for mut clip in sorted {
            if let Some(prev) = resolved.last_mut()
                && prev.end() > clip.start + 1e-4
            {
                if clip.start > prev.start + 0.05 {
                    prev.duration = round3(clip.start - prev.start);
                } else {
                    clip.start = round3(prev.end());
                }
            }
            resolved.push(clip);
        }
        doc.tracks[ti].clips = resolved;
    }
    doc.recompute_duration();
}

fn tool_apply_speech_edit(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let mut doc = dispatcher.workspace.load_active_timeline()?;
    let fx_cat = global_catalog();

    // Load saved SpeechCutPlan if `plan_id` was supplied.
    let loaded_plan = if let Some(pid) = args.get("plan_id").and_then(Value::as_str) {
        Some(load_speech_plan(&dispatcher.workspace.root, pid)?)
    } else {
        None
    };

    let track_id = if let Some(tid) = args.get("track_id").and_then(Value::as_str) {
        tid.to_string()
    } else if let Some(ref magnet) = doc.main_magnet_track_id {
        magnet.clone()
    } else {
        doc.tracks
            .iter()
            .find(|t| {
                t.clips
                    .iter()
                    .any(|c| matches!(c.kind, ClipKind::Video { .. } | ClipKind::Audio { .. }))
            })
            .map(|t| t.id.clone())
            .ok_or_else(|| anyhow::anyhow!("No dialogue track found in active timeline"))?
    };

    let track_idx = doc
        .tracks
        .iter()
        .position(|t| t.id == track_id)
        .ok_or_else(|| anyhow::anyhow!("Track '{track_id}' not found in active timeline"))?;
    if doc.tracks[track_idx].locked {
        bail!("Track '{track_id}' is locked");
    }

    let pad_sec = args
        .get("pad_sec")
        .and_then(Value::as_f64)
        .or_else(|| loaded_plan.as_ref().map(|p| p.pad_sec))
        .unwrap_or(0.0)
        .max(0.0);
    let coord_space = args
        .get("coordinate_space")
        .and_then(Value::as_str)
        .unwrap_or("timeline");
    let asset_filter = args
        .get("asset_id")
        .and_then(Value::as_str)
        .or_else(|| loaded_plan.as_ref().map(|p| p.asset_id.as_str()));
    let apply_magnet = args
        .get("apply_magnet")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let clips_before = doc.tracks[track_idx].clips.len();

    // Collect word deletions grouped by asset_id (from plan_id and/or explicit word_ids).
    let mut requested_words: Vec<String> = Vec::new();
    let mut seen_words: HashSet<String> = HashSet::new();
    if let Some(ref plan) = loaded_plan {
        for wid in &plan.delete_word_ids {
            if seen_words.insert(wid.clone()) {
                requested_words.push(wid.clone());
            }
        }
    }
    if let Some(word_ids) = args.get("word_ids").and_then(Value::as_array) {
        for wid in word_ids.iter().filter_map(Value::as_str) {
            if seen_words.insert(wid.to_string()) {
                requested_words.push(wid.to_string());
            }
        }
    }

    let mut per_asset_word_ids: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut matched_words: Vec<String> = Vec::new();
    for wid in &requested_words {
        let mut found_asset_id: Option<String> = None;
        for asset in dispatcher.media_map.assets.values() {
            if let Some(aid) = asset_filter
                && asset.asset_id != aid
            {
                continue;
            }
            if asset.words.iter().any(|w| w.word_id == *wid) {
                found_asset_id = Some(asset.asset_id.clone());
                break;
            }
        }
        let Some(aid) = found_asset_id else {
            bail!("Word ID '{wid}' not found in MediaMap");
        };
        matched_words.push(wid.clone());
        per_asset_word_ids.entry(aid).or_default().push(wid.clone());
    }

    let mut total_removed_sec = 0.0_f64;
    let mut new_link_groups: Vec<String> = Vec::new();
    let mut updated_anchors_count: usize = 0;
    let mut excised_spans_json: Vec<Value> = Vec::new();
    let mut affected_clip_ids: Vec<String> = Vec::new();
    let mut generated_clip_ids: Vec<String> = Vec::new();
    let mut removed_clip_ids: Vec<String> = Vec::new();
    let mut used_canonical_word_engine = false;

    // 1. Canonical path: delegate word-level deletions to `viva_timeline::apply_speech_word_deletions`
    // so paired `<video>` + `<audio>` clips receive matching fresh `pair-<hex>` link groups and all
    // `data-fc-anchor` / `data-fc-anchor-end` captions & B-roll overlays reconcile automatically.
    if !per_asset_word_ids.is_empty() {
        used_canonical_word_engine = true;
        let saved_magnet = doc.main_magnet_track_id.clone();
        if !apply_magnet {
            doc.main_magnet_track_id = None;
        }

        for (aid, delete_ids) in &per_asset_word_ids {
            let asset = dispatcher
                .media_map
                .assets
                .get(aid)
                .ok_or_else(|| anyhow::anyhow!("Asset '{aid}' not found in MediaMap"))?;

            // Choose the key matching clips in `doc` (`asset_id` if clips directly match it,
            // otherwise `asset.media_path`) and temporarily bridge `data-fc-anchor` asset IDs
            // so `apply_speech_word_deletions` reconciles both clips and anchors in one pass.
            let clips_match_asset_id = doc.tracks.iter().any(|t| {
                !t.locked
                    && t.clips.iter().any(|c| {
                        clip_media_source(c)
                            .is_some_and(|(src, _)| clip_matches_asset_key(src, &asset.asset_id))
                    })
            });
            let canonical_key = if clips_match_asset_id {
                asset.asset_id.clone()
            } else {
                asset.media_path.clone()
            };

            let transcript_words: Vec<TranscriptWord> = asset
                .words
                .iter()
                .map(|w| TranscriptWord {
                    word_id: w.word_id.clone(),
                    asset_id: canonical_key.clone(),
                    text: w.text.clone(),
                    start_sec: w.start_sec,
                    end_sec: w.end_sec,
                    is_filler: is_filler_token(&w.text),
                })
                .collect();

            let track_dur_before: f64 =
                doc.tracks[track_idx].clips.iter().map(|c| c.duration).sum();
            let rewritten_anchors =
                rewrite_anchor_asset_keys(&mut doc, &asset.asset_id, &canonical_key);

            let report = apply_speech_word_deletions(
                &mut doc,
                &canonical_key,
                delete_ids,
                &transcript_words,
                pad_sec,
            );

            restore_anchor_asset_keys(
                &mut doc,
                &rewritten_anchors,
                &canonical_key,
                &asset.asset_id,
            );

            let track_dur_after: f64 = doc.tracks[track_idx].clips.iter().map(|c| c.duration).sum();
            let removed_here = (track_dur_before - track_dur_after)
                .max(report.removed_duration_sec)
                .max(0.0);
            total_removed_sec += removed_here;
            new_link_groups.extend(report.new_link_groups);
            updated_anchors_count += report.updated_anchors_count;
            affected_clip_ids.extend(report.affected_clip_ids);
            generated_clip_ids.extend(report.generated_clip_ids);
            removed_clip_ids.extend(report.removed_clip_ids);
            for span in report.excised_spans {
                excised_spans_json.push(json!({
                    "start_sec": round3(span.media_start),
                    "end_sec": round3(span.media_end),
                    "word_ids": span.word_ids
                }));
            }
        }

        if !apply_magnet {
            doc.main_magnet_track_id = saved_magnet;
        }

        updated_anchors_count += reconcile_media_map_word_anchors(&mut doc, &dispatcher.media_map);

        let edited_assets: Vec<&MediaAssetEntry> = per_asset_word_ids
            .keys()
            .filter_map(|aid| dispatcher.media_map.assets.get(aid))
            .collect();
        reconcile_anchored_track_overlaps(&mut doc, &edited_assets);
    }

    // 2. Fallback / additional raw time-range cuts when `cut_ranges` is provided.
    let mut timeline_cuts: Vec<(f64, f64)> = Vec::new();
    if let Some(ranges) = args.get("cut_ranges").and_then(Value::as_array) {
        for r in ranges {
            let s = r
                .get("start_sec")
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow::anyhow!("cut_ranges item missing start_sec"))?;
            let e = r
                .get("end_sec")
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow::anyhow!("cut_ranges item missing end_sec"))?;
            if !s.is_finite() || !e.is_finite() || e <= s {
                bail!("Invalid cut range [{s}, {e}]: end_sec must be > start_sec");
            }
            if coord_space == "source" {
                let target_src = asset_filter
                    .and_then(|aid| dispatcher.media_map.assets.get(aid))
                    .map(|a| a.media_path.as_str());
                for clip in &doc.tracks[track_idx].clips {
                    if let Some((clip_src, media_start)) = clip_media_source(clip) {
                        if let Some(ts) = target_src
                            && clip_src != ts
                        {
                            continue;
                        }
                        let clip_src_end = media_start + clip_consumed_source_duration(clip);
                        let ov_start = (s - pad_sec).max(media_start);
                        let ov_end = (e + pad_sec).min(clip_src_end);
                        if ov_end > ov_start + 1e-4 {
                            let (l0, l1) =
                                clip_media_range_to_local(clip, media_start, ov_start, ov_end);
                            if l1 > l0 + 1e-4 {
                                timeline_cuts.push((clip.start + l0, clip.start + l1));
                            }
                        }
                    }
                }
            } else {
                timeline_cuts.push(((s - pad_sec).max(0.0), e + pad_sec));
            }
        }
    }

    if !used_canonical_word_engine && timeline_cuts.is_empty() {
        bail!("apply_speech_edit produced no cut intervals overlapping track '{track_id}'");
    }
    if used_canonical_word_engine && affected_clip_ids.is_empty() && timeline_cuts.is_empty() {
        bail!("apply_speech_edit produced no cut intervals overlapping track '{track_id}'");
    }

    let mut merged_cuts: Vec<(f64, f64)> = Vec::new();
    if !timeline_cuts.is_empty() {
        merged_cuts = merge_intervals(timeline_cuts, 1e-4);
        let mut existing_ids: HashSet<String> = doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter().map(|c| c.id.clone()))
            .collect();

        let old_clips = std::mem::take(&mut doc.tracks[track_idx].clips);
        let mut new_clips = Vec::new();
        let mut id_remap: HashMap<String, (String, String)> = HashMap::new();

        for orig in old_clips {
            let kept = subtract_intervals(orig.start, orig.end(), &merged_cuts);
            let kept_dur: f64 = kept.iter().map(|(a, b)| b - a).sum();
            total_removed_sec += (orig.duration - kept_dur).max(0.0);

            if kept.is_empty() {
                continue;
            }
            let mut piece_ids = Vec::with_capacity(kept.len());
            for (idx, (seg_start, seg_end)) in kept.into_iter().enumerate() {
                let seg_dur = seg_end - seg_start;
                if seg_dur <= 1e-3 {
                    continue;
                }
                let seg_offset = round3((seg_start - orig.start).max(0.0));
                let piece_id = if idx == 0 {
                    orig.id.clone()
                } else {
                    allocate_unique_id(&format!("{}-p{}", orig.id, idx + 1), &mut existing_ids)
                };
                let piece_dur = round3(seg_dur);
                let mut piece = orig.clone();
                piece.id = piece_id.clone();
                piece.start = round3(seg_start);
                piece.duration = piece_dur;
                if idx > 0 {
                    piece.link_group = None;
                }
                if seg_offset > 1e-4 {
                    piece.fade_in = None;
                }
                if (orig.duration - (seg_offset + piece_dur)).abs() > 1e-4 {
                    piece.fade_out = None;
                }
                slice_clip_curves_for_subspan(&orig, &mut piece, seg_offset, piece_dur);
                piece_ids.push(piece_id);
                new_clips.push(piece);
            }
            if let (Some(first), Some(last)) = (piece_ids.first(), piece_ids.last()) {
                id_remap.insert(orig.id.clone(), (first.clone(), last.clone()));
            }
        }

        doc.tracks[track_idx].clips = new_clips;

        doc.transitions.retain_mut(|tr| {
            if let Some((_, last)) = id_remap.get(&tr.from) {
                tr.from = last.clone();
            } else if !doc
                .tracks
                .iter()
                .any(|t| t.clips.iter().any(|c| c.id == tr.from))
            {
                return false;
            }
            if let Some((first, _)) = id_remap.get(&tr.to) {
                tr.to = first.clone();
            } else if !doc
                .tracks
                .iter()
                .any(|t| t.clips.iter().any(|c| c.id == tr.to))
            {
                return false;
            }
            true
        });

        if apply_magnet {
            if doc.main_magnet_track_id.as_deref() == Some(track_id.as_str()) {
                doc.apply_main_track_magnet();
            } else {
                ripple_compact_track(&mut doc.tracks[track_idx]);
                doc.recompute_duration();
            }
        } else {
            doc.recompute_duration();
        }

        let range_anchors_updated =
            reconcile_media_map_word_anchors(&mut doc, &dispatcher.media_map);
        updated_anchors_count += range_anchors_updated;
        if range_anchors_updated > 0 {
            let all_assets: Vec<&MediaAssetEntry> = dispatcher.media_map.assets.values().collect();
            reconcile_anchored_track_overlaps(&mut doc, &all_assets);
        }

        let clip_ends: HashMap<String, f64> = doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter().map(|c| (c.id.clone(), c.end())))
            .collect();
        for tr in &mut doc.transitions {
            if let Some(&boundary) = clip_ends.get(&tr.from) {
                tr.start = round3((boundary - tr.duration * 0.5).max(0.0));
            }
        }
    }

    let diags = doc.validate_in_workspace(&dispatcher.workspace.root, |id| fx_cat.contains(id));
    let errors: Vec<_> = diags
        .iter()
        .filter(|d| d.severity == DiagnosticSeverity::Error)
        .collect();
    if !errors.is_empty() {
        bail!(
            "apply_speech_edit validation failed: {}",
            serde_json::to_string(&errors)?
        );
    }

    let msg = args
        .get("commit_message")
        .and_then(Value::as_str)
        .unwrap_or("Apply speech edit and main-track magnet compaction");
    let rev = dispatcher.workspace.write_active_timeline(&doc, msg)?;

    let mut cuts_applied: Vec<Value> = excised_spans_json;
    cuts_applied.extend(
        merged_cuts
            .iter()
            .map(|(s, e)| json!({ "start_sec": round3(*s), "end_sec": round3(*e) })),
    );

    Ok(json!({
        "ok": true,
        "engine": if used_canonical_word_engine {
            "viva_timeline::apply_speech_word_deletions"
        } else {
            "time_range_cut"
        },
        "plan_id": loaded_plan.as_ref().map(|p| p.plan_id.as_str()),
        "track_id": track_id,
        "matched_words": matched_words,
        "cuts_applied": cuts_applied,
        "affected_clip_ids": affected_clip_ids,
        "generated_clip_ids": generated_clip_ids,
        "removed_clip_ids": removed_clip_ids,
        "new_link_groups": new_link_groups,
        "updated_anchors_count": updated_anchors_count,
        "clips_before": clips_before,
        "clips_after": doc.tracks[track_idx].clips.len(),
        "total_removed_sec": round3(total_removed_sec),
        "duration_sec": doc.duration,
        "magnet_applied": apply_magnet,
        "revision_id": rev.revision_id,
        "bundle_hash": rev.bundle_hash
    }))
}

fn tool_apply_voice_ducking(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let mut doc = dispatcher.workspace.load_active_timeline()?;
    let fx_cat = global_catalog();

    let bgm_track_id = if let Some(tid) = args.get("bgm_track_id").and_then(Value::as_str) {
        tid.to_string()
    } else {
        doc.tracks
            .iter()
            .find(|t| t.id.to_ascii_lowercase().contains("bgm"))
            .or_else(|| {
                doc.tracks.iter().find(|t| {
                    !t.clips.is_empty()
                        && t.clips
                            .iter()
                            .all(|c| matches!(c.kind, ClipKind::Audio { .. }))
                })
            })
            .map(|t| t.id.clone())
            .ok_or_else(|| anyhow::anyhow!("No BGM track found in active timeline"))?
    };

    let bgm_idx = doc
        .tracks
        .iter()
        .position(|t| t.id == bgm_track_id)
        .ok_or_else(|| anyhow::anyhow!("BGM track '{bgm_track_id}' not found"))?;
    if doc.tracks[bgm_idx].locked {
        bail!("BGM track '{bgm_track_id}' is locked");
    }

    let explicit_speech_ids: Option<Vec<String>> = args
        .get("speech_track_ids")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        });

    let duck_gain = if let Some(g) = args.get("duck_gain").and_then(Value::as_f64) {
        g.clamp(0.0, 1.0)
    } else if let Some(db) = args.get("duck_db").and_then(Value::as_f64) {
        10.0_f64.powf(db.min(0.0) / 20.0).clamp(0.0, 1.0)
    } else {
        0.25
    };
    let pad_before = args
        .get("pad_before_sec")
        .and_then(Value::as_f64)
        .unwrap_or(0.15)
        .max(0.0);
    let pad_after = args
        .get("pad_after_sec")
        .and_then(Value::as_f64)
        .unwrap_or(0.25)
        .max(0.0);
    let merge_gap = args
        .get("merge_gap_sec")
        .and_then(Value::as_f64)
        .unwrap_or(0.4)
        .max(0.0);

    let mut raw_intervals: Vec<(f64, f64)> = Vec::new();
    let mut used_speech_tracks: Vec<String> = Vec::new();

    for track in &doc.tracks {
        if track.id == bgm_track_id || track.muted || track.hidden {
            continue;
        }
        let is_selected = match explicit_speech_ids {
            Some(ref ids) => ids.iter().any(|id| id == &track.id),
            None => true,
        };
        if !is_selected {
            continue;
        }

        let mut contributed = false;
        for clip in &track.clips {
            if clip.disabled || clip.duration <= 0.0 {
                continue;
            }
            let is_speech_clip = match &clip.kind {
                ClipKind::Video { muted, .. } => !muted,
                ClipKind::Audio { .. } => true,
                ClipKind::Component { .. } => explicit_speech_ids.is_some(),
                ClipKind::Image { .. } => false,
            };
            if is_speech_clip {
                let s = (clip.start - pad_before).max(0.0);
                let e = (clip.end() + pad_after).min(doc.duration);
                if e > s {
                    raw_intervals.push((s, e));
                    contributed = true;
                }
            }
        }
        if contributed {
            used_speech_tracks.push(track.id.clone());
        }
    }

    let merged = merge_intervals(raw_intervals, merge_gap);
    let spans: Vec<VoiceDuckSpan> = merged
        .into_iter()
        .map(|(s, e)| VoiceDuckSpan {
            start: round3(s),
            end: round3(e),
            gain: round3(duck_gain),
        })
        .collect();

    doc.tracks[bgm_idx].duck_spans = spans.clone();

    let diags = doc.validate_in_workspace(&dispatcher.workspace.root, |id| fx_cat.contains(id));
    let errors: Vec<_> = diags
        .iter()
        .filter(|d| d.severity == DiagnosticSeverity::Error)
        .collect();
    if !errors.is_empty() {
        bail!(
            "apply_voice_ducking validation failed: {}",
            serde_json::to_string(&errors)?
        );
    }

    let msg = args
        .get("commit_message")
        .and_then(Value::as_str)
        .unwrap_or("Apply automatic voice ducking spans onto BGM track");
    let rev = dispatcher.workspace.write_active_timeline(&doc, msg)?;

    Ok(json!({
        "ok": true,
        "bgm_track_id": bgm_track_id,
        "speech_track_ids": used_speech_tracks,
        "duck_gain": round3(duck_gain),
        "span_count": spans.len(),
        "spans": spans,
        "revision_id": rev.revision_id,
        "bundle_hash": rev.bundle_hash
    }))
}

fn tool_make_contact_sheet(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let active_doc = dispatcher.workspace.load_active_timeline()?;

    let columns = args
        .get("columns")
        .and_then(Value::as_u64)
        .unwrap_or(4)
        .clamp(1, 8) as u32;
    let rows = args
        .get("rows")
        .and_then(Value::as_u64)
        .unwrap_or(3)
        .clamp(1, 8) as u32;

    let platform_raw = args
        .get("platform")
        .and_then(Value::as_str)
        .unwrap_or("bilibili");
    let safe_zone = PlatformSafeZone::parse(platform_raw).ok_or_else(|| {
        anyhow::anyhow!(
            "Unsupported contact-sheet platform '{platform_raw}' (expected douyin|xiaohongshu|tiktok|youtube|bilibili)"
        )
    })?;

    let target_asset_id = if let Some(aid) = args.get("asset_id").and_then(Value::as_str) {
        if !dispatcher.media_map.assets.contains_key(aid) {
            bail!("Asset '{aid}' not found in MediaMap");
        }
        aid.to_string()
    } else if let Some(first_id) = dispatcher.media_map.assets.keys().next() {
        first_id.clone()
    } else {
        let synthetic_id = "timeline-active".to_string();
        let active_rel =
            crate::acp_host::resolve_active_timeline_relative_path(&dispatcher.workspace.root);
        dispatcher.media_map.assets.insert(
            synthetic_id.clone(),
            MediaAssetEntry {
                asset_id: synthetic_id.clone(),
                display_name: active_doc.title.clone(),
                media_path: format!("@project/{active_rel}"),
                duration_sec: active_doc.duration,
                width: Some(active_doc.width),
                height: Some(active_doc.height),
                words: vec![],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );
        synthetic_id
    };

    let asset = dispatcher
        .media_map
        .assets
        .get(&target_asset_id)
        .expect("verified asset exists")
        .clone();

    // If the target asset is present on the active timeline, render the active timeline;
    // otherwise construct a single-clip preview doc referencing the asset so imported media renders directly.
    let asset_on_timeline = active_doc.tracks.iter().any(|t| {
        t.clips.iter().any(|c| {
            clip_media_source(c)
                .map(|(s, _)| s == asset.media_path)
                .unwrap_or(false)
        })
    });
    let base_doc = if asset_on_timeline || args.get("asset_id").is_none() {
        active_doc
    } else {
        build_single_asset_preview_doc(&asset)
    };

    // Honor optional `start_sec` and `end_sec` sub-range by constructing a range-windowed clone.
    let raw_start = args.get("start_sec").and_then(Value::as_f64);
    let raw_end = args.get("end_sec").and_then(Value::as_f64);
    if let Some(s) = raw_start
        && (!s.is_finite() || s < 0.0)
    {
        bail!("Invalid start_sec {s}: must be finite and >= 0.0");
    }
    if let Some(e) = raw_end
        && (!e.is_finite() || e < 0.0)
    {
        bail!("Invalid end_sec {e}: must be finite and >= 0.0");
    }
    let doc_dur = base_doc.duration.max(0.001);
    let range_start = raw_start.unwrap_or(0.0);
    let range_end_raw = raw_end.unwrap_or(doc_dur);
    if range_start >= doc_dur {
        bail!(
            "Invalid contact sheet range: start_sec ({range_start:.3}s) must be less than timeline duration ({doc_dur:.3}s)"
        );
    }
    if range_end_raw <= range_start {
        bail!(
            "Invalid contact sheet range [{range_start}, {range_end_raw}]: end_sec must be > start_sec"
        );
    }
    let effective_end = range_end_raw.min(doc_dur);
    if effective_end <= range_start {
        bail!(
            "Invalid contact sheet range [{range_start}, {effective_end}]: end_sec must be > start_sec"
        );
    }

    let render_doc = if raw_start.is_some() || raw_end.is_some() {
        let mut windowed = base_doc.clone();
        windowed.duration = (effective_end - range_start).max(0.1);
        if range_start > 0.0 {
            for track in &mut windowed.tracks {
                for clip in &mut track.clips {
                    clip.start -= range_start;
                }
            }
            for tr in &mut windowed.transitions {
                tr.start -= range_start;
            }
        }
        windowed
    } else {
        base_doc
    };

    let req_tile_w = args
        .get("tile_width")
        .and_then(Value::as_u64)
        .map(|v| v.clamp(64, 960) as u32);
    let req_tile_h = args
        .get("tile_height")
        .and_then(Value::as_u64)
        .map(|v| v.clamp(36, 540) as u32);

    let out_dir = dispatcher.workspace.root.join("outputs/contact-sheets");
    fs::create_dir_all(&out_dir)?;
    let filename = args
        .get("output_name")
        .and_then(Value::as_str)
        .map(|s| {
            let clean = Path::new(s)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("contact-sheet.png");
            if clean.ends_with(".png") {
                clean.to_string()
            } else {
                format!("{clean}.png")
            }
        })
        .unwrap_or_else(|| {
            format!(
                "sheet-{}-{}.png",
                slugify(&target_asset_id),
                unix_timestamp_now()
            )
        });
    let output_path = out_dir.join(filename);

    // Delegate directly to canonical `viva_render::contact_sheet::make_contact_sheet_with_root`
    // (burned-in timestamps, platform safe-zone overlays, and SHA-256 verification).
    let report = make_contact_sheet_with_root(
        &dispatcher.compositor,
        &render_doc,
        columns,
        rows,
        safe_zone,
        &output_path,
        Some(&dispatcher.workspace.root),
    )?;

    // Honor explicit `tile_width` / `tile_height` overrides by resizing the contact sheet PNG
    // and recomputing its cryptographic SHA-256 digest so on-disk bytes match reported dimensions.
    let aspect = render_doc.height.max(1) as f64 / render_doc.width.max(1) as f64;
    let default_tile_w = 320_u32;
    let default_tile_h =
        (((default_tile_w as f64 * aspect).round() as u32).clamp(120, 568) / 2) * 2;
    let (final_tile_w, final_tile_h) = match (req_tile_w, req_tile_h) {
        (Some(tw), Some(th)) => (tw, th),
        (Some(tw), None) => {
            let th = (((tw as f64 * aspect).round() as u32).clamp(36, 540) / 2).max(18) * 2;
            (tw, th)
        }
        (None, Some(th)) => {
            let tw =
                (((th as f64 / aspect.max(1e-6)).round() as u32).clamp(64, 960) / 2).max(32) * 2;
            (tw, th)
        }
        (None, None) => (default_tile_w, default_tile_h),
    };

    let mut final_width = report.width;
    let mut final_height = report.height;
    let mut final_sha256 = report.sha256;
    if req_tile_w.is_some() || req_tile_h.is_some() {
        let pad = 4_u32;
        let target_w = columns * final_tile_w + (columns + 1) * pad;
        let target_h = rows * final_tile_h + (rows + 1) * pad;
        if target_w != final_width || target_h != final_height {
            let img = viva_image::open(&output_path).with_context(|| {
                format!(
                    "Failed to open generated contact sheet '{}' for tile resize",
                    output_path.display()
                )
            })?;
            let resized = img.resize_exact(
                target_w,
                target_h,
                viva_image::imageops::FilterType::Lanczos3,
            );
            resized.save(&output_path).with_context(|| {
                format!(
                    "Failed to save resized contact sheet '{}'",
                    output_path.display()
                )
            })?;
            final_width = target_w;
            final_height = target_h;
            final_sha256 = compute_asset_sha256(&output_path)?;
        }
    }

    let final_timestamps: Vec<f64> = if range_start > 0.0 {
        report
            .timestamps
            .iter()
            .map(|&t| round3(t + range_start))
            .collect()
    } else {
        report.timestamps
    };

    let context_tag = format!(
        "contact_sheet:{}:{columns}x{rows}:{}:{}",
        output_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("sheet.png"),
        safe_zone.label(),
        &final_sha256[..12.min(final_sha256.len())]
    );
    let receipt_id = dispatcher
        .media_map
        .issue_viewing_receipt(&target_asset_id, &context_tag)
        .ok_or_else(|| {
            anyhow::anyhow!("Failed to issue viewing receipt for '{target_asset_id}'")
        })?;
    let persisted = save_media_map(&dispatcher.workspace.root, &dispatcher.media_map)?;

    let platform_name = match report.platform_safe_zone {
        PlatformSafeZone::Douyin => "douyin",
        PlatformSafeZone::Xiaohongshu => "xiaohongshu",
        PlatformSafeZone::TikTok => "tiktok",
        PlatformSafeZone::YouTube => "youtube",
        PlatformSafeZone::Bilibili => "bilibili",
    };

    Ok(json!({
        "ok": true,
        "asset_id": target_asset_id,
        "receipt_id": receipt_id,
        "output_path": report.output_path,
        "contact_sheet_png": report.output_path,
        "sha256": final_sha256,
        "platform": platform_name,
        "columns": report.cols,
        "rows": report.rows,
        "tile_width": final_tile_w,
        "tile_height": final_tile_h,
        "start_sec": round3(range_start),
        "end_sec": round3(effective_end),
        "width": final_width,
        "height": final_height,
        "timestamps": final_timestamps,
        "frame_timestamps": final_timestamps,
        "persisted_to": persisted
    }))
}

pub(crate) fn build_single_asset_preview_doc(asset: &MediaAssetEntry) -> TimelineDocument {
    let resolved_src = if let Some(rest) = asset.media_path.strip_prefix("@external/") {
        format!("/{rest}")
    } else {
        asset.media_path.clone()
    };
    let dur = asset.duration_sec.max(1.0);
    let kind = if asset.duration_sec <= 0.0
        && matches!(
            Path::new(&resolved_src)
                .extension()
                .and_then(|s| s.to_str())
                .and_then(MediaKind::from_extension),
            Some(MediaKind::Image)
        ) {
        ClipKind::Image { src: resolved_src }
    } else {
        ClipKind::Video {
            src: resolved_src,
            media_start: 0.0,
            muted: true,
        }
    };
    TimelineDocument {
        id: "contact-sheet-preview".to_string(),
        composition_id: "preview".to_string(),
        title: asset.display_name.clone(),
        format_version: 2,
        fps: 30,
        width: asset.width.unwrap_or(1920),
        height: asset.height.unwrap_or(1080),
        duration: dur,
        main_magnet_track_id: None,
        transitions: vec![],
        markers: vec![],
        tracks: vec![Track {
            id: "preview-v1".to_string(),
            name: "Preview".to_string(),
            hidden: false,
            muted: false,
            locked: false,
            duck_spans: vec![],
            clips: vec![Clip {
                id: format!("preview-{}", asset.asset_id),
                label: Some(asset.display_name.clone()),
                start: 0.0,
                duration: dur,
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
                kind,
            }],
        }],
    }
}

fn tool_record_observations(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let asset_id = args
        .get("asset_id")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'asset_id'"))?;
    let top_receipt_id = args
        .get("receipt_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let mark_continuous = args
        .get("mark_continuous")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let asset_receipts = dispatcher
        .media_map
        .assets
        .get(asset_id)
        .ok_or_else(|| anyhow::anyhow!("Unknown asset '{asset_id}' in MediaMap"))?
        .issued_receipts
        .clone();

    struct PendingObs {
        analysis_key: String,
        start_sec: f64,
        end_sec: f64,
        text: String,
        speaker: Option<String>,
        receipt_id: Option<String>,
    }

    let mut pending: Vec<PendingObs> = Vec::new();
    if let Some(arr) = args.get("observations").and_then(Value::as_array) {
        if arr.is_empty() {
            bail!("'observations' array cannot be empty");
        }
        for item in arr {
            let analysis_key = item
                .get("analysis_key")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("Observation item missing 'analysis_key'"))?
                .to_string();
            let start_sec = item
                .get("start_sec")
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow::anyhow!("Observation item missing 'start_sec'"))?;
            let end_sec = item
                .get("end_sec")
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow::anyhow!("Observation item missing 'end_sec'"))?;
            let text = item
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("Observation item missing 'text'"))?
                .trim()
                .to_string();
            let speaker = item
                .get("speaker")
                .and_then(Value::as_str)
                .map(String::from);
            let receipt_id = item
                .get("receipt_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or(top_receipt_id)
                .map(String::from);
            pending.push(PendingObs {
                analysis_key,
                start_sec,
                end_sec,
                text,
                speaker,
                receipt_id,
            });
        }
    } else {
        let analysis_key = args
            .get("analysis_key")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                anyhow::anyhow!("Missing 'observations' array or single 'analysis_key'")
            })?
            .to_string();
        let start_sec = args
            .get("start_sec")
            .and_then(Value::as_f64)
            .ok_or_else(|| anyhow::anyhow!("Missing 'start_sec'"))?;
        let end_sec = args
            .get("end_sec")
            .and_then(Value::as_f64)
            .ok_or_else(|| anyhow::anyhow!("Missing 'end_sec'"))?;
        let text = args
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("Missing 'text'"))?
            .trim()
            .to_string();
        let speaker = args
            .get("speaker")
            .and_then(Value::as_str)
            .map(String::from);
        pending.push(PendingObs {
            analysis_key,
            start_sec,
            end_sec,
            text,
            speaker,
            receipt_id: top_receipt_id.map(String::from),
        });
    }

    // Strict atomic validation of every observation and viewing receipt before mutating MediaMap
    for item in &pending {
        if !item.start_sec.is_finite()
            || !item.end_sec.is_finite()
            || item.start_sec < 0.0
            || item.end_sec < item.start_sec
        {
            bail!(
                "Invalid observation interval [{}, {}] for '{}'",
                item.start_sec,
                item.end_sec,
                item.analysis_key
            );
        }
        if item.text.is_empty() {
            bail!(
                "Observation text cannot be empty for '{}'",
                item.analysis_key
            );
        }

        let requires_receipt = matches!(
            item.analysis_key.as_str(),
            "visual.observation" | "screen.operations" | "product.features"
        ) || item.analysis_key.starts_with("visual.")
            || item.analysis_key.starts_with("screen.")
            || item.analysis_key.starts_with("product.");

        if requires_receipt {
            let Some(ref rcpt) = item.receipt_id else {
                bail!(
                    "Observation '{}' requires an authentic viewing receipt_id from make_contact_sheet",
                    item.analysis_key
                );
            };
            if !asset_receipts.contains(rcpt) {
                bail!(
                    "Unverified receipt_id '{rcpt}' for asset '{asset_id}' (issue a receipt via make_contact_sheet first)"
                );
            }
        }
    }

    let mut recorded_ids = Vec::with_capacity(pending.len());
    let base_idx = dispatcher.media_map.observations.len();
    for (offset, item) in pending.into_iter().enumerate() {
        let obs_id = format!(
            "obs_{}_{}",
            base_idx + offset + 1,
            short_hash_hex(&format!(
                "{asset_id}:{}:{:.3}:{}",
                item.analysis_key, item.start_sec, item.text
            ))
        );
        let span_key = item.analysis_key.clone();
        let span_start = item.start_sec;
        let span_end = item.end_sec;

        let obs = MediaObservation {
            id: obs_id.clone(),
            asset_id: asset_id.to_string(),
            analysis_key: item.analysis_key,
            start_sec: round3(item.start_sec),
            end_sec: round3(item.end_sec),
            text: item.text,
            speaker: item.speaker,
            receipt_id: item.receipt_id,
        };
        dispatcher.media_map.record_receipt_observation(obs)?;

        dispatcher.media_map.upsert_analyzed_span(
            asset_id,
            AnalyzedSpan {
                analysis_key: span_key,
                model_id: "viva-contact-sheet-verified".to_string(),
                start_sec: round3(span_start),
                end_sec: round3(span_end),
                continuous: mark_continuous,
            },
        );
        recorded_ids.push(obs_id);
    }

    let persisted = save_media_map(&dispatcher.workspace.root, &dispatcher.media_map)?;
    Ok(json!({
        "ok": true,
        "asset_id": asset_id,
        "receipt_id": top_receipt_id,
        "recorded_count": recorded_ids.len(),
        "observation_ids": recorded_ids,
        "persisted_to": persisted
    }))
}

fn tool_set_speed_curve(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let clip_id = args
        .get("clip_id")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'clip_id'"))?;
    let clear = args.get("clear").and_then(Value::as_bool).unwrap_or(false);
    let reverse = args
        .get("reverse")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let clear_conflicting = args
        .get("clear_conflicting_attrs")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let strict_playback_rate = args
        .get("strict_playback_rate")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut doc = dispatcher.workspace.load_active_timeline()?;
    let fx_cat = global_catalog();

    let mut found_clip = false;
    let mut cleared_default_playback_rate = false;
    let mut consumed_source_sec: Option<f64> = None;

    for track in &mut doc.tracks {
        for clip in &mut track.clips {
            if clip.id != clip_id {
                continue;
            }
            if track.locked {
                bail!("Track '{}' containing clip '{clip_id}' is locked", track.id);
            }
            if !matches!(clip.kind, ClipKind::Video { .. }) {
                bail!(
                    "set_speed_curve only applies to <video> clips (clip '{clip_id}' is not a video clip)"
                );
            }
            found_clip = true;

            if clear {
                clip.speed_curve = None;
                consumed_source_sec =
                    Some(round3(clip.duration * clip.playback_rate.unwrap_or(1.0)));
                break;
            }

            let mut parsed_keys: Vec<SpeedKey> = Vec::new();
            if let Some(arr) = args.get("keys").and_then(Value::as_array) {
                let mut prev_t: Option<f64> = None;
                for k in arr {
                    let t = k
                        .get("t")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| anyhow::anyhow!("Speed key missing numeric 't'"))?;
                    let rate = k
                        .get("rate")
                        .and_then(Value::as_f64)
                        .ok_or_else(|| anyhow::anyhow!("Speed key missing numeric 'rate'"))?;
                    let ease = k
                        .get("ease")
                        .and_then(Value::as_str)
                        .unwrap_or("linear")
                        .to_string();
                    if !t.is_finite() || t < 0.0 {
                        bail!("Speed key timestamp t={t} must be finite and >= 0");
                    }
                    if !rate.is_finite() || rate <= 0.0 || rate > 32.0 {
                        bail!("Speed key rate={rate} must be finite and in (0, 32]");
                    }
                    if let Some(pt) = prev_t
                        && t <= pt
                    {
                        bail!("Speed key timestamps must be strictly increasing ({t} <= {pt})");
                    }
                    if !matches!(
                        ease.as_str(),
                        "linear"
                            | "hold"
                            | "ease"
                            | "ease-in"
                            | "ease-out"
                            | "ease-in-out"
                            | "smooth"
                    ) {
                        bail!("Unsupported speed curve ease '{ease}'");
                    }
                    prev_t = Some(t);
                    parsed_keys.push(SpeedKey { t, rate, ease });
                }
            }

            if !reverse && parsed_keys.is_empty() {
                bail!("set_speed_curve requires non-empty 'keys', reverse=true, or clear=true");
            }

            // Enforce FC1807: speed curve/reverse cannot combine with audio fades
            if clip.fade_in.is_some() || clip.fade_out.is_some() {
                if clear_conflicting {
                    clip.fade_in = None;
                    clip.fade_out = None;
                } else {
                    bail!(
                        "FC1807: Clip '{clip_id}' combines speed curve/reverse with audio fades (remove fade_in/fade_out or set clear_conflicting_attrs=true)"
                    );
                }
            }

            // Enforce FC1805: speed curve cannot combine with data-playback-rate
            if let Some(rate) = clip.playback_rate {
                if clear_conflicting {
                    clip.playback_rate = None;
                } else if !strict_playback_rate && (rate - 1.0).abs() < 1e-6 {
                    // Strip redundant unity playback_rate (1.0) so FC1805 passes cleanly
                    clip.playback_rate = None;
                    cleared_default_playback_rate = true;
                } else {
                    bail!(
                        "FC1805: Clip '{clip_id}' combines data-fc-speed with data-playback-rate={rate} (set clear_conflicting_attrs=true to override)"
                    );
                }
            }

            let curve = SpeedCurve {
                version: 1,
                reverse,
                keys: parsed_keys,
            };
            consumed_source_sec = Some(round3(curve.consumed_source_duration(clip.duration)));
            clip.speed_curve = Some(curve);
            break;
        }
    }

    if !found_clip {
        bail!("Video clip '{clip_id}' not found in active timeline");
    }

    let updated_anchors = reconcile_media_map_word_anchors(&mut doc, &dispatcher.media_map);
    if updated_anchors > 0 {
        let all_assets: Vec<&MediaAssetEntry> = dispatcher.media_map.assets.values().collect();
        reconcile_anchored_track_overlaps(&mut doc, &all_assets);
    }

    let diags = doc.validate_in_workspace(&dispatcher.workspace.root, |id| fx_cat.contains(id));
    let errors: Vec<_> = diags
        .iter()
        .filter(|d| d.severity == DiagnosticSeverity::Error)
        .collect();
    if !errors.is_empty() {
        bail!(
            "set_speed_curve validation failed: {}",
            serde_json::to_string(&errors)?
        );
    }

    let default_msg = if clear {
        format!("Clear speed curve on {clip_id}")
    } else {
        format!("Set speed curve on {clip_id}")
    };
    let msg = args
        .get("commit_message")
        .and_then(Value::as_str)
        .unwrap_or(&default_msg);
    let rev = dispatcher.workspace.write_active_timeline(&doc, msg)?;

    Ok(json!({
        "ok": true,
        "clip_id": clip_id,
        "cleared": clear,
        "reverse": if clear { false } else { reverse },
        "cleared_default_playback_rate": cleared_default_playback_rate,
        "consumed_source_duration_sec": consumed_source_sec,
        "diagnostics": diags,
        "revision_id": rev.revision_id,
        "bundle_hash": rev.bundle_hash
    }))
}

fn tool_freeze_frame(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let time_sec = args
        .get("time_sec")
        .and_then(Value::as_f64)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'time_sec'"))?;
    if !time_sec.is_finite() || time_sec < 0.0 {
        bail!("time_sec must be finite and >= 0.0");
    }
    let duration_sec = args
        .get("duration_sec")
        .and_then(Value::as_f64)
        .unwrap_or(2.0);
    if !duration_sec.is_finite() || duration_sec <= 0.0 {
        bail!("duration_sec must be finite and > 0.0");
    }

    let mut doc = dispatcher.workspace.load_active_timeline()?;
    let fx_cat = global_catalog();

    let requested_clip_id = args.get("clip_id").and_then(Value::as_str);
    let requested_track_id = args.get("track_id").and_then(Value::as_str);

    let (track_idx, clip_idx) =
        find_video_clip_for_freeze(&doc, time_sec, requested_clip_id, requested_track_id)?;
    if doc.tracks[track_idx].locked {
        bail!("Track '{}' is locked", doc.tracks[track_idx].id);
    }

    let mut existing_ids: HashSet<String> = doc
        .tracks
        .iter()
        .flat_map(|t| t.clips.iter().map(|c| c.id.clone()))
        .collect();

    let orig_clip = doc.tracks[track_idx].clips[clip_idx].clone();
    let default_freeze_id = format!(
        "{}-freeze-{}",
        orig_clip.id,
        (time_sec * 1000.0).round() as i64
    );
    let freeze_clip_id = allocate_unique_id(
        args.get("freeze_clip_id")
            .and_then(Value::as_str)
            .unwrap_or(&default_freeze_id),
        &mut existing_ids,
    );

    // 1. Render full-resolution PNG still at time_sec into outputs/freezes/
    let frame = dispatcher.compositor.render_frame(
        &doc,
        time_sec,
        &CompositorOptions {
            width: doc.width,
            height: doc.height,
            show_safe_zones: false,
            project_root: Some(dispatcher.workspace.root.clone()),
        },
    );
    let freeze_rel = format!("outputs/freezes/{freeze_clip_id}.png");
    let freeze_path = dispatcher.workspace.root.join(&freeze_rel);
    save_frame_png(&frame, &freeze_path)?;
    let freeze_media_ref = format!("@project/{freeze_rel}");

    // 2. Split the video clip at time_sec, insert the <img> freeze clip, and shift downstream clips
    let eps = 1e-4;
    let local_offset = (time_sec - orig_clip.start).clamp(0.0, orig_clip.duration);
    let split_offset = round3(local_offset);
    let is_interior_split = split_offset > eps && split_offset < orig_clip.duration - eps;
    let freeze_source_time_sec = compute_clip_source_time(
        &orig_clip,
        if is_interior_split {
            split_offset
        } else {
            local_offset
        },
    );
    let orig_end = orig_clip.end();
    let freeze_dur = round3(duration_sec);

    let mut freeze_clip = Clip {
        id: freeze_clip_id.clone(),
        label: Some(format!("Freeze @ {:.2}s", time_sec)),
        start: round3(time_sec),
        duration: freeze_dur,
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
        style: orig_clip.style.clone(),
        kind: ClipKind::Image {
            src: freeze_media_ref.clone(),
        },
    };

    let mut shifted_clip_ids: Vec<String> = Vec::new();
    let mut shifted_link_groups: HashSet<String> = HashSet::new();
    let left_id: Option<String>;
    let right_id: Option<String>;

    let old_clips = std::mem::take(&mut doc.tracks[track_idx].clips);
    let mut rebuilt = Vec::with_capacity(old_clips.len() + 2);

    let mut split_right_id: Option<String> = None;

    if is_interior_split {
        // Interior split: left <video> -> freeze <img> -> right <video>
        let freeze_start = round3(orig_clip.start + split_offset);
        freeze_clip.start = freeze_start;

        let mut left = orig_clip.clone();
        left.duration = split_offset;
        left.fade_out = None;
        slice_clip_curves_for_subspan(&orig_clip, &mut left, 0.0, split_offset);

        let right_clip_id =
            allocate_unique_id(&format!("{}-after", orig_clip.id), &mut existing_ids);
        let right_dur = round3((orig_clip.duration - split_offset).max(0.0));
        let mut right = orig_clip.clone();
        right.id = right_clip_id.clone();
        right.start = round3(freeze_start + freeze_dur);
        right.duration = right_dur;
        right.link_group = None;
        right.fade_in = None;
        slice_clip_curves_for_subspan(&orig_clip, &mut right, split_offset, right_dur);

        left_id = Some(left.id.clone());
        right_id = Some(right.id.clone());
        split_right_id = Some(right.id.clone());

        for (idx, mut c) in old_clips.into_iter().enumerate() {
            if idx == clip_idx {
                rebuilt.push(left.clone());
                rebuilt.push(freeze_clip.clone());
                rebuilt.push(right.clone());
            } else {
                if c.start >= orig_end - eps {
                    c.start = round3(c.start + freeze_dur);
                    shifted_clip_ids.push(c.id.clone());
                    if let Some(ref lg) = c.link_group {
                        shifted_link_groups.insert(lg.clone());
                    }
                }
                rebuilt.push(c);
            }
        }
    } else if local_offset <= eps {
        // Insert freeze right at clip start; shift original clip + downstream clips
        let mut shifted_orig = orig_clip.clone();
        shifted_orig.start = round3(orig_clip.start + freeze_dur);
        shifted_clip_ids.push(shifted_orig.id.clone());
        if let Some(ref lg) = shifted_orig.link_group {
            shifted_link_groups.insert(lg.clone());
        }
        left_id = None;
        right_id = Some(shifted_orig.id.clone());

        let mut freeze_at_start = freeze_clip.clone();
        freeze_at_start.start = round3(orig_clip.start);

        for (idx, mut c) in old_clips.into_iter().enumerate() {
            if idx == clip_idx {
                rebuilt.push(freeze_at_start.clone());
                rebuilt.push(shifted_orig.clone());
            } else {
                if c.start >= orig_end - eps {
                    c.start = round3(c.start + freeze_dur);
                    shifted_clip_ids.push(c.id.clone());
                    if let Some(ref lg) = c.link_group {
                        shifted_link_groups.insert(lg.clone());
                    }
                }
                rebuilt.push(c);
            }
        }
    } else {
        // Insert freeze right at clip end; shift downstream clips
        left_id = Some(orig_clip.id.clone());
        right_id = None;

        let mut freeze_at_end = freeze_clip.clone();
        freeze_at_end.start = round3(orig_end);

        for (idx, mut c) in old_clips.into_iter().enumerate() {
            if idx == clip_idx {
                rebuilt.push(c);
                rebuilt.push(freeze_at_end.clone());
            } else {
                if c.start >= orig_end - eps {
                    c.start = round3(c.start + freeze_dur);
                    shifted_clip_ids.push(c.id.clone());
                    if let Some(ref lg) = c.link_group {
                        shifted_link_groups.insert(lg.clone());
                    }
                }
                rebuilt.push(c);
            }
        }
    }

    rebuilt.sort_by(|a, b| {
        a.start
            .partial_cmp(&b.start)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    doc.tracks[track_idx].clips = rebuilt;

    // Shift linked clips on other tracks
    if !shifted_link_groups.is_empty() {
        for (i, track) in doc.tracks.iter_mut().enumerate() {
            if i == track_idx || track.locked {
                continue;
            }
            for clip in &mut track.clips {
                if let Some(ref lg) = clip.link_group
                    && shifted_link_groups.contains(lg)
                {
                    clip.start = round3(clip.start + freeze_dur);
                }
            }
        }
    }

    // Update transitions: remap `from` if split, and shift transitions at or after freeze point
    for tr in &mut doc.transitions {
        if let Some(ref rid) = split_right_id
            && tr.from == orig_clip.id
        {
            tr.from = rid.clone();
        }
        if tr.start >= time_sec - eps || tr.from == split_right_id.as_deref().unwrap_or("") {
            tr.start = round3(tr.start + freeze_dur);
        }
    }

    let updated_anchors_count = reconcile_media_map_word_anchors(&mut doc, &dispatcher.media_map);
    if updated_anchors_count > 0 {
        let all_assets: Vec<&MediaAssetEntry> = dispatcher.media_map.assets.values().collect();
        reconcile_anchored_track_overlaps(&mut doc, &all_assets);
    }

    doc.recompute_duration();

    // Register the freeze still in MediaMap so it is tracked across processes
    dispatcher.media_map.assets.insert(
        freeze_clip_id.clone(),
        MediaAssetEntry {
            asset_id: freeze_clip_id.clone(),
            display_name: format!("{freeze_clip_id}.png"),
            media_path: freeze_media_ref.clone(),
            duration_sec: freeze_dur,
            width: Some(doc.width),
            height: Some(doc.height),
            words: vec![],
            analyzed_spans: vec![],
            issued_receipts: HashSet::new(),
        },
    );
    let _ = save_media_map(&dispatcher.workspace.root, &dispatcher.media_map)?;

    let diags = doc.validate_in_workspace(&dispatcher.workspace.root, |id| fx_cat.contains(id));
    let errors: Vec<_> = diags
        .iter()
        .filter(|d| d.severity == DiagnosticSeverity::Error)
        .collect();
    if !errors.is_empty() {
        bail!(
            "freeze_frame validation failed: {}",
            serde_json::to_string(&errors)?
        );
    }

    let default_msg = format!(
        "Freeze frame '{}' at {:.2}s for {:.2}s",
        orig_clip.id, time_sec, duration_sec
    );
    let msg = args
        .get("commit_message")
        .and_then(Value::as_str)
        .unwrap_or(&default_msg);
    let rev = dispatcher.workspace.write_active_timeline(&doc, msg)?;

    Ok(json!({
        "ok": true,
        "source_clip_id": orig_clip.id,
        "freeze_clip_id": freeze_clip_id,
        "freeze_png": freeze_path,
        "media_ref": freeze_media_ref,
        "time_sec": round3(time_sec),
        "source_time_sec": round3(freeze_source_time_sec),
        "duration_sec": freeze_dur,
        "width": doc.width,
        "height": doc.height,
        "split_into": {
            "left_clip_id": left_id,
            "right_clip_id": right_id
        },
        "shifted_clips": shifted_clip_ids,
        "updated_anchors_count": updated_anchors_count,
        "new_timeline_duration": doc.duration,
        "revision_id": rev.revision_id,
        "bundle_hash": rev.bundle_hash
    }))
}

fn find_video_clip_for_freeze(
    doc: &TimelineDocument,
    time_sec: f64,
    clip_id: Option<&str>,
    track_id: Option<&str>,
) -> Result<(usize, usize)> {
    let eps = 1e-4;
    if let Some(cid) = clip_id {
        for (ti, track) in doc.tracks.iter().enumerate() {
            if let Some(tid) = track_id
                && track.id != tid
            {
                continue;
            }
            if let Some((ci, clip)) = track.clips.iter().enumerate().find(|(_, c)| c.id == cid) {
                if !matches!(clip.kind, ClipKind::Video { .. }) {
                    bail!("Clip '{cid}' is not a <video> clip");
                }
                if time_sec < clip.start - eps || time_sec > clip.end() + eps {
                    bail!(
                        "time_sec ({time_sec:.3}s) is outside clip '{cid}' [{:.3}..{:.3}s]",
                        clip.start,
                        clip.end()
                    );
                }
                return Ok((ti, ci));
            }
        }
        bail!("Video clip '{cid}' not found in active timeline");
    }

    // Prefer main magnet track first when no explicit clip_id is given
    let mut track_order: Vec<usize> = Vec::with_capacity(doc.tracks.len());
    if let Some(tid) = track_id {
        if let Some(idx) = doc.tracks.iter().position(|t| t.id == tid) {
            track_order.push(idx);
        } else {
            bail!("Track '{tid}' not found");
        }
    } else {
        if let Some(ref magnet_id) = doc.main_magnet_track_id
            && let Some(idx) = doc.tracks.iter().position(|t| &t.id == magnet_id)
        {
            track_order.push(idx);
        }
        for i in 0..doc.tracks.len() {
            if !track_order.contains(&i) {
                track_order.push(i);
            }
        }
    }

    for ti in track_order {
        for (ci, clip) in doc.tracks[ti].clips.iter().enumerate() {
            if !clip.disabled
                && matches!(clip.kind, ClipKind::Video { .. })
                && time_sec >= clip.start - eps
                && time_sec <= clip.end() + eps
            {
                return Ok((ti, ci));
            }
        }
    }
    bail!("No active <video> clip found covering time_sec={time_sec:.3}s")
}

fn tool_restore_revision(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let revision_id = args
        .get("revision_id")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'revision_id'"))?;
    let save_snapshot = args
        .get("save_restore_snapshot")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let doc = dispatcher.workspace.restore_revision(revision_id)?;
    let fx_cat = global_catalog();
    let diags = doc.validate_in_workspace(&dispatcher.workspace.root, |id| fx_cat.contains(id));

    let restore_rev_id = if save_snapshot {
        let rec = dispatcher
            .workspace
            .save_revision(&doc, &format!("Restored snapshot {revision_id}"))?;
        Some(rec.revision_id)
    } else {
        None
    };

    Ok(json!({
        "ok": true,
        "restored_revision_id": revision_id,
        "restore_snapshot_id": restore_rev_id,
        "title": doc.title,
        "duration_sec": doc.duration,
        "track_count": doc.tracks.len(),
        "bundle_hash": doc.seal_bundle_hash(),
        "diagnostics": diags
    }))
}

fn tool_register_artifact(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let kind = args
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("script")
        .to_string();
    let provenance = args
        .get("provenance")
        .and_then(Value::as_str)
        .unwrap_or("mcp_agent")
        .to_string();
    let content = args.get("content").and_then(Value::as_str);

    let raw_rel_path = if let Some(p) = args.get("path").and_then(Value::as_str) {
        p.to_string()
    } else {
        let base_name = args
            .get("name")
            .or_else(|| args.get("title"))
            .or_else(|| args.get("id"))
            .and_then(Value::as_str)
            .unwrap_or("script");
        let slug = slugify(base_name.trim_end_matches(".md"));
        format!("outputs/scripts/{slug}.md")
    };

    let target_path = resolve_sandboxed_write_path(&dispatcher.workspace.root, &raw_rel_path)?;
    if let Some(body) = content {
        if let Some(parent) = target_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&target_path, body)?;
    } else if !target_path.exists() || !target_path.is_file() {
        bail!(
            "Artifact file does not exist (pass 'content' to create it): {}",
            target_path.display()
        );
    }

    let canonical_root = fs::canonicalize(&dispatcher.workspace.root)
        .unwrap_or_else(|_| dispatcher.workspace.root.clone());
    let rel_display = target_path
        .strip_prefix(&canonical_root)
        .unwrap_or(&target_path)
        .to_string_lossy()
        .replace('\\', "/");

    let stem = target_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let explicit_id = args.get("id").and_then(Value::as_str);
    let artifact_id = match explicit_id {
        Some(raw) => {
            let stripped = raw.trim().strip_prefix("artifact:").unwrap_or(raw.trim());
            if stripped.is_empty() {
                bail!("Artifact id cannot be empty");
            }
            format!("artifact:{}", slugify(stripped))
        }
        None => format!("artifact:{}", slugify(stem)),
    };

    let title = args
        .get("title")
        .and_then(Value::as_str)
        .map(String::from)
        .unwrap_or_else(|| stem.to_string());
    let size_bytes = fs::metadata(&target_path).map(|m| m.len()).unwrap_or(0);

    let entry = ProjectArtifactEntry {
        artifact_id: artifact_id.clone(),
        kind: kind.clone(),
        title: title.clone(),
        path: rel_display.clone(),
        provenance: provenance.clone(),
        created_unix: unix_timestamp_now(),
        size_bytes,
    };

    let mut reg = load_artifacts(&dispatcher.workspace.root);
    reg.artifacts.insert(artifact_id.clone(), entry);
    let reg_path = save_artifacts(&dispatcher.workspace.root, &reg)?;

    Ok(json!({
        "ok": true,
        "artifact_id": artifact_id,
        "kind": kind,
        "title": title,
        "path": rel_display,
        "absolute_path": target_path,
        "size_bytes": size_bytes,
        "provenance": provenance,
        "registry_path": reg_path
    }))
}

fn tool_check_determinism(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let doc = dispatcher.workspace.load_active_timeline()?;
    let width = args
        .get("width")
        .and_then(Value::as_u64)
        .unwrap_or(320)
        .clamp(64, 1920) as u32;
    let height = args
        .get("height")
        .and_then(Value::as_u64)
        .unwrap_or(180)
        .clamp(36, 1080) as u32;
    let pixel_tolerance = args
        .get("pixel_tolerance")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .max(0.0);
    let clip_id = args.get("clip_id").and_then(Value::as_str);

    let (span_start, span_end) = if let Some(cid) = clip_id {
        let clip = doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == cid)
            .ok_or_else(|| anyhow::anyhow!("Clip '{cid}' not found in active timeline"))?;
        (clip.start, (clip.end() - 1e-3).max(clip.start))
    } else {
        (0.0, (doc.duration - 1e-3).max(0.0))
    };

    let forward_times: Vec<f64> =
        if let Some(arr) = args.get("timestamps").and_then(Value::as_array) {
            let mut parsed = Vec::with_capacity(arr.len());
            for v in arr {
                let t = v
                    .as_f64()
                    .ok_or_else(|| anyhow::anyhow!("timestamps must contain numbers"))?;
                if !t.is_finite() || t < 0.0 {
                    bail!("Invalid timestamp {t} in check_determinism");
                }
                parsed.push(round3(t));
            }
            if parsed.is_empty() {
                bail!("timestamps array cannot be empty");
            }
            parsed
        } else {
            let count = args
                .get("sample_count")
                .and_then(Value::as_u64)
                .unwrap_or(5)
                .clamp(2, 16) as usize;
            sample_timestamps(span_start, span_end, count)
        };

    let shuffled_indices = deterministic_shuffled_order(forward_times.len());
    let shuffled_times: Vec<f64> = shuffled_indices.iter().map(|&i| forward_times[i]).collect();

    let opts = CompositorOptions {
        width,
        height,
        show_safe_zones: false,
        project_root: Some(dispatcher.workspace.root.clone()),
    };

    // Pass 1: Canonical forward order on shared compositor
    let pass1: Vec<RgbaFrame> = forward_times
        .iter()
        .map(|&t| dispatcher.compositor.render_frame(&doc, t, &opts))
        .collect();

    // Pass 2: Shuffled order on shared compositor (verifies stateful cache determinism)
    let mut pass2_by_idx: Vec<Option<RgbaFrame>> = vec![None; forward_times.len()];
    for &idx in &shuffled_indices {
        let frame = dispatcher
            .compositor
            .render_frame(&doc, forward_times[idx], &opts);
        pass2_by_idx[idx] = Some(frame);
    }

    // Pass 3: Shuffled order on a cold RouteCCompositor instance
    let cold_compositor = RouteCCompositor::new();
    let mut pass3_by_idx: Vec<Option<RgbaFrame>> = vec![None; forward_times.len()];
    for &idx in &shuffled_indices {
        let frame = cold_compositor.render_frame(&doc, forward_times[idx], &opts);
        pass3_by_idx[idx] = Some(frame);
    }

    let mut max_channel_diff = 0_u8;
    let mut mismatches = Vec::new();

    for (idx, &t) in forward_times.iter().enumerate() {
        let f1 = &pass1[idx];
        let f2 = pass2_by_idx[idx].as_ref().expect("pass2 frame");
        let f3 = pass3_by_idx[idx].as_ref().expect("pass3 frame");

        for (label, other) in [("shuffled_warm", f2), ("shuffled_cold", f3)] {
            let ch_diff = max_frame_channel_diff(f1, other);
            if ch_diff > max_channel_diff {
                max_channel_diff = ch_diff;
            }
            let tile_diffs = compare_frames_tile_diff(f1, other, pixel_tolerance);
            if (ch_diff as f64) > pixel_tolerance || !tile_diffs.is_empty() {
                mismatches.push(json!({
                    "code": "FC3006",
                    "severity": "error",
                    "pass": label,
                    "timestamp_sec": t,
                    "max_channel_diff": ch_diff,
                    "changed_tiles": tile_diffs
                }));
            }
        }
    }

    let deterministic = mismatches.is_empty();
    Ok(json!({
        "deterministic": deterministic,
        "diagnostic_code": if deterministic { Value::Null } else { json!("FC3006") },
        "clip_id": clip_id,
        "bundle_hash": doc.seal_bundle_hash(),
        "width": width,
        "height": height,
        "samples_checked": forward_times.len(),
        "forward_order": forward_times,
        "shuffled_order": shuffled_times,
        "max_channel_diff": max_channel_diff,
        "mismatches": mismatches
    }))
}

fn deterministic_shuffled_order(n: usize) -> Vec<usize> {
    if n <= 1 {
        return (0..n).collect();
    }
    let mut indices: Vec<usize> = (0..n).collect();
    // Deterministic Fisher-Yates permutation using fixed LCG seed
    let mut state: u64 = 0x5EED_FC30_0612_3457;
    for i in (1..n).rev() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = ((state >> 33) as usize) % (i + 1);
        indices.swap(i, j);
    }
    // Guarantee the shuffled order differs from forward order when n >= 2
    if indices.iter().enumerate().all(|(i, &v)| i == v) {
        indices.reverse();
    }
    indices
}

fn max_frame_channel_diff(a: &RgbaFrame, b: &RgbaFrame) -> u8 {
    if a.width != b.width || a.height != b.height || a.data.len() != b.data.len() {
        return 255;
    }
    a.data
        .iter()
        .zip(b.data.iter())
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

fn clip_media_source(clip: &Clip) -> Option<(&str, f64)> {
    match &clip.kind {
        ClipKind::Video {
            src, media_start, ..
        } => Some((src.as_str(), *media_start)),
        ClipKind::Audio { src, media_start } => Some((src.as_str(), *media_start)),
        ClipKind::Image { src } => Some((src.as_str(), 0.0)),
        ClipKind::Component { .. } => None,
    }
}

fn merge_intervals(mut intervals: Vec<(f64, f64)>, gap: f64) -> Vec<(f64, f64)> {
    intervals.retain(|(s, e)| s.is_finite() && e.is_finite() && *e > *s + 1e-6);
    intervals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut()
            && s <= last.1 + gap
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    merged
}

fn subtract_intervals(start: f64, end: f64, cuts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut kept = Vec::new();
    let mut cursor = start;
    for &(cs, ce) in cuts {
        if ce <= cursor {
            continue;
        }
        if cs >= end {
            break;
        }
        if cs > cursor + 1e-4 {
            kept.push((cursor, cs.min(end)));
        }
        cursor = cursor.max(ce);
        if cursor >= end - 1e-4 {
            break;
        }
    }
    if cursor < end - 1e-4 {
        kept.push((cursor, end));
    }
    kept
}

fn ripple_compact_track(track: &mut Track) {
    track.clips.sort_by(|a, b| {
        a.start
            .partial_cmp(&b.start)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut cursor = 0.0;
    for clip in &mut track.clips {
        clip.start = round3(cursor);
        cursor += clip.duration;
    }
}

fn allocate_unique_id(base: &str, existing: &mut HashSet<String>) -> String {
    if existing.insert(base.to_string()) {
        return base.to_string();
    }
    let mut idx = 2usize;
    loop {
        let candidate = format!("{base}-{idx}");
        if existing.insert(candidate.clone()) {
            return candidate;
        }
        idx += 1;
    }
}

fn sample_timestamps(start: f64, end: f64, count: usize) -> Vec<f64> {
    if count <= 1 || (end - start).abs() < 1e-6 {
        return vec![round3(start); count.max(1)];
    }
    let span = end - start;
    (0..count)
        .map(|i| {
            let frac = (i as f64) / ((count - 1) as f64);
            round3(start + frac * span)
        })
        .collect()
}

pub(crate) fn slugify(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "item".to_string()
    } else {
        trimmed
    }
}

pub(crate) fn short_hash_hex(input: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in input.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")[..8].to_string()
}

pub(crate) fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

pub(crate) fn unix_timestamp_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp_server::{VivaMcpDispatcher, handle_mcp_jsonrpc_message};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn unique_project_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "viva-mcp-editorial-{label}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp project dir");
        dir
    }

    fn write_test_png(path: &Path, width: u32, height: u32) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let frame = RgbaFrame::new_solid(width, height, [42, 130, 210, 255]);
        save_frame_png(&frame, path).expect("write test png");
    }

    fn write_test_wav(path: &Path, duration_sec: u32) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let sample_rate: u32 = 16_000;
        let channels: u16 = 1;
        let bits_per_sample: u16 = 16;
        let byte_rate: u32 = sample_rate * (channels as u32) * (bits_per_sample as u32 / 8);
        let block_align: u16 = channels * (bits_per_sample / 8);
        let data_size: u32 = byte_rate * duration_sec;
        let riff_size: u32 = 36 + data_size;

        let mut buf = Vec::with_capacity((44 + data_size) as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_size.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16_u32.to_le_bytes());
        buf.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&bits_per_sample.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_size.to_le_bytes());
        buf.resize(buf.len() + data_size as usize, 0u8);
        fs::write(path, buf).expect("write test wav");
    }

    #[test]
    fn test_mcp_server_exposes_all_35_tools_and_jsonrpc_framing() {
        let root = unique_project_dir("jsonrpc");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        let tools = VivaMcpDispatcher::list_tools();
        assert_eq!(
            tools.len(),
            35,
            "Expected 14 core + 12 editorial + 9 Flova-parity workflow = 35 tools"
        );
        let names: HashSet<&str> = tools.iter().map(|t| t.name).collect();
        assert_eq!(names.len(), 35, "All 35 MCP tool names must be unique");
        for required in [
            "get_project_context",
            "import_local_media",
            "list_project_items",
            "get_transcript",
            "apply_speech_edit",
            "apply_voice_ducking",
            "make_contact_sheet",
            "record_observations",
            "set_speed_curve",
            "freeze_frame",
            "restore_revision",
            "register_artifact",
            "check_determinism",
            "list_model_capabilities",
            "request_analysis",
            "process_media",
            "capture_frames",
            "plan_speech_edit",
            "manage_sequences",
            "write_project_information",
            "set_clip_overrides",
            "git_pack",
        ] {
            assert!(names.contains(required), "Missing expected tool {required}");
        }

        // Notification (no id) returns None
        assert!(
            handle_mcp_jsonrpc_message(
                &mut mcp,
                &json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
            )
            .is_none()
        );

        let init = handle_mcp_jsonrpc_message(
            &mut mcp,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
        )
        .unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2025-11-25");

        let list = handle_mcp_jsonrpc_message(
            &mut mcp,
            &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        )
        .unwrap();
        assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 35);

        let call = handle_mcp_jsonrpc_message(
            &mut mcp,
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "check_determinism", "arguments": { "sample_count": 3 } }
            }),
        )
        .unwrap();
        assert_eq!(call["result"]["isError"], false);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_import_contact_sheet_receipt_observations_and_cross_process_persistence() {
        let root = unique_project_dir("mediamap-flow");
        let ext_dir = unique_project_dir("external-media");

        let proj_png = root.join("media/hero-card.png");
        write_test_png(&proj_png, 320, 180);

        let ext_wav = ext_dir.join("voiceover.wav");
        write_test_wav(&ext_wav, 2);

        // Process 1: import both @project and @external media
        {
            let mut mcp1 = VivaMcpDispatcher::open(&root).expect("open process 1");
            let imp_png = mcp1
                .call_tool(
                    "import_local_media",
                    &json!({ "path": "media/hero-card.png", "asset_id": "hero-card" }),
                )
                .expect("import project png");
            assert_eq!(imp_png["media_ref"], "@project/media/hero-card.png");
            assert_eq!(imp_png["width"], 320);
            assert_eq!(imp_png["height"], 180);
            assert_eq!(imp_png["media_kind"], "image");

            let imp_wav = mcp1
                .call_tool(
                    "import_local_media",
                    &json!({ "path": ext_wav.to_string_lossy(), "asset_id": "vo-01" }),
                )
                .expect("import external wav");
            assert!(
                imp_wav["media_ref"]
                    .as_str()
                    .unwrap()
                    .starts_with("@external/")
            );
            assert_eq!(imp_wav["media_kind"], "audio");
            assert_eq!(imp_wav["probe_method"], "avurlasset_native");
            assert!((imp_wav["duration_sec"].as_f64().unwrap() - 2.0).abs() < 0.05);
            assert!(media_map_path(&root).exists());
        }

        // Process 2: reload MediaMap from .viva/media-map.json and render contact sheet
        let receipt_id: String;
        {
            let mut mcp2 = VivaMcpDispatcher::open(&root).expect("open process 2");
            assert!(mcp2.media_map.assets.contains_key("hero-card"));
            assert!(mcp2.media_map.assets.contains_key("vo-01"));

            let sheet = mcp2
                .call_tool(
                    "make_contact_sheet",
                    &json!({
                        "asset_id": "hero-card",
                        "platform": "douyin",
                        "columns": 2,
                        "rows": 2
                    }),
                )
                .expect("make_contact_sheet failed");
            receipt_id = sheet["receipt_id"].as_str().unwrap().to_string();
            assert!(receipt_id.starts_with("rcpt_"));
            assert_eq!(sheet["platform"], "douyin");
            assert_eq!(sheet["sha256"].as_str().unwrap().len(), 64);
            assert_eq!(sheet["timestamps"].as_array().unwrap().len(), 4);
            assert_eq!(sheet["frame_timestamps"].as_array().unwrap().len(), 4);
            let png_path = PathBuf::from(sheet["output_path"].as_str().unwrap());
            assert_eq!(
                PathBuf::from(sheet["contact_sheet_png"].as_str().unwrap()),
                png_path
            );
            assert!(png_path.exists());
            assert!(
                png_path
                    .to_string_lossy()
                    .contains("outputs/contact-sheets")
            );
            assert_eq!(
                viva_image::image_dimensions(&png_path).unwrap(),
                (
                    sheet["width"].as_u64().unwrap() as u32,
                    sheet["height"].as_u64().unwrap() as u32
                )
            );
        }

        // Process 3: verify receipt gate on visual.observation, screen.operations, product.features
        {
            let mut mcp3 = VivaMcpDispatcher::open(&root).expect("open process 3");

            // Reject missing receipt_id
            assert!(
                mcp3.call_tool(
                    "record_observations",
                    &json!({
                        "asset_id": "hero-card",
                        "analysis_key": "visual.observation",
                        "start_sec": 0.0,
                        "end_sec": 1.0,
                        "text": "Blue studio title background"
                    })
                )
                .is_err()
            );

            // Reject forged receipt_id for product.features
            assert!(
                mcp3.call_tool(
                    "record_observations",
                    &json!({
                        "asset_id": "hero-card",
                        "receipt_id": "rcpt_forged_999999",
                        "analysis_key": "product.features",
                        "start_sec": 0.0,
                        "end_sec": 1.0,
                        "text": "Unverified product claim"
                    })
                )
                .is_err()
            );

            // Accept authentic receipt_id for all three guarded keys
            let rec = mcp3
                .call_tool(
                    "record_observations",
                    &json!({
                        "asset_id": "hero-card",
                        "receipt_id": receipt_id,
                        "mark_continuous": true,
                        "observations": [
                            {
                                "analysis_key": "visual.observation",
                                "start_sec": 0.0,
                                "end_sec": 0.5,
                                "text": "Cobalt hero background card"
                            },
                            {
                                "analysis_key": "screen.operations",
                                "start_sec": 0.2,
                                "end_sec": 0.8,
                                "text": "Opens Viva timeline inspector"
                            },
                            {
                                "analysis_key": "product.features",
                                "start_sec": 0.5,
                                "end_sec": 1.0,
                                "text": "Route-C 120Hz Metal compositor"
                            }
                        ]
                    }),
                )
                .expect("authentic receipt observations must succeed");
            assert_eq!(rec["recorded_count"], 3);

            let q = mcp3
                .call_tool(
                    "query_media_map",
                    &json!({
                        "asset_id": "hero-card",
                        "analysis_key": "product.features",
                        "text_contains": "Metal"
                    }),
                )
                .unwrap();
            assert_eq!(q["truth"], "proven-true");
            assert_eq!(q["matches"].as_array().unwrap().len(), 1);
        }

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&ext_dir);
    }

    #[test]
    fn test_voice_ducking_freeze_frame_and_speed_curve_fc1805_fc1807() {
        let root = unique_project_dir("editorial-ops");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");
        fs::create_dir_all(root.join("media")).unwrap();
        fs::write(root.join("media/opening-aroll.mp4"), b"demo-aroll").unwrap();
        fs::write(root.join("media/product-closeup.mp4"), b"demo-broll").unwrap();

        // 1. Voice ducking onto bgm-1
        let duck = mcp
            .call_tool(
                "apply_voice_ducking",
                &json!({
                    "bgm_track_id": "bgm-1",
                    "duck_gain": 0.22,
                    "pad_before_sec": 0.1,
                    "pad_after_sec": 0.2
                }),
            )
            .expect("apply_voice_ducking failed");
        assert_eq!(duck["bgm_track_id"], "bgm-1");
        assert_eq!(duck["span_count"], 1);
        assert_eq!(duck["spans"][0]["gain"], 0.22);
        let html_after_duck = mcp.call_tool("read_timeline_html", &json!({})).unwrap();
        assert!(
            html_after_duck["html"]
                .as_str()
                .unwrap()
                .contains("data-fc-duck=")
        );

        // 2. Freeze frame on shot-a at t=2.0s for 1.5s
        let freeze = mcp
            .call_tool(
                "freeze_frame",
                &json!({
                    "time_sec": 2.0,
                    "duration_sec": 1.5,
                    "clip_id": "shot-a"
                }),
            )
            .expect("freeze_frame failed");
        assert_eq!(freeze["width"], 1920);
        assert_eq!(freeze["height"], 1080);
        assert_eq!(freeze["split_into"]["left_clip_id"], "shot-a");
        assert_eq!(freeze["split_into"]["right_clip_id"], "shot-a-after");
        assert!((freeze["new_timeline_duration"].as_f64().unwrap() - 16.5).abs() < 1e-3);
        let freeze_png = PathBuf::from(freeze["freeze_png"].as_str().unwrap());
        assert!(freeze_png.exists());
        assert!(freeze_png.to_string_lossy().contains("outputs/freezes"));
        assert_eq!(
            viva_image::image_dimensions(&freeze_png).unwrap(),
            (1920, 1080)
        );

        let doc = mcp.workspace.load_active_timeline().unwrap();
        let v1 = doc.tracks.iter().find(|t| t.id == "video-1").unwrap();
        let shot_b = v1.clips.iter().find(|c| c.id == "shot-b").unwrap();
        assert!(
            (shot_b.start - 6.5).abs() < 1e-3,
            "shot-b must shift by +1.5s"
        );
        let shot_c = v1.clips.iter().find(|c| c.id == "shot-c").unwrap();
        assert!(
            (shot_c.start - 13.0).abs() < 1e-3,
            "shot-c must shift by +1.5s"
        );

        // 3. Set speed curve on shot-b (clears default 1.0 playback_rate and validates cleanly)
        let sc = mcp
            .call_tool(
                "set_speed_curve",
                &json!({
                    "clip_id": "shot-b",
                    "reverse": false,
                    "keys": [
                        { "t": 0.0, "rate": 1.0, "ease": "linear" },
                        { "t": 3.0, "rate": 2.0, "ease": "ease" },
                        { "t": 6.5, "rate": 1.0, "ease": "linear" }
                    ]
                }),
            )
            .expect("set_speed_curve on shot-b failed");
        assert_eq!(sc["cleared_default_playback_rate"], true);
        assert!(sc["consumed_source_duration_sec"].as_f64().unwrap() > 6.5);

        let lint = mcp.call_tool("lint_and_validate", &json!({})).unwrap();
        assert_eq!(lint["valid"], true);
        assert_eq!(lint["error_count"], 0);

        // Clear speed curve
        let cleared = mcp
            .call_tool(
                "set_speed_curve",
                &json!({ "clip_id": "shot-b", "clear": true }),
            )
            .expect("clear speed curve");
        assert_eq!(cleared["cleared"], true);

        // 4. Verify FC1805 (non-unity playback_rate conflict) and FC1807 (audio fade conflict)
        let mut mut_doc = mcp.workspace.load_active_timeline().unwrap();
        for track in &mut mut_doc.tracks {
            for clip in &mut track.clips {
                if clip.id == "shot-b" {
                    clip.playback_rate = Some(1.5);
                }
                if clip.id == "shot-c" {
                    clip.fade_in = Some(0.5);
                }
            }
        }
        mcp.workspace
            .write_active_timeline(&mut_doc, "Inject FC1805/FC1807 fixtures")
            .unwrap();

        let err_1805 = mcp
            .call_tool(
                "set_speed_curve",
                &json!({ "clip_id": "shot-b", "reverse": true }),
            )
            .expect_err("Expected FC1805 conflict");
        assert!(err_1805.to_string().contains("FC1805"));

        let err_1807 = mcp
            .call_tool(
                "set_speed_curve",
                &json!({ "clip_id": "shot-c", "reverse": true }),
            )
            .expect_err("Expected FC1807 conflict");
        assert!(err_1807.to_string().contains("FC1807"));

        // Non-video clip must be rejected
        assert!(
            mcp.call_tool(
                "set_speed_curve",
                &json!({ "clip_id": "bgm-main", "reverse": true })
            )
            .is_err()
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_transcript_speech_edit_restore_artifact_listing_and_determinism() {
        let root = unique_project_dir("speech-and-meta");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        let init_revs = mcp.call_tool("list_revisions", &json!({})).unwrap();
        let initial_rev_id = init_revs["revisions"][0]["revision_id"]
            .as_str()
            .unwrap()
            .to_string();
        let initial_hash = init_revs["revisions"][0]["bundle_hash"]
            .as_str()
            .unwrap()
            .to_string();

        // 1. get_transcript with include_words true & false
        let tr_with = mcp
            .call_tool(
                "get_transcript",
                &json!({ "asset_id": "aroll-01", "include_words": true }),
            )
            .expect("get_transcript include_words=true");
        assert_eq!(tr_with["words"].as_array().unwrap().len(), 3);
        assert_eq!(tr_with["word_count"], 3);

        let tr_without = mcp
            .call_tool(
                "get_transcript",
                &json!({ "asset_id": "aroll-01", "include_words": false }),
            )
            .expect("get_transcript include_words=false");
        assert!(tr_without.get("words").is_none());
        assert_eq!(tr_without["word_count"], 3);

        // 2. apply_speech_edit: cut word w2 + interior range [2.0, 3.0] + magnet ripple compaction
        let edit = mcp
            .call_tool(
                "apply_speech_edit",
                &json!({
                    "track_id": "video-1",
                    "asset_id": "aroll-01",
                    "word_ids": ["w2"],
                    "cut_ranges": [{ "start_sec": 2.0, "end_sec": 3.0 }],
                    "apply_magnet": true
                }),
            )
            .expect("apply_speech_edit failed");
        assert_eq!(edit["magnet_applied"], true);
        assert!(edit["clips_after"].as_u64().unwrap() > edit["clips_before"].as_u64().unwrap());
        assert!(edit["total_removed_sec"].as_f64().unwrap() >= 1.49);
        let lint = mcp.call_tool("lint_and_validate", &json!({})).unwrap();
        assert_eq!(lint["valid"], true);
        assert_eq!(lint["error_count"], 0);

        // 3. restore_revision back to initial snapshot
        let restored = mcp
            .call_tool(
                "restore_revision",
                &json!({ "revision_id": initial_rev_id }),
            )
            .expect("restore_revision failed");
        assert_eq!(restored["bundle_hash"], initial_hash);
        assert!((restored["duration_sec"].as_f64().unwrap() - 15.0).abs() < 1e-3);

        // 4. register_artifact + list_project_items across all 4 categories
        let art = mcp
            .call_tool(
                "register_artifact",
                &json!({
                    "name": "launch-storyboard",
                    "kind": "storyboard",
                    "title": "Viva Launch Storyboard",
                    "content": "# Storyboard\n- Shot A: Opening hook\n- Shot B: CoreAI demo\n"
                }),
            )
            .expect("register_artifact failed");
        assert_eq!(art["artifact_id"], "artifact:launch-storyboard");
        assert!(root.join("outputs/scripts/launch-storyboard.md").is_file());

        let listed = mcp
            .call_tool("list_project_items", &json!({ "kind": "all" }))
            .expect("list_project_items failed");
        assert!(listed["counts"]["asset"].as_u64().unwrap() >= 2);
        assert!(listed["counts"]["sequence"].as_u64().unwrap() >= 1);
        assert!(listed["counts"]["component"].as_u64().unwrap() >= 1);
        assert!(listed["counts"]["artifact"].as_u64().unwrap() >= 1);

        let only_art = mcp
            .call_tool("list_project_items", &json!({ "kind": "artifact" }))
            .expect("list_project_items artifact filter");
        assert_eq!(only_art["items"][0]["id"], "artifact:launch-storyboard");

        // 5. check_determinism (FC3006)
        let det_tl = mcp
            .call_tool("check_determinism", &json!({ "sample_count": 5 }))
            .expect("check_determinism timeline");
        assert_eq!(det_tl["deterministic"], true);
        assert!(det_tl["diagnostic_code"].is_null());
        assert_eq!(det_tl["max_channel_diff"], 0);
        assert_ne!(det_tl["forward_order"], det_tl["shuffled_order"]);

        let det_clip = mcp
            .call_tool(
                "check_determinism",
                &json!({ "clip_id": "shot-a", "sample_count": 4 }),
            )
            .expect("check_determinism clip");
        assert_eq!(det_clip["deterministic"], true);
        assert_eq!(det_clip["clip_id"], "shot-a");

        // 6. Verify MP4 atom probing + missing/unsupported media rejection
        let synth_mp4 = root.join("media/synth-clip.mp4");
        write_minimal_mp4(&synth_mp4, 1280, 720, 4500);
        let imp_mp4 = mcp
            .call_tool(
                "import_local_media",
                &json!({ "path": "media/synth-clip.mp4", "asset_id": "synth-mp4" }),
            )
            .expect("import minimal mp4");
        assert_eq!(imp_mp4["media_ref"], "@project/media/synth-clip.mp4");
        assert_eq!(imp_mp4["media_kind"], "video");
        assert_eq!(imp_mp4["width"], 1280);
        assert_eq!(imp_mp4["height"], 720);
        assert!((imp_mp4["duration_sec"].as_f64().unwrap() - 4.5).abs() < 0.05);

        let bad_txt = root.join("media/notes.txt");
        fs::write(&bad_txt, "not a media file").unwrap();
        assert!(
            mcp.call_tool("import_local_media", &json!({ "path": "media/notes.txt" }))
                .is_err()
        );
        assert!(
            mcp.call_tool(
                "import_local_media",
                &json!({ "path": "media/does-not-exist.mp4" })
            )
            .is_err()
        );

        let _ = fs::remove_dir_all(&root);
    }

    fn iso_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let size = (8 + payload.len()) as u32;
        let mut out = Vec::with_capacity(size as usize);
        out.extend_from_slice(&size.to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out
    }

    fn write_minimal_mp4(path: &Path, width: u32, height: u32, duration_ms: u32) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut mvhd = vec![0u8; 100];
        // version = 0, timescale = 1000 at bytes 12..16, duration at 16..20
        mvhd[12..16].copy_from_slice(&1000_u32.to_be_bytes());
        mvhd[16..20].copy_from_slice(&duration_ms.to_be_bytes());

        let mut tkhd = vec![0u8; 84];
        // version = 0, width fixed 16.16 at 76..80, height fixed 16.16 at 80..84
        tkhd[76..80].copy_from_slice(&(width << 16).to_be_bytes());
        tkhd[80..84].copy_from_slice(&(height << 16).to_be_bytes());

        let trak = iso_box(b"trak", &iso_box(b"tkhd", &tkhd));
        let mut moov_body = iso_box(b"mvhd", &mvhd);
        moov_body.extend_from_slice(&trak);
        let moov = iso_box(b"moov", &moov_body);

        let mut mp4 = iso_box(b"ftyp", b"isom\x00\x00\x02\x00isommp41");
        mp4.extend_from_slice(&moov);
        fs::write(path, mp4).expect("write minimal mp4");
    }

    #[test]
    fn test_make_contact_sheet_honors_subrange_and_tile_dimensions() {
        let root = unique_project_dir("contact-sheet-range-tile");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        // Create two visually distinct PNGs: red (0..3s) and blue (3..6s)
        let red_png = root.join("media/red-half.png");
        let blue_png = root.join("media/blue-half.png");
        fs::create_dir_all(red_png.parent().unwrap()).unwrap();
        save_frame_png(
            &RgbaFrame::new_solid(320, 180, [225, 25, 25, 255]),
            &red_png,
        )
        .unwrap();
        save_frame_png(
            &RgbaFrame::new_solid(320, 180, [25, 70, 230, 255]),
            &blue_png,
        )
        .unwrap();

        let doc = TimelineDocument {
            id: "range-sheet-doc".to_string(),
            composition_id: "main".to_string(),
            title: "Sub-Range Contact Sheet Test".to_string(),
            format_version: 2,
            fps: 30,
            width: 640,
            height: 360,
            duration: 6.0,
            main_magnet_track_id: Some("video-1".to_string()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "video-1".to_string(),
                name: "Main".to_string(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![
                    Clip {
                        id: "red-clip".to_string(),
                        label: Some("Red".to_string()),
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
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Image {
                            src: "@project/media/red-half.png".to_string(),
                        },
                    },
                    Clip {
                        id: "blue-clip".to_string(),
                        label: Some("Blue".to_string()),
                        start: 3.0,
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
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Image {
                            src: "@project/media/blue-half.png".to_string(),
                        },
                    },
                ],
            }],
        };
        mcp.workspace
            .write_active_timeline(&doc, "Two-color 6s timeline")
            .unwrap();

        // 1. Sub-range [3.5, 5.5] (blue half) with custom tile_width=160, tile_height=90
        let blue_sheet = mcp
            .call_tool(
                "make_contact_sheet",
                &json!({
                    "platform": "youtube",
                    "columns": 2,
                    "rows": 2,
                    "start_sec": 3.5,
                    "end_sec": 5.5,
                    "tile_width": 160,
                    "tile_height": 90,
                    "output_name": "blue-subrange"
                }),
            )
            .expect("make_contact_sheet sub-range failed");

        assert_eq!(blue_sheet["ok"], true);
        assert_eq!(blue_sheet["tile_width"], 160);
        assert_eq!(blue_sheet["tile_height"], 90);
        assert_eq!(blue_sheet["start_sec"], 3.5);
        assert_eq!(blue_sheet["end_sec"], 5.5);
        // 2 * 160 + 3 * 4 = 332, 2 * 90 + 3 * 4 = 192
        assert_eq!(blue_sheet["width"], 332);
        assert_eq!(blue_sheet["height"], 192);

        let blue_ts: Vec<f64> = blue_sheet["timestamps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(blue_ts, vec![3.5, 4.0, 4.5, 5.0]);
        assert_eq!(blue_sheet["frame_timestamps"], blue_sheet["timestamps"]);

        let blue_png_out = PathBuf::from(blue_sheet["output_path"].as_str().unwrap());
        assert_eq!(
            viva_image::image_dimensions(&blue_png_out).unwrap(),
            (332, 192)
        );
        assert_eq!(
            blue_sheet["sha256"].as_str().unwrap(),
            compute_asset_sha256(&blue_png_out).unwrap()
        );

        // Sample center pixel of tile (0, 0) in blue sub-range sheet -> must be blue-dominant
        let blue_img = viva_image::open(&blue_png_out).unwrap().to_rgba8();
        let bp = blue_img.get_pixel(4 + 80, 4 + 45).0;
        assert!(
            bp[2] > bp[0].saturating_add(80),
            "Expected blue-dominant tile in [3.5, 5.5] sub-range sheet, got RGBA {bp:?}"
        );

        // 2. Sub-range [0.0, 2.0] (red half) -> tile center must be red-dominant
        let red_sheet = mcp
            .call_tool(
                "make_contact_sheet",
                &json!({
                    "platform": "youtube",
                    "columns": 2,
                    "rows": 2,
                    "start_sec": 0.0,
                    "end_sec": 2.0,
                    "tile_width": 160,
                    "tile_height": 90,
                    "output_name": "red-subrange"
                }),
            )
            .expect("make_contact_sheet red sub-range failed");
        let red_ts: Vec<f64> = red_sheet["timestamps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(red_ts, vec![0.0, 0.5, 1.0, 1.5]);
        let red_png_out = PathBuf::from(red_sheet["output_path"].as_str().unwrap());
        let red_img = viva_image::open(&red_png_out).unwrap().to_rgba8();
        let rp = red_img.get_pixel(4 + 80, 4 + 45).0;
        assert!(
            rp[0] > rp[2].saturating_add(80),
            "Expected red-dominant tile in [0.0, 2.0] sub-range sheet, got RGBA {rp:?}"
        );

        // 3. Reject invalid bounds (end_sec <= start_sec, start_sec >= duration)
        assert!(
            mcp.call_tool(
                "make_contact_sheet",
                &json!({ "start_sec": 4.0, "end_sec": 3.0 })
            )
            .is_err()
        );
        assert!(
            mcp.call_tool(
                "make_contact_sheet",
                &json!({ "start_sec": 9.0, "end_sec": 10.0 })
            )
            .is_err()
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_freeze_frame_preserves_nonlinear_speed_curve_and_volume_envelope() {
        let root = unique_project_dir("freeze-nonlinear-curves");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        let orig_curve = SpeedCurve {
            version: 1,
            reverse: false,
            keys: vec![
                SpeedKey {
                    t: 0.0,
                    rate: 1.0,
                    ease: "ease-in-out".to_string(),
                },
                SpeedKey {
                    t: 4.0,
                    rate: 3.0,
                    ease: "linear".to_string(),
                },
            ],
        };
        let orig_vol = viva_timeline::VolumeEnvelope {
            version: 1,
            points: vec![
                viva_timeline::VolumePoint { t: 0.0, gain: 0.2 },
                viva_timeline::VolumePoint { t: 4.0, gain: 1.0 },
            ],
        };

        // 1. Forward ease-in-out SpeedCurve + VolumeEnvelope split at t=1.5s
        let mut doc = TimelineDocument::default_demo("Freeze Nonlinear Curve Test");
        doc.width = 320;
        doc.height = 180;
        doc.fps = 15;
        doc.transitions.clear();
        doc.tracks = vec![Track {
            id: "video-1".to_string(),
            name: "Main Video".to_string(),
            hidden: false,
            muted: false,
            locked: false,
            duck_spans: vec![],
            clips: vec![Clip {
                id: "shot-ramp".to_string(),
                label: Some("Ramp Shot".to_string()),
                start: 0.0,
                duration: 4.0,
                playback_rate: None,
                volume: None,
                fade_in: None,
                fade_out: None,
                disabled: false,
                link_group: None,
                anchor_start: None,
                anchor_end: None,
                speed_curve: Some(orig_curve.clone()),
                volume_envelope: Some(orig_vol.clone()),
                effects: vec![],
                style: None,
                kind: ClipKind::Video {
                    src: "@project/media/ramp.mp4".to_string(),
                    media_start: 1.0,
                    muted: false,
                },
            }],
        }];
        doc.recompute_duration();
        mcp.workspace
            .write_active_timeline(&doc, "Setup ease-in-out ramp clip")
            .unwrap();

        let orig_consumed = orig_curve.consumed_source_duration(4.0);
        let expected_left_consumed = orig_curve.consumed_source_duration(1.5);
        let expected_source_t = 1.0 + expected_left_consumed;
        // Confirm non-linear integral differs meaningfully from linear 1.0 + 1.5 = 2.5
        assert!((expected_source_t - 2.5).abs() > 0.15);

        let freeze = mcp
            .call_tool(
                "freeze_frame",
                &json!({
                    "clip_id": "shot-ramp",
                    "time_sec": 1.5,
                    "duration_sec": 1.0
                }),
            )
            .expect("freeze_frame on ease-in-out clip should succeed");
        assert_eq!(freeze["split_into"]["left_clip_id"], "shot-ramp");
        assert_eq!(freeze["split_into"]["right_clip_id"], "shot-ramp-after");
        assert!(
            (freeze["source_time_sec"].as_f64().unwrap() - expected_source_t).abs() < 2e-3,
            "Expected exact integrated source_time_sec={expected_source_t:.4}, got {}",
            freeze["source_time_sec"]
        );

        let lint = mcp.call_tool("lint_and_validate", &json!({})).unwrap();
        assert_eq!(lint["valid"], true, "lint diagnostics: {lint}");
        assert_eq!(lint["error_count"], 0);

        let updated = mcp.workspace.load_active_timeline().unwrap();
        let v1 = &updated.tracks[0];
        let left = v1.clips.iter().find(|c| c.id == "shot-ramp").unwrap();
        let right = v1.clips.iter().find(|c| c.id == "shot-ramp-after").unwrap();
        assert!((left.duration - 1.5).abs() < 1e-3);
        assert!((right.duration - 2.5).abs() < 1e-3);

        // Verify media_start on both pieces
        let left_ms = clip_media_source(left).unwrap().1;
        let right_ms = clip_media_source(right).unwrap().1;
        assert!((left_ms - 1.0).abs() < 2e-3);
        assert!(
            (right_ms - expected_source_t).abs() < 2e-3,
            "Expected right media_start={expected_source_t:.4}, got {right_ms:.4}"
        );

        // Verify conserved source duration across left + right SpeedCurves
        let left_sc = left.speed_curve.as_ref().expect("left keeps speed_curve");
        let right_sc = right.speed_curve.as_ref().expect("right keeps speed_curve");
        let left_consumed = left_sc.consumed_source_duration(left.duration);
        let right_consumed = right_sc.consumed_source_duration(right.duration);
        assert!(
            (left_consumed - expected_left_consumed).abs() < 1e-3,
            "left consumed mismatch: {left_consumed} vs {expected_left_consumed}"
        );
        assert!(
            ((left_consumed + right_consumed) - orig_consumed).abs() < 1e-3,
            "total source duration must be conserved: left={left_consumed} + right={right_consumed} vs orig={orig_consumed}"
        );

        // Verify VolumeEnvelope preserved & continuous at split boundary (0.2 + 0.8 * 1.5/4.0 = 0.5)
        let left_ve = left
            .volume_envelope
            .as_ref()
            .expect("left keeps volume_envelope");
        let right_ve = right
            .volume_envelope
            .as_ref()
            .expect("right keeps volume_envelope");
        assert!((left_ve.points.first().unwrap().gain - 0.2).abs() < 1e-3);
        assert!((left_ve.points.last().unwrap().gain - 0.5).abs() < 1e-3);
        assert!((right_ve.points.first().unwrap().gain - 0.5).abs() < 1e-3);
        assert!((right_ve.points.last().unwrap().gain - 1.0).abs() < 1e-3);

        // 2. Reverse ease-in-out SpeedCurve split at t=1.5s
        let mut rev_curve = orig_curve.clone();
        rev_curve.reverse = true;
        doc.tracks[0].clips[0].speed_curve = Some(rev_curve.clone());
        mcp.workspace
            .write_active_timeline(&doc, "Setup reversed ease-in-out ramp clip")
            .unwrap();

        let rev_freeze = mcp
            .call_tool(
                "freeze_frame",
                &json!({
                    "clip_id": "shot-ramp",
                    "time_sec": 1.5,
                    "duration_sec": 1.0
                }),
            )
            .expect("freeze_frame on reversed ease-in-out clip should succeed");
        let expected_rev_source_t = 1.0 + (orig_consumed - expected_left_consumed);
        assert!(
            (rev_freeze["source_time_sec"].as_f64().unwrap() - expected_rev_source_t).abs() < 2e-3,
            "Expected reversed source_time_sec={expected_rev_source_t:.4}, got {}",
            rev_freeze["source_time_sec"]
        );

        let rev_doc = mcp.workspace.load_active_timeline().unwrap();
        let rev_left = rev_doc.tracks[0]
            .clips
            .iter()
            .find(|c| c.id == "shot-ramp")
            .unwrap();
        let rev_right = rev_doc.tracks[0]
            .clips
            .iter()
            .find(|c| c.id == "shot-ramp-after")
            .unwrap();
        let rev_left_ms = clip_media_source(rev_left).unwrap().1;
        let rev_right_ms = clip_media_source(rev_right).unwrap().1;
        assert!(
            (rev_left_ms - expected_rev_source_t).abs() < 2e-3,
            "Reversed left media_start should equal {expected_rev_source_t:.4}, got {rev_left_ms:.4}"
        );
        assert!(
            (rev_right_ms - 1.0).abs() < 2e-3,
            "Reversed right media_start should remain 1.0, got {rev_right_ms:.4}"
        );
        let rev_l_sc = rev_left.speed_curve.as_ref().unwrap();
        let rev_r_sc = rev_right.speed_curve.as_ref().unwrap();
        assert!(rev_l_sc.reverse && rev_r_sc.reverse);
        let rev_total = rev_l_sc.consumed_source_duration(rev_left.duration)
            + rev_r_sc.consumed_source_duration(rev_right.duration);
        assert!(
            (rev_total - orig_consumed).abs() < 1e-3,
            "Reversed total source duration must be conserved: {rev_total} vs {orig_consumed}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_word_anchor_end_spans_and_cut_ranges_curve_preservation() {
        let root = unique_project_dir("word-end-anchors-and-cut-ranges");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");
        fs::create_dir_all(root.join("media")).unwrap();
        fs::write(root.join("media/talk-01.mp4"), b"demo-talk").unwrap();

        mcp.media_map.assets.insert(
            "talk-01".to_string(),
            MediaAssetEntry {
                asset_id: "talk-01".to_string(),
                display_name: "talk-01.mp4".to_string(),
                media_path: "@project/media/talk-01.mp4".to_string(),
                duration_sec: 8.0,
                width: Some(320),
                height: Some(180),
                words: vec![
                    viva_coreai::WordTimestamp {
                        word_id: "w1".to_string(),
                        text: "Intro".to_string(),
                        start_sec: 0.0,
                        end_sec: 0.4,
                        confidence: 0.99,
                    },
                    viva_coreai::WordTimestamp {
                        word_id: "w2".to_string(),
                        text: "Hello".to_string(),
                        start_sec: 1.0,
                        end_sec: 1.6,
                        confidence: 0.99,
                    },
                    viva_coreai::WordTimestamp {
                        word_id: "w3".to_string(),
                        text: "World".to_string(),
                        start_sec: 2.0,
                        end_sec: 2.9,
                        confidence: 0.99,
                    },
                ],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );
        save_media_map(&root, &mcp.media_map).unwrap();

        let ramp_curve = SpeedCurve {
            version: 1,
            reverse: false,
            keys: vec![
                SpeedKey {
                    t: 0.0,
                    rate: 1.0,
                    ease: "ease-in-out".to_string(),
                },
                SpeedKey {
                    t: 4.0,
                    rate: 1.5,
                    ease: "linear".to_string(),
                },
            ],
        };
        let vol_env = viva_timeline::VolumeEnvelope {
            version: 1,
            points: vec![
                viva_timeline::VolumePoint { t: 0.0, gain: 0.4 },
                viva_timeline::VolumePoint { t: 4.0, gain: 0.8 },
            ],
        };

        let doc = TimelineDocument {
            id: "anchor-span-test".to_string(),
            composition_id: "main".to_string(),
            title: "Anchor Span Test".to_string(),
            format_version: 2,
            fps: 15,
            width: 320,
            height: 180,
            duration: 4.0,
            main_magnet_track_id: Some("video-1".to_string()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "captions".to_string(),
                    name: "Captions".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "cap-span".to_string(),
                        label: Some("Hello World".to_string()),
                        start: 1.0,
                        duration: 1.9,
                        playback_rate: None,
                        volume: None,
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: Some("asset:talk-01#w:w2".to_string()),
                        anchor_end: Some("asset:talk-01#w:w3".to_string()),
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Component {
                            composition_src: "components/viva-caption/index.html".to_string(),
                            backend: viva_timeline::ComponentBackend::Native,
                            playback_start: 0.0,
                            variables: BTreeMap::from([("text".to_string(), json!("Hello World"))]),
                        },
                    }],
                },
                Track {
                    id: "video-1".to_string(),
                    name: "Main Video".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "talk-v".to_string(),
                        label: Some("Talk".to_string()),
                        start: 0.0,
                        duration: 4.0,
                        playback_rate: None,
                        volume: None,
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: Some(ramp_curve.clone()),
                        volume_envelope: Some(vol_env.clone()),
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Video {
                            src: "@project/media/talk-01.mp4".to_string(),
                            media_start: 0.0,
                            muted: false,
                        },
                    }],
                },
            ],
        };
        mcp.workspace
            .write_active_timeline(&doc, "Setup word-end anchor timeline")
            .unwrap();

        // 1. Cut [0.0, 0.5] via cut_ranges -> preserves speed_curve & volume_envelope AND snaps
        //    anchor_start to w2.start_sec and anchor_end to w3.end_sec (NOT w3.start_sec)!
        let cut_res = mcp
            .call_tool(
                "apply_speech_edit",
                &json!({
                    "track_id": "video-1",
                    "cut_ranges": [{ "start_sec": 0.0, "end_sec": 0.5 }],
                    "apply_magnet": true
                }),
            )
            .expect("apply_speech_edit cut_ranges should succeed");
        assert!(cut_res["updated_anchors_count"].as_u64().unwrap() >= 1);

        let after_cut = mcp.workspace.load_active_timeline().unwrap();
        let vid = after_cut.tracks[1]
            .clips
            .iter()
            .find(|c| c.id == "talk-v")
            .unwrap();
        let expected_ms = ramp_curve.consumed_source_duration(0.5);
        assert!((clip_media_source(vid).unwrap().1 - expected_ms).abs() < 2e-3);
        let sliced_sc = vid
            .speed_curve
            .as_ref()
            .expect("cut_ranges keeps speed_curve");
        let sliced_ve = vid
            .volume_envelope
            .as_ref()
            .expect("cut_ranges keeps volume_envelope");
        assert!((sliced_ve.points.first().unwrap().gain - 0.45).abs() < 1e-3);
        assert!((sliced_ve.points.last().unwrap().gain - 0.8).abs() < 1e-3);

        let cap = after_cut.tracks[0]
            .clips
            .iter()
            .find(|c| c.id == "cap-span")
            .unwrap();
        let expected_w2_tl_start =
            sliced_sc.local_time_for_source_offset(1.0 - expected_ms, vid.duration);
        let expected_w3_tl_end =
            sliced_sc.local_time_for_source_offset(2.9 - expected_ms, vid.duration);
        let wrong_w3_tl_start =
            sliced_sc.local_time_for_source_offset(2.0 - expected_ms, vid.duration);
        assert!(
            (cap.start - expected_w2_tl_start).abs() < 5e-3,
            "anchor_start mismatch: got {}, expected {}",
            cap.start,
            expected_w2_tl_start
        );
        assert!(
            (cap.end() - expected_w3_tl_end).abs() < 5e-3,
            "anchor_end must snap to w3.end_sec ({expected_w3_tl_end}), not w3.start_sec ({wrong_w3_tl_start}), got {}",
            cap.end()
        );
        assert!((cap.end() - wrong_w3_tl_start).abs() > 0.4);

        // 2. Insert a 1.0s freeze frame at t=0.2s (before w2) -> caption shifts by +1.0s and keeps
        //    anchor_end snapped to w3.end_sec!
        let freeze_res = mcp
            .call_tool(
                "freeze_frame",
                &json!({
                    "clip_id": "talk-v",
                    "time_sec": 0.2,
                    "duration_sec": 1.0
                }),
            )
            .expect("freeze_frame should succeed and reconcile word anchors");
        assert!(freeze_res["updated_anchors_count"].as_u64().unwrap() >= 1);

        let after_freeze = mcp.workspace.load_active_timeline().unwrap();
        let cap_after_freeze = after_freeze.tracks[0]
            .clips
            .iter()
            .find(|c| c.id == "cap-span")
            .unwrap();
        assert!(
            (cap_after_freeze.start - (expected_w2_tl_start + 1.0)).abs() < 5e-3,
            "Caption start should shift by +1.0s after freeze_frame: got {}, expected {}",
            cap_after_freeze.start,
            expected_w2_tl_start + 1.0
        );
        assert!(
            (cap_after_freeze.end() - (expected_w3_tl_end + 1.0)).abs() < 5e-3,
            "Caption end should remain snapped to w3.end_sec + 1.0s: got {}, expected {}",
            cap_after_freeze.end(),
            expected_w3_tl_end + 1.0
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_record_observations_deduplicates_analyzed_spans() {
        let root = unique_project_dir("record-obs-dedup-spans");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        let mut receipts = HashSet::new();
        receipts.insert("rcpt_test_001".to_string());
        mcp.media_map.assets.insert(
            "demo-clip".to_string(),
            MediaAssetEntry {
                asset_id: "demo-clip".to_string(),
                display_name: "demo-clip.mp4".to_string(),
                media_path: "@project/media/demo-clip.mp4".to_string(),
                duration_sec: 10.0,
                width: Some(1920),
                height: Some(1080),
                words: vec![],
                analyzed_spans: vec![],
                issued_receipts: receipts,
            },
        );
        save_media_map(&root, &mcp.media_map).unwrap();

        // Record two observations on the exact same (analysis_key, start_sec, end_sec) span
        // across repeated calls -> analyzed_spans must stay deduplicated at length 1.
        for text in ["First pass: wide shot", "Refined pass: wide shot with logo"] {
            let res = mcp
                .call_tool(
                    "record_observations",
                    &json!({
                        "asset_id": "demo-clip",
                        "receipt_id": "rcpt_test_001",
                        "analysis_key": "visual.observation",
                        "start_sec": 1.0,
                        "end_sec": 4.0,
                        "text": text,
                        "mark_continuous": true
                    }),
                )
                .expect("record_observations should succeed");
            assert_eq!(res["ok"], true);
        }

        assert_eq!(
            mcp.media_map.assets["demo-clip"].analyzed_spans.len(),
            1,
            "Repeated record_observations on the same span must not duplicate analyzed_spans"
        );

        // Recording a distinct span adds a second entry; repeating that span keeps length at 2.
        for _ in 0..2 {
            mcp.call_tool(
                "record_observations",
                &json!({
                    "asset_id": "demo-clip",
                    "receipt_id": "rcpt_test_001",
                    "analysis_key": "visual.observation",
                    "start_sec": 4.0,
                    "end_sec": 8.0,
                    "text": "Close-up product shot"
                }),
            )
            .expect("second span record_observations should succeed");
        }

        assert_eq!(mcp.media_map.assets["demo-clip"].analyzed_spans.len(), 2);
        let reloaded = load_media_map(&root);
        assert_eq!(reloaded.assets["demo-clip"].analyzed_spans.len(), 2);

        let _ = fs::remove_dir_all(&root);
    }
}
