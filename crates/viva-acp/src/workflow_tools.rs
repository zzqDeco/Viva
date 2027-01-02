//! 9 REA-verified Flova-parity workflow MCP tools bringing Viva MCP from 26 -> **35** unique tools,
//! plus atomic persistence for `.viva/project-info.json` and `.viva/speech-plans/<plan_id>.json`.

use crate::editorial_tools::{
    MediaKind, build_single_asset_preview_doc, probe_local_media, resolve_media_ref_to_disk_path,
    round3, save_media_map, short_hash_hex, slugify, unix_timestamp_now,
};
use crate::mcp_server::{McpToolSpec, VivaMcpDispatcher};
use crate::session_pool::{resolve_sandboxed_read_path, resolve_sandboxed_write_path};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use viva_apple_sys::{
    decode_video_frame_rgba, extract_audio_to_wav, speech_transcribe_audio_file,
    trim_media_lossless_avfoundation, vision_foreground_subject_mask_png,
};
use viva_coreai::{
    AnalyzedSpan, CoreAiCapability, CoreAiExecutionOutput, CoreAiExecutionRequest, CoreAiRuntime,
    MediaAssetEntry, MediaObservation, WordTimestamp, global_model_catalog,
};
use viva_effects::{RgbaFrame, global_catalog};
use viva_render::{CompositorOptions, save_frame_png};
use viva_timeline::{
    CanvasOverrideSet, CropInsets, DiagnosticSeverity, SequenceAction, SequenceEntry,
    TakeTranscript, TimelineDocument, TranscriptWord, clear_clip_overrides, detect_retake_groups,
    parse_archived_sequences_html, parse_clip_overrides, set_clip_overrides,
    validate_no_timeline_references, write_project_manifest_html_with_archived,
};

/// Single persisted entry inside `.viva/project-info.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectInfoEntry {
    pub kind: String,
    pub key: String,
    pub value: Value,
    pub updated_unix: u64,
}

/// Persistent project editorial rules, `best_take` favorites, and `transcript_correction` map
/// stored atomically at `.viva/project-info.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectInfoStore {
    #[serde(default)]
    pub rules: BTreeMap<String, Value>,
    #[serde(default)]
    pub best_takes: BTreeMap<String, Value>,
    #[serde(default)]
    pub transcript_corrections: BTreeMap<String, Value>,
    #[serde(default)]
    pub entries: Vec<ProjectInfoEntry>,
}

/// Preview entry for one word slated for deletion inside a [`SpeechCutPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RemovedWordPreview {
    pub word_id: String,
    pub text: String,
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Persisted speech-edit cut plan stored at `.viva/speech-plans/<plan_id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechCutPlan {
    pub plan_id: String,
    pub asset_id: String,
    pub delete_word_ids: Vec<String>,
    pub pad_sec: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub before_text: String,
    pub after_text: String,
    pub removed_words: Vec<RemovedWordPreview>,
    pub kept_word_count: usize,
    pub estimated_removed_sec: f64,
    pub created_unix: u64,
}

/// Path to `.viva/project-info.json`.
pub fn project_info_path(project_root: &Path) -> PathBuf {
    project_root.join(".viva").join("project-info.json")
}

/// Path to `.viva/speech-plans/<plan_id>.json`.
pub fn speech_plan_path(project_root: &Path, plan_id: &str) -> Result<PathBuf> {
    let clean = plan_id.trim();
    if clean.is_empty()
        || clean.contains('/')
        || clean.contains('\\')
        || clean.contains("..")
        || !clean
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
    {
        bail!("Invalid speech cut plan_id '{plan_id}'");
    }
    Ok(project_root
        .join(".viva")
        .join("speech-plans")
        .join(format!("{clean}.json")))
}

/// Loads `.viva/project-info.json` if present, otherwise returns an empty [`ProjectInfoStore`].
pub fn load_project_info(project_root: &Path) -> ProjectInfoStore {
    let path = project_info_path(project_root);
    if let Ok(bytes) = fs::read(&path)
        && let Ok(store) = serde_json::from_slice::<ProjectInfoStore>(&bytes)
    {
        return store;
    }
    ProjectInfoStore::default()
}

/// Atomically persists `.viva/project-info.json`.
pub fn save_project_info(project_root: &Path, store: &ProjectInfoStore) -> Result<PathBuf> {
    let path = project_info_path(project_root);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(store)?)?;
    fs::rename(&tmp, &path)?;
    Ok(path)
}

/// Loads a saved [`SpeechCutPlan`] from `.viva/speech-plans/<plan_id>.json`.
pub fn load_speech_plan(project_root: &Path, plan_id: &str) -> Result<SpeechCutPlan> {
    let path = speech_plan_path(project_root, plan_id)?;
    let bytes = fs::read(&path).with_context(|| {
        format!(
            "Speech cut plan '{plan_id}' not found at {}",
            path.display()
        )
    })?;
    let plan: SpeechCutPlan = serde_json::from_slice(&bytes)
        .with_context(|| format!("Malformed speech cut plan JSON at {}", path.display()))?;
    Ok(plan)
}

/// Atomically persists a [`SpeechCutPlan`] to `.viva/speech-plans/<plan_id>.json`.
pub fn save_speech_plan(project_root: &Path, plan: &SpeechCutPlan) -> Result<PathBuf> {
    let path = speech_plan_path(project_root, &plan.plan_id)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(plan)?)?;
    fs::rename(&tmp, &path)?;
    Ok(path)
}

/// Returns the 9 Flova-parity workflow MCP tool specifications.
pub fn workflow_tool_specs() -> Vec<McpToolSpec> {
    vec![
        McpToolSpec {
            name: "list_model_capabilities",
            description: "List all 46 Apple native CoreAI models (optional capability or model_id filter) with live CoreAiRuntime hardware status, accelerators, apple_framework, and zero_download_system_ready flags.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "capability": { "type": "string" },
                    "model_id": { "type": "string" }
                },
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "request_analysis",
            description: "Run on-device CoreAI analysis (transcript, word-alignment, retakes, vad, diarization, beats, visual, ocr, faces) on a MediaMap asset or asset_ids list, ingest results into .viva/media-map.json, and return the summary.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string" },
                    "asset_ids": { "type": "array", "items": { "type": "string" } },
                    "capability": {
                        "type": "string",
                        "enum": [
                            "transcript",
                            "word-alignment",
                            "retakes",
                            "vad",
                            "diarization",
                            "beats",
                            "visual",
                            "ocr",
                            "faces"
                        ]
                    },
                    "model_id": { "type": "string" },
                    "language": { "type": "string" },
                    "prompt": { "type": "string" }
                },
                "required": ["capability"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "process_media",
            description: "Run free local media processing (denoise_speech, separate_vocals, remove_background, product_mask, upscale, extract_audio, trim_copy), write output(s) into outputs/processed/, and register them in .viva/media-map.json.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": [
                            "denoise_speech",
                            "separate_vocals",
                            "remove_background",
                            "product_mask",
                            "upscale",
                            "extract_audio",
                            "trim_copy"
                        ]
                    },
                    "asset_id": { "type": "string" },
                    "path": { "type": "string" },
                    "output_name": { "type": "string" },
                    "start_sec": { "type": "number", "minimum": 0.0 },
                    "end_sec": { "type": "number", "exclusiveMinimum": 0.0 }
                },
                "required": ["operation"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "capture_frames",
            description: "Render exact full-resolution PNG stills at specified timestamps from the active timeline or a single asset_id into outputs/captures/ and issue an authentic viewing receipt_id in .viva/media-map.json.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string" },
                    "timestamps": {
                        "type": "array",
                        "items": { "type": "number", "minimum": 0.0 },
                        "minItems": 1
                    },
                    "width": { "type": "integer", "minimum": 64, "maximum": 3840 },
                    "height": { "type": "integer", "minimum": 36, "maximum": 2160 },
                    "prefix": { "type": "string" }
                },
                "required": ["timestamps"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "plan_speech_edit",
            description: "Build and preview a word-deletion SpeechCutPlan (before_text, after_text, removed_words, kept_word_count, estimated_removed_sec) saved to .viva/speech-plans/<plan_id>.json for subsequent apply_speech_edit(plan_id).",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "asset_id": { "type": "string" },
                    "delete_word_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "minItems": 1
                    },
                    "pad_sec": { "type": "number", "minimum": 0.0 },
                    "reason": { "type": "string" }
                },
                "required": ["asset_id", "delete_word_ids"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "manage_sequences",
            description: "Manage multi-sequence project lifecycle on source/flova.html (list, create, duplicate, rename, set_default, archive, restore) while enforcing FC2016.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "create", "duplicate", "rename", "set_default", "archive", "restore"]
                    },
                    "id": { "type": "string" },
                    "name": { "type": "string" },
                    "source_id": { "type": "string" },
                    "href": { "type": "string" },
                    "width": { "type": "integer", "minimum": 64, "maximum": 7680 },
                    "height": { "type": "integer", "minimum": 64, "maximum": 4320 },
                    "fps": { "type": "integer", "minimum": 1, "maximum": 240 },
                    "set_default": { "type": "boolean" }
                },
                "required": ["action"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "write_project_information",
            description: "Atomically write or update a project editorial rule, best_take favorite, transcript_correction entry in .viva/project-info.json, or update the living editing blueprint DESIGN.md (kind=\"design_doc\"; key=\"full\" replaces DESIGN.md atomically, any other key appends a timestamped editorial decision note).",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["rule", "best_take", "transcript_correction", "design_doc"]
                    },
                    "key": { "type": "string" },
                    "value": {}
                },
                "required": ["kind", "key", "value"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "set_clip_overrides",
            description: "Apply or clear ADR-042 canvas instance overrides (x, y, width, height, scaleX/scaleY, rotation, opacity, crop, fitMode) on a clip with strict FC2401 validation and immutable revision snapshot.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "clip_id": { "type": "string" },
                    "clear": { "type": "boolean" },
                    "merge": { "type": "boolean" },
                    "x": { "type": "number" },
                    "y": { "type": "number" },
                    "width": { "type": "number", "exclusiveMinimum": 0.0 },
                    "height": { "type": "number", "exclusiveMinimum": 0.0 },
                    "scale_x": { "type": "number" },
                    "scale_y": { "type": "number" },
                    "scaleX": { "type": "number" },
                    "scaleY": { "type": "number" },
                    "rotation": { "type": "number" },
                    "opacity": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "fit_mode": {
                        "type": "string",
                        "enum": ["contain", "cover", "fill", "none", "scale-down"]
                    },
                    "fitMode": {
                        "type": "string",
                        "enum": ["contain", "cover", "fill", "none", "scale-down"]
                    },
                    "crop": {
                        "type": "object",
                        "properties": {
                            "top": { "type": "number", "minimum": 0.0, "maximum": 99.0 },
                            "right": { "type": "number", "minimum": 0.0, "maximum": 99.0 },
                            "bottom": { "type": "number", "minimum": 0.0, "maximum": 99.0 },
                            "left": { "type": "number", "minimum": 0.0, "maximum": 99.0 }
                        },
                        "additionalProperties": false
                    },
                    "overrides": { "type": "object" },
                    "commit_message": { "type": "string" }
                },
                "required": ["clip_id"],
                "additionalProperties": false
            }),
        },
        McpToolSpec {
            name: "git_pack",
            description: "Export or import an immutable Git PACK v2 binary snapshot (.pack) of the workspace source/ tree with FIPS 180-4 SHA-1 checksum verification, strictly sandboxed to the project workspace.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["export", "import"]
                    },
                    "path": { "type": "string" },
                    "message": { "type": "string" }
                },
                "required": ["action", "path"],
                "additionalProperties": false
            }),
        },
    ]
}

/// Dispatches any of the 9 Flova-parity workflow MCP tools.
pub fn dispatch_workflow_tool(
    dispatcher: &mut VivaMcpDispatcher,
    name: &str,
    args: &Value,
) -> Option<Result<Value>> {
    match name {
        "list_model_capabilities" => Some(tool_list_model_capabilities(args)),
        "request_analysis" => Some(tool_request_analysis(dispatcher, args)),
        "process_media" => Some(tool_process_media(dispatcher, args)),
        "capture_frames" => Some(tool_capture_frames(dispatcher, args)),
        "plan_speech_edit" => Some(tool_plan_speech_edit(dispatcher, args)),
        "manage_sequences" => Some(tool_manage_sequences(dispatcher, args)),
        "write_project_information" => Some(tool_write_project_information(dispatcher, args)),
        "set_clip_overrides" => Some(tool_set_clip_overrides(dispatcher, args)),
        "git_pack" => Some(tool_git_pack(dispatcher, args)),
        _ => None,
    }
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn allocate_temp_path(label: &str, ext: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("viva-acp-{label}-{}-{n}.{ext}", std::process::id()))
}

fn capability_matches_filter(cap: CoreAiCapability, raw_filter: &str) -> bool {
    let norm = raw_filter.trim().to_ascii_lowercase().replace('_', "-");
    if norm.is_empty() {
        return true;
    }
    let canonical = serde_json::to_value(cap)
        .ok()
        .and_then(|v| v.as_str().map(String::from))
        .unwrap_or_default();
    if canonical == norm {
        return true;
    }
    match norm.as_str() {
        "transcript" | "asr" | "speech" => cap == CoreAiCapability::Transcribe,
        "word-alignment" | "alignment" | "align" => cap == CoreAiCapability::WordAlignment,
        "vad" => cap == CoreAiCapability::VoiceActivity,
        "diarization" => cap == CoreAiCapability::SpeakerDiarization,
        "beats" | "beat" => cap == CoreAiCapability::BeatTracking,
        "visual" | "vlm" => {
            matches!(
                cap,
                CoreAiCapability::VisualDecision | CoreAiCapability::VisualDescription
            )
        }
        "faces" | "face" => {
            matches!(
                cap,
                CoreAiCapability::FaceDetection | CoreAiCapability::FaceRecognition
            )
        }
        "upscale" | "sr" => cap == CoreAiCapability::SuperResolution,
        "denoise" | "denoise-speech" => cap == CoreAiCapability::SpeechDenoise,
        "vocals" | "separate-vocals" => cap == CoreAiCapability::VocalSeparation,
        "tts" => {
            matches!(
                cap,
                CoreAiCapability::SpeechSynthesis | CoreAiCapability::VoiceCloning
            )
        }
        _ => canonical.contains(&norm),
    }
}

fn tool_list_model_capabilities(args: &Value) -> Result<Value> {
    let catalog = global_model_catalog();
    let capability_filter = args
        .get("capability")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let model_id_filter = args
        .get("model_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let matched: Vec<Value> = catalog
        .all()
        .iter()
        .filter(|m| {
            if let Some(mid) = model_id_filter
                && !m.id.eq_ignore_ascii_case(mid)
            {
                return false;
            }
            if let Some(cap) = capability_filter
                && !capability_matches_filter(m.capability, cap)
            {
                return false;
            }
            true
        })
        .map(|m| {
            json!({
                "id": m.id,
                "display_name": m.display_name,
                "capability": m.capability,
                "driver": m.driver,
                "apple_framework": m.apple_framework,
                "accelerators": m.accelerators,
                "zero_download_system_ready": m.zero_download_system_ready,
                "supports_custom_coreai_bundle": m.supports_custom_coreai_bundle,
                "summary_zh": m.summary_zh
            })
        })
        .collect();

    let all_ready = catalog.all().iter().all(|m| m.zero_download_system_ready);
    let mut accelerators_set: Vec<String> = Vec::new();
    for m in catalog.all() {
        for acc in &m.accelerators {
            if !accelerators_set.contains(acc) {
                accelerators_set.push(acc.clone());
            }
        }
    }
    let hw = CoreAiRuntime::hardware_status().ok();

    Ok(json!({
        "ok": true,
        "total_catalog": catalog.len(),
        "count": matched.len(),
        "capability_filter": capability_filter,
        "model_id_filter": model_id_filter,
        "accelerators": accelerators_set,
        "zero_download_system_ready": all_ready,
        "hardware_status": hw,
        "models": matched
    }))
}

fn tool_request_analysis(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let capability = args
        .get("capability")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'capability'"))?
        .trim()
        .to_ascii_lowercase();

    if capability == "retakes" {
        return run_retakes_analysis(dispatcher, args);
    }

    let asset_id = args
        .get("asset_id")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            anyhow::anyhow!("Missing required 'asset_id' for capability '{capability}'")
        })?
        .to_string();

    let asset = dispatcher
        .media_map
        .assets
        .get(&asset_id)
        .ok_or_else(|| anyhow::anyhow!("Asset '{asset_id}' not found in MediaMap"))?
        .clone();

    let disk_path = resolve_media_ref_to_disk_path(&dispatcher.workspace.root, &asset.media_path);
    if !disk_path.exists() || !disk_path.is_file() {
        bail!(
            "Resolved media file for asset '{asset_id}' does not exist on disk: {}",
            disk_path.display()
        );
    }

    let language = args
        .get("language")
        .and_then(Value::as_str)
        .map(String::from);
    let prompt = args.get("prompt").and_then(Value::as_str).map(String::from);

    let default_model_id = match capability.as_str() {
        "transcript" => "sensevoice-small-int8",
        "word-alignment" => match language.as_deref().unwrap_or("zh-CN") {
            l if l.to_ascii_lowercase().starts_with("en") => "align-en-wav2vec2",
            l if l.to_ascii_lowercase().starts_with("zh") => "align-zh-wav2vec2",
            _ => "align-multilingual-qwen3",
        },
        "vad" => "silero-vad",
        "diarization" => "speaker-diarization",
        "beats" => "beat-this",
        "visual" => "qwen3-5-2b-mlx4",
        "ocr" => "ppocr-v4",
        "faces" => "yunet",
        other => bail!(
            "Unsupported analysis capability '{other}' (expected transcript|word-alignment|retakes|vad|diarization|beats|visual|ocr|faces)"
        ),
    };
    let model_id = args
        .get("model_id")
        .and_then(Value::as_str)
        .map(String::from)
        .unwrap_or_else(|| default_model_id.to_string());

    let needs_audio_wav = matches!(
        capability.as_str(),
        "transcript" | "word-alignment" | "vad" | "diarization" | "beats"
    );
    let needs_image_file = matches!(capability.as_str(), "visual" | "ocr" | "faces");

    let mut _temp_guard: Option<TempFileGuard> = None;
    let effective_input = if needs_audio_wav {
        ensure_wav_input(&disk_path, 16_000.0, 1, &mut _temp_guard)?
    } else if needs_image_file {
        ensure_image_input(&disk_path, asset.duration_sec, &mut _temp_guard)?
    } else {
        disk_path.clone()
    };

    let req = CoreAiExecutionRequest {
        model_id: model_id.clone(),
        input_path: Some(effective_input.clone()),
        output_path: None,
        text_prompt: prompt.clone(),
        language: language.clone(),
        custom_coreai_bundle: None,
    };

    let obs_before = dispatcher.media_map.observations.len();
    let mut output =
        CoreAiRuntime::execute_into_media_map(&mut dispatcher.media_map, &asset_id, &req)?;

    // If CoreAI transcript returned placeholder syllable tokens (e.g. before native SpeechAnalyzer
    // is wired directly in viva-coreai) and no external prompt was supplied, upgrade directly via
    // macOS 27 SpeechAnalyzer ANE so MediaMap carries genuine transcribed words + timestamps.
    let mut speech_analyzer_backend: Option<String> = None;
    if capability == "transcript" && prompt.is_none() {
        let is_placeholder_transcript = match &output {
            CoreAiExecutionOutput::Transcript { transcript, .. } => {
                transcript.words.is_empty()
                    || transcript.words.iter().all(|w| w.text.starts_with("syl_"))
            }
            _ => false,
        };
        if is_placeholder_transcript {
            let lang_tag = language.as_deref().unwrap_or("zh-CN");
            if let Ok(asr) = speech_transcribe_audio_file(&effective_input, lang_tag)
                && asr.available
                && asr.authorized
                && !asr.segments.is_empty()
            {
                speech_analyzer_backend = asr
                    .backend
                    .clone()
                    .or_else(|| Some("SpeechAnalyzer".to_string()));
                let new_words: Vec<WordTimestamp> = asr
                    .segments
                    .iter()
                    .enumerate()
                    .map(|(idx, seg)| WordTimestamp {
                        word_id: if seg.word_id.trim().is_empty() {
                            format!("w{}", idx + 1)
                        } else {
                            seg.word_id.clone()
                        },
                        text: seg.text.clone(),
                        start_sec: round3(seg.start_sec),
                        end_sec: round3(seg.end_sec),
                        confidence: seg.confidence,
                    })
                    .collect();
                let full_text = asr
                    .full_text
                    .clone()
                    .filter(|t| !t.trim().is_empty())
                    .unwrap_or_else(|| join_word_texts(&new_words));
                let seg_start = new_words.first().map(|w| w.start_sec).unwrap_or(0.0);
                let seg_end = new_words
                    .last()
                    .map(|w| w.end_sec)
                    .unwrap_or(asset.duration_sec);

                // Replace the placeholder observations written during this call with real ASR text.
                dispatcher.media_map.observations.truncate(obs_before);
                if let Some(entry) = dispatcher.media_map.assets.get_mut(&asset_id) {
                    entry.words = new_words.clone();
                    if seg_end > entry.duration_sec {
                        entry.duration_sec = seg_end;
                    }
                }
                let obs = MediaObservation {
                    id: format!("obs_asr_{:04}", dispatcher.media_map.observations.len() + 1),
                    asset_id: asset_id.clone(),
                    analysis_key: "speech.transcript".to_string(),
                    start_sec: seg_start,
                    end_sec: seg_end,
                    text: full_text.clone(),
                    speaker: Some("S1".to_string()),
                    receipt_id: None,
                };
                dispatcher.media_map.record_receipt_observation(obs)?;

                if let CoreAiExecutionOutput::Transcript {
                    ref mut transcript, ..
                } = output
                {
                    transcript.words = new_words;
                    transcript.segments = vec![viva_coreai::TranscriptSegment {
                        start_sec: seg_start,
                        end_sec: seg_end,
                        text: full_text,
                        confidence: 0.95,
                        speaker: Some("S1".to_string()),
                    }];
                }
            }
        }
    }

    let persisted = save_media_map(&dispatcher.workspace.root, &dispatcher.media_map)?;
    let word_count = dispatcher
        .media_map
        .assets
        .get(&asset_id)
        .map(|a| a.words.len())
        .unwrap_or(0);
    let new_observations = dispatcher
        .media_map
        .observations
        .len()
        .saturating_sub(obs_before);

    Ok(json!({
        "ok": true,
        "asset_id": asset_id,
        "capability": capability,
        "model_id": model_id,
        "speech_backend": speech_analyzer_backend,
        "word_count": word_count,
        "new_observations": new_observations,
        "result": output,
        "persisted_to": persisted
    }))
}

fn run_retakes_analysis(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let mut target_asset_ids: Vec<String> = Vec::new();
    if let Some(arr) = args.get("asset_ids").and_then(Value::as_array) {
        for item in arr {
            if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty())
                && !target_asset_ids.iter().any(|existing| existing == s)
            {
                target_asset_ids.push(s.to_string());
            }
        }
    }
    if let Some(single) = args
        .get("asset_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && !target_asset_ids.iter().any(|existing| existing == single)
    {
        target_asset_ids.push(single.to_string());
    }
    if target_asset_ids.is_empty() {
        for aid in dispatcher.media_map.assets.keys() {
            let has_speech = dispatcher.media_map.observations.iter().any(|o| {
                o.asset_id == *aid
                    && (o.analysis_key == "speech.transcript"
                        || o.analysis_key == "speech.alignment")
            }) || dispatcher
                .media_map
                .assets
                .get(aid)
                .is_some_and(|a| !a.words.is_empty());
            if has_speech {
                target_asset_ids.push(aid.clone());
            }
        }
    }
    if target_asset_ids.is_empty() {
        bail!(
            "request_analysis(capability='retakes') requires at least one transcribed asset_id or asset_ids"
        );
    }

    for aid in &target_asset_ids {
        if !dispatcher.media_map.assets.contains_key(aid) {
            bail!("Asset '{aid}' not found in MediaMap");
        }
    }

    let mut takes: Vec<TakeTranscript> = Vec::new();
    for aid in &target_asset_ids {
        let asset = dispatcher
            .media_map
            .assets
            .get(aid)
            .expect("verified asset exists");
        let mut speech_obs: Vec<&MediaObservation> = dispatcher
            .media_map
            .observations
            .iter()
            .filter(|o| o.asset_id == *aid && o.analysis_key == "speech.transcript")
            .collect();
        if speech_obs.is_empty() {
            speech_obs = dispatcher
                .media_map
                .observations
                .iter()
                .filter(|o| o.asset_id == *aid && o.analysis_key == "speech.alignment")
                .collect();
        }
        speech_obs.sort_by(|a, b| {
            a.start_sec
                .partial_cmp(&b.start_sec)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        if !speech_obs.is_empty() {
            for (idx, obs) in speech_obs.into_iter().enumerate() {
                let seg_words: Vec<TranscriptWord> = asset
                    .words
                    .iter()
                    .filter(|w| {
                        w.start_sec >= obs.start_sec - 0.05 && w.end_sec <= obs.end_sec + 0.05
                    })
                    .map(|w| TranscriptWord {
                        word_id: w.word_id.clone(),
                        asset_id: aid.clone(),
                        text: w.text.clone(),
                        start_sec: w.start_sec,
                        end_sec: w.end_sec,
                        is_filler: is_filler_token(&w.text),
                    })
                    .collect();
                takes.push(TakeTranscript {
                    take_id: format!("{aid}#t{}", idx + 1),
                    asset_id: aid.clone(),
                    start_sec: obs.start_sec,
                    end_sec: obs.end_sec,
                    text: obs.text.clone(),
                    words: seg_words,
                });
            }
        } else if !asset.words.is_empty() {
            // Segment word stream into utterance takes on long pauses (>0.65s) or terminal punctuation.
            let mut sorted_words = asset.words.clone();
            sorted_words.sort_by(|a, b| {
                a.start_sec
                    .partial_cmp(&b.start_sec)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut current: Vec<WordTimestamp> = Vec::new();
            let mut take_idx = 0usize;
            for w in sorted_words {
                let split_here = if let Some(prev) = current.last() {
                    let gap = w.start_sec - prev.end_sec;
                    let ends_sentence = prev
                        .text
                        .chars()
                        .last()
                        .is_some_and(|c| matches!(c, '.' | '!' | '?' | '。' | '！' | '？'));
                    gap > 0.65 || ends_sentence
                } else {
                    false
                };
                if split_here && !current.is_empty() {
                    take_idx += 1;
                    takes.push(build_take_from_words(aid, take_idx, &current));
                    current.clear();
                }
                current.push(w);
            }
            if !current.is_empty() {
                take_idx += 1;
                takes.push(build_take_from_words(aid, take_idx, &current));
            }
        }
    }

    let groups = detect_retake_groups(&takes);

    // Replace previous speech.retakes observations for the analyzed assets so re-runs stay clean.
    let target_set: HashSet<&str> = target_asset_ids.iter().map(String::as_str).collect();
    dispatcher.media_map.observations.retain(|o| {
        !(o.analysis_key == "speech.retakes" && target_set.contains(o.asset_id.as_str()))
    });

    for aid in &target_asset_ids {
        if let Some(asset) = dispatcher.media_map.assets.get_mut(aid) {
            let max_end = takes
                .iter()
                .filter(|t| t.asset_id == *aid)
                .map(|t| t.end_sec)
                .fold(asset.duration_sec, f64::max);
            let span_end = asset.duration_sec.max(max_end);
            let has_span = asset.analyzed_spans.iter().any(|s| {
                s.analysis_key == "speech.retakes"
                    && s.continuous
                    && (s.end_sec - span_end).abs() < 1e-3
            });
            if !has_span {
                asset.analyzed_spans.push(AnalyzedSpan {
                    analysis_key: "speech.retakes".to_string(),
                    model_id: "viva-timeline-retakes".to_string(),
                    start_sec: 0.0,
                    end_sec: round3(span_end),
                    continuous: true,
                });
            }
        }
    }

    let mut stored_observations = 0usize;
    for group in &groups {
        for cand in &group.takes {
            let obs_id = format!(
                "obs_retake_{}_{}",
                dispatcher.media_map.observations.len() + 1,
                short_hash_hex(&format!("{}:{}", group.group_id, cand.take_id))
            );
            let obs = MediaObservation {
                id: obs_id,
                asset_id: cand.asset_id.clone(),
                analysis_key: "speech.retakes".to_string(),
                start_sec: round3(cand.start_sec),
                end_sec: round3(cand.end_sec),
                text: format!(
                    "[{}][{}] take={} sim={:.2} fillers={} {}",
                    group.group_id,
                    cand.role,
                    cand.take_id,
                    cand.similarity,
                    cand.filler_count,
                    cand.text
                ),
                speaker: None,
                receipt_id: None,
            };
            dispatcher.media_map.record_receipt_observation(obs)?;
            stored_observations += 1;
        }
    }

    let persisted = save_media_map(&dispatcher.workspace.root, &dispatcher.media_map)?;

    Ok(json!({
        "ok": true,
        "capability": "retakes",
        "asset_ids": target_asset_ids,
        "takes_analyzed": takes.len(),
        "retake_group_count": groups.len(),
        "stored_observations": stored_observations,
        "retake_groups": groups,
        "persisted_to": persisted
    }))
}

fn build_take_from_words(asset_id: &str, idx: usize, words: &[WordTimestamp]) -> TakeTranscript {
    let start_sec = words.first().map(|w| w.start_sec).unwrap_or(0.0);
    let end_sec = words.last().map(|w| w.end_sec).unwrap_or(start_sec);
    let text = join_word_texts(words);
    let tw = words
        .iter()
        .map(|w| TranscriptWord {
            word_id: w.word_id.clone(),
            asset_id: asset_id.to_string(),
            text: w.text.clone(),
            start_sec: w.start_sec,
            end_sec: w.end_sec,
            is_filler: is_filler_token(&w.text),
        })
        .collect();
    TakeTranscript {
        take_id: format!("{asset_id}#t{idx}"),
        asset_id: asset_id.to_string(),
        start_sec,
        end_sec,
        text,
        words: tw,
    }
}

fn ensure_wav_input(
    disk_path: &Path,
    sample_rate: f64,
    channels: u32,
    temp_guard: &mut Option<TempFileGuard>,
) -> Result<PathBuf> {
    let is_wav = disk_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if is_wav {
        return Ok(disk_path.to_path_buf());
    }
    let tmp_wav = allocate_temp_path("audio", "wav");
    extract_audio_to_wav(disk_path, &tmp_wav, sample_rate, channels).with_context(|| {
        format!(
            "Failed to extract WAV audio from {} via AVAssetReader",
            disk_path.display()
        )
    })?;
    *temp_guard = Some(TempFileGuard(tmp_wav.clone()));
    Ok(tmp_wav)
}

fn ensure_image_input(
    disk_path: &Path,
    duration_sec: f64,
    temp_guard: &mut Option<TempFileGuard>,
) -> Result<PathBuf> {
    let ext = disk_path.extension().and_then(|s| s.to_str()).unwrap_or("");
    if MediaKind::from_extension(ext) == Some(MediaKind::Image) {
        return Ok(disk_path.to_path_buf());
    }
    let sample_t = if duration_sec > 0.2 {
        (duration_sec * 0.25).min(1.0)
    } else {
        0.0
    };
    let decoded = decode_video_frame_rgba(disk_path, sample_t, 1280, 720).with_context(|| {
        format!(
            "Failed to decode video frame from {} at {:.2}s",
            disk_path.display(),
            sample_t
        )
    })?;
    let frame = RgbaFrame {
        width: decoded.width,
        height: decoded.height,
        data: decoded.rgba,
    };
    let tmp_png = allocate_temp_path("frame", "png");
    save_frame_png(&frame, &tmp_png)?;
    *temp_guard = Some(TempFileGuard(tmp_png.clone()));
    Ok(tmp_png)
}

fn tool_process_media(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let operation = args
        .get("operation")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'operation'"))?
        .trim()
        .to_ascii_lowercase();

    let (disk_path, source_stem, source_duration) =
        if let Some(aid) = args.get("asset_id").and_then(Value::as_str) {
            let asset = dispatcher
                .media_map
                .assets
                .get(aid)
                .ok_or_else(|| anyhow::anyhow!("Asset '{aid}' not found in MediaMap"))?;
            let p = resolve_media_ref_to_disk_path(&dispatcher.workspace.root, &asset.media_path);
            (p, slugify(aid), asset.duration_sec)
        } else if let Some(raw_path) = args.get("path").and_then(Value::as_str) {
            let p = resolve_sandboxed_read_path(&dispatcher.workspace.root, raw_path)?;
            let slug = slugify(p.file_stem().and_then(|s| s.to_str()).unwrap_or("media"));
            (p, slug, 0.0)
        } else {
            bail!("process_media requires either 'asset_id' or 'path'");
        };

    if !disk_path.exists() || !disk_path.is_file() {
        bail!(
            "process_media input file does not exist: {}",
            disk_path.display()
        );
    }

    let base_stem = args
        .get("output_name")
        .and_then(Value::as_str)
        .map(slugify)
        .unwrap_or(source_stem);

    let out_dir = dispatcher.workspace.root.join("outputs/processed");
    fs::create_dir_all(&out_dir)?;

    let mut _temp_guard: Option<TempFileGuard> = None;
    let mut outputs: Vec<Value> = Vec::new();
    let mut extra_meta = json!({});

    match operation.as_str() {
        "denoise_speech" => {
            let wav_in = ensure_wav_input(&disk_path, 48_000.0, 2, &mut _temp_guard)?;
            let out_wav = out_dir.join(format!("{base_stem}-denoised.wav"));
            let res = CoreAiRuntime::execute(&CoreAiExecutionRequest {
                model_id: "dpdfnet2-48k".to_string(),
                input_path: Some(wav_in),
                output_path: Some(out_wav.clone()),
                text_prompt: None,
                language: None,
                custom_coreai_bundle: None,
            })?;
            let actual_path = match &res {
                CoreAiExecutionOutput::SpeechDenoised {
                    output_wav,
                    snr_improvement_db,
                    estimated_noise_floor_db,
                    ..
                } => {
                    extra_meta = json!({
                        "model_id": "dpdfnet2-48k",
                        "snr_improvement_db": snr_improvement_db,
                        "estimated_noise_floor_db": estimated_noise_floor_db
                    });
                    output_wav.clone()
                }
                _ => out_wav,
            };
            outputs.push(register_processed_asset(
                dispatcher,
                &format!("{base_stem}-denoised"),
                &actual_path,
                MediaKind::Audio,
            )?);
        }
        "separate_vocals" => {
            let wav_in = ensure_wav_input(&disk_path, 48_000.0, 2, &mut _temp_guard)?;
            let stem_base = out_dir.join(format!("{base_stem}.wav"));
            let res = CoreAiRuntime::execute(&CoreAiExecutionRequest {
                model_id: "uvr-mdx-voc-ft".to_string(),
                input_path: Some(wav_in),
                output_path: Some(stem_base),
                text_prompt: None,
                language: None,
                custom_coreai_bundle: None,
            })?;
            match res {
                CoreAiExecutionOutput::VocalSeparated {
                    vocals_wav,
                    instrumental_wav,
                    vocal_energy_ratio,
                    ..
                } => {
                    extra_meta = json!({
                        "model_id": "uvr-mdx-voc-ft",
                        "vocal_energy_ratio": vocal_energy_ratio
                    });
                    outputs.push(register_processed_asset(
                        dispatcher,
                        &format!("{base_stem}-vocals"),
                        &vocals_wav,
                        MediaKind::Audio,
                    )?);
                    outputs.push(register_processed_asset(
                        dispatcher,
                        &format!("{base_stem}-instrumental"),
                        &instrumental_wav,
                        MediaKind::Audio,
                    )?);
                }
                other => bail!("Unexpected output from uvr-mdx-voc-ft: {other:?}"),
            }
        }
        "remove_background" => {
            let img_in = ensure_image_input(&disk_path, source_duration, &mut _temp_guard)?;
            let out_png = out_dir.join(format!("{base_stem}-bg-removed.png"));
            let res = CoreAiRuntime::execute(&CoreAiExecutionRequest {
                model_id: "mediapipe-selfie".to_string(),
                input_path: Some(img_in),
                output_path: Some(out_png.clone()),
                text_prompt: None,
                language: None,
                custom_coreai_bundle: None,
            })?;
            let actual_path = match &res {
                CoreAiExecutionOutput::MattingMask {
                    saved_path,
                    png_bytes_len,
                    ..
                } => {
                    extra_meta = json!({
                        "model_id": "mediapipe-selfie",
                        "png_bytes_len": png_bytes_len
                    });
                    saved_path.clone().unwrap_or(out_png)
                }
                _ => out_png,
            };
            outputs.push(register_processed_asset(
                dispatcher,
                &format!("{base_stem}-bg-removed"),
                &actual_path,
                MediaKind::Image,
            )?);
        }
        "product_mask" => {
            let img_in = ensure_image_input(&disk_path, source_duration, &mut _temp_guard)?;
            let out_png = out_dir.join(format!("{base_stem}-product-mask.png"));
            if global_model_catalog().get("product-mask-vision").is_some() {
                let res = CoreAiRuntime::execute(&CoreAiExecutionRequest {
                    model_id: "product-mask-vision".to_string(),
                    input_path: Some(img_in),
                    output_path: Some(out_png.clone()),
                    text_prompt: None,
                    language: None,
                    custom_coreai_bundle: None,
                })?;
                let actual_path = match &res {
                    CoreAiExecutionOutput::MattingMask {
                        saved_path,
                        png_bytes_len,
                        ..
                    } => {
                        extra_meta = json!({
                            "model_id": "product-mask-vision",
                            "backend": "coreai_catalog",
                            "png_bytes_len": png_bytes_len
                        });
                        saved_path.clone().unwrap_or(out_png)
                    }
                    _ => out_png,
                };
                outputs.push(register_processed_asset(
                    dispatcher,
                    &format!("{base_stem}-product-mask"),
                    &actual_path,
                    MediaKind::Image,
                )?);
            } else {
                let img_bytes = fs::read(&img_in)
                    .with_context(|| format!("Failed to read input image {}", img_in.display()))?;
                let png_bytes = vision_foreground_subject_mask_png(&img_bytes)?;
                if png_bytes.is_empty() {
                    bail!(
                        "Apple Vision VNGenerateForegroundInstanceMaskRequest detected no foreground subject in {}",
                        img_in.display()
                    );
                }
                fs::write(&out_png, &png_bytes)?;
                extra_meta = json!({
                    "model_id": "product-mask-vision",
                    "backend": "apple_vision_foreground_instance_mask",
                    "png_bytes_len": png_bytes.len()
                });
                outputs.push(register_processed_asset(
                    dispatcher,
                    &format!("{base_stem}-product-mask"),
                    &out_png,
                    MediaKind::Image,
                )?);
            }
        }
        "upscale" => {
            let img_in = ensure_image_input(&disk_path, source_duration, &mut _temp_guard)?;
            let out_png = out_dir.join(format!("{base_stem}-upscaled-4x.png"));
            let res = CoreAiRuntime::execute(&CoreAiExecutionRequest {
                model_id: "realesr-general-x4v3".to_string(),
                input_path: Some(img_in),
                output_path: Some(out_png.clone()),
                text_prompt: None,
                language: None,
                custom_coreai_bundle: None,
            })?;
            let actual_path = match &res {
                CoreAiExecutionOutput::SuperResolution {
                    input_width,
                    input_height,
                    output_width,
                    output_height,
                    output_path,
                    ..
                } => {
                    extra_meta = json!({
                        "model_id": "realesr-general-x4v3",
                        "input_width": input_width,
                        "input_height": input_height,
                        "output_width": output_width,
                        "output_height": output_height
                    });
                    output_path.clone()
                }
                _ => out_png,
            };
            outputs.push(register_processed_asset(
                dispatcher,
                &format!("{base_stem}-upscaled-4x"),
                &actual_path,
                MediaKind::Image,
            )?);
        }
        "extract_audio" => {
            let out_wav = out_dir.join(format!("{base_stem}-audio.wav"));
            let info = extract_audio_to_wav(&disk_path, &out_wav, 48_000.0, 2)?;
            extra_meta = json!({
                "backend": "avassetreader_native",
                "sample_rate": info.sample_rate,
                "channels": info.channels,
                "duration_sec": round3(info.duration_sec)
            });
            outputs.push(register_processed_asset(
                dispatcher,
                &format!("{base_stem}-audio"),
                &out_wav,
                MediaKind::Audio,
            )?);
        }
        "trim_copy" => {
            let start_sec = args.get("start_sec").and_then(Value::as_f64).unwrap_or(0.0);
            let end_sec = args
                .get("end_sec")
                .and_then(Value::as_f64)
                .ok_or_else(|| anyhow::anyhow!("trim_copy requires 'end_sec'"))?;
            if !start_sec.is_finite()
                || !end_sec.is_finite()
                || start_sec < 0.0
                || end_sec <= start_sec
            {
                bail!(
                    "Invalid trim_copy bounds [{start_sec}, {end_sec}]: end_sec must be > start_sec >= 0"
                );
            }
            let in_ext = disk_path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("mp4")
                .to_ascii_lowercase();
            let (out_ext, media_kind) = match in_ext.as_str() {
                "mov" => ("mov", MediaKind::Video),
                "m4v" => ("m4v", MediaKind::Video),
                "m4a" => ("m4a", MediaKind::Audio),
                "wav" => ("wav", MediaKind::Audio),
                _ => ("mp4", MediaKind::Video),
            };
            let out_path = out_dir.join(format!("{base_stem}-trim.{out_ext}"));
            let is_non_apple_container = matches!(
                in_ext.as_str(),
                "webm" | "mkv" | "avi" | "ts" | "mts" | "m2ts" | "ogg" | "opus" | "flac"
            );

            let backend = match trim_media_lossless_avfoundation(
                &disk_path, &out_path, start_sec, end_sec,
            ) {
                Ok(()) => "avfoundation_lossless_passthrough",
                Err(av_err) if is_non_apple_container => {
                    let output = Command::new("ffmpeg")
                        .args([
                            "-y",
                            "-ss",
                            &format!("{start_sec:.3}"),
                            "-to",
                            &format!("{end_sec:.3}"),
                            "-i",
                        ])
                        .arg(&disk_path)
                        .args(["-c", "copy"])
                        .arg(&out_path)
                        .output()
                        .with_context(|| {
                            format!(
                                "AVFoundation lossless trim rejected '.{in_ext}' ({av_err}) and ffmpeg fallback is unavailable"
                            )
                        })?;
                    if !output.status.success() {
                        bail!(
                            "AVFoundation lossless trim failed ({av_err}) and ffmpeg trim_copy fallback failed: {}",
                            String::from_utf8_lossy(&output.stderr).trim()
                        );
                    }
                    "ffmpeg_stream_copy_fallback"
                }
                Err(av_err) => {
                    return Err(av_err).context("Native AVFoundation lossless trim_copy failed");
                }
            };
            extra_meta = json!({
                "backend": backend,
                "start_sec": round3(start_sec),
                "end_sec": round3(end_sec)
            });
            outputs.push(register_processed_asset(
                dispatcher,
                &format!("{base_stem}-trim"),
                &out_path,
                media_kind,
            )?);
        }
        other => bail!(
            "Unsupported process_media operation '{other}' (expected denoise_speech|separate_vocals|remove_background|product_mask|upscale|extract_audio|trim_copy)"
        ),
    }

    let persisted = save_media_map(&dispatcher.workspace.root, &dispatcher.media_map)?;
    Ok(json!({
        "ok": true,
        "operation": operation,
        "outputs": outputs,
        "metadata": extra_meta,
        "persisted_to": persisted
    }))
}

fn register_processed_asset(
    dispatcher: &mut VivaMcpDispatcher,
    suggested_id: &str,
    out_path: &Path,
    kind: MediaKind,
) -> Result<Value> {
    let canonical_root = fs::canonicalize(&dispatcher.workspace.root)
        .unwrap_or_else(|_| dispatcher.workspace.root.clone());
    let final_path = fs::canonicalize(out_path).unwrap_or_else(|_| out_path.to_path_buf());
    let media_ref = if let Ok(rel) = final_path.strip_prefix(&canonical_root) {
        format!("@project/{}", rel.to_string_lossy().replace('\\', "/"))
    } else {
        format!(
            "@external/{}",
            final_path
                .to_string_lossy()
                .replace('\\', "/")
                .trim_start_matches('/')
        )
    };
    let probed = probe_local_media(&final_path, kind, None)?;
    let display_name = final_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(suggested_id)
        .to_string();

    let base_id = slugify(suggested_id);
    let asset_id = if dispatcher.media_map.assets.contains_key(&base_id)
        && dispatcher
            .media_map
            .assets
            .get(&base_id)
            .is_some_and(|a| a.media_path != media_ref)
    {
        format!("{base_id}-{}", short_hash_hex(&media_ref))
    } else {
        base_id
    };

    let entry = MediaAssetEntry {
        asset_id: asset_id.clone(),
        display_name: display_name.clone(),
        media_path: media_ref.clone(),
        duration_sec: probed.duration_sec,
        width: probed.width,
        height: probed.height,
        words: vec![],
        analyzed_spans: vec![],
        issued_receipts: HashSet::new(),
    };
    dispatcher.media_map.assets.insert(asset_id.clone(), entry);

    Ok(json!({
        "asset_id": asset_id,
        "media_ref": media_ref,
        "path": final_path,
        "media_kind": kind.as_str(),
        "display_name": display_name,
        "width": probed.width,
        "height": probed.height,
        "duration_sec": probed.duration_sec,
        "probe_method": probed.probe_method
    }))
}

fn tool_capture_frames(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let raw_timestamps = args
        .get("timestamps")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'timestamps' array"))?;
    if raw_timestamps.is_empty() {
        bail!("'timestamps' array cannot be empty");
    }
    let mut timestamps = Vec::with_capacity(raw_timestamps.len());
    for item in raw_timestamps {
        let t = item
            .as_f64()
            .ok_or_else(|| anyhow::anyhow!("Each timestamp in 'timestamps' must be a number"))?;
        if !t.is_finite() || t < 0.0 {
            bail!("Invalid timestamp {t}: must be finite and >= 0.0");
        }
        timestamps.push(round3(t));
    }

    let active_doc = dispatcher.workspace.load_active_timeline()?;

    let (target_asset_id, render_doc) = if let Some(aid) =
        args.get("asset_id").and_then(Value::as_str)
    {
        let asset = dispatcher
            .media_map
            .assets
            .get(aid)
            .ok_or_else(|| anyhow::anyhow!("Asset '{aid}' not found in MediaMap"))?
            .clone();
        let disk_path =
            resolve_media_ref_to_disk_path(&dispatcher.workspace.root, &asset.media_path);
        let doc = if disk_path.exists() {
            build_single_asset_preview_doc(&asset)
        } else {
            active_doc
        };
        (aid.to_string(), doc)
    } else {
        let synthetic_id = if let Some(first_id) = dispatcher.media_map.assets.keys().next() {
            first_id.clone()
        } else {
            let id = "timeline-active".to_string();
            let active_rel =
                crate::acp_host::resolve_active_timeline_relative_path(&dispatcher.workspace.root);
            dispatcher.media_map.assets.insert(
                id.clone(),
                MediaAssetEntry {
                    asset_id: id.clone(),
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
            id
        };
        (synthetic_id, active_doc)
    };

    let width = args
        .get("width")
        .and_then(Value::as_u64)
        .map(|v| v.clamp(64, 3840) as u32)
        .unwrap_or(render_doc.width.max(64));
    let height = args
        .get("height")
        .and_then(Value::as_u64)
        .map(|v| v.clamp(36, 2160) as u32)
        .unwrap_or(render_doc.height.max(36));

    let out_dir = dispatcher.workspace.root.join("outputs/captures");
    fs::create_dir_all(&out_dir)?;

    let prefix = args
        .get("prefix")
        .and_then(Value::as_str)
        .map(slugify)
        .unwrap_or_else(|| slugify(&target_asset_id));
    let stamp = unix_timestamp_now();

    let opts = CompositorOptions {
        width,
        height,
        show_safe_zones: false,
        project_root: Some(dispatcher.workspace.root.clone()),
    };

    let mut frames = Vec::with_capacity(timestamps.len());
    for (idx, &t) in timestamps.iter().enumerate() {
        let frame = dispatcher.compositor.render_frame(&render_doc, t, &opts);
        let ms = (t * 1000.0).round() as u64;
        let filename = format!("{prefix}-f{:02}-{ms}ms-{stamp}.png", idx + 1);
        let out_path = out_dir.join(filename);
        save_frame_png(&frame, &out_path)?;
        frames.push(json!({
            "time_sec": t,
            "path": out_path,
            "width": frame.width,
            "height": frame.height
        }));
    }

    let context_tag = format!(
        "capture_frames:{prefix}:{}:{}",
        timestamps.len(),
        timestamps
            .iter()
            .map(|t| format!("{t:.3}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let receipt_id = dispatcher
        .media_map
        .issue_viewing_receipt(&target_asset_id, &context_tag)
        .ok_or_else(|| {
            anyhow::anyhow!("Failed to issue viewing receipt for '{target_asset_id}'")
        })?;
    let persisted = save_media_map(&dispatcher.workspace.root, &dispatcher.media_map)?;

    Ok(json!({
        "ok": true,
        "asset_id": target_asset_id,
        "receipt_id": receipt_id,
        "width": width,
        "height": height,
        "frame_count": frames.len(),
        "frames": frames,
        "persisted_to": persisted
    }))
}

fn tool_plan_speech_edit(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let asset_id = args
        .get("asset_id")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'asset_id'"))?
        .to_string();
    let raw_ids = args
        .get("delete_word_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'delete_word_ids' array"))?;
    if raw_ids.is_empty() {
        bail!("'delete_word_ids' cannot be empty");
    }

    let mut delete_word_ids = Vec::with_capacity(raw_ids.len());
    let mut delete_set = HashSet::new();
    for item in raw_ids {
        let wid = item
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!("Each entry in 'delete_word_ids' must be a non-empty string")
            })?;
        if delete_set.insert(wid.to_string()) {
            delete_word_ids.push(wid.to_string());
        }
    }

    let pad_sec = args
        .get("pad_sec")
        .and_then(Value::as_f64)
        .unwrap_or(0.05)
        .max(0.0);
    let reason = args.get("reason").and_then(Value::as_str).map(String::from);

    let asset = dispatcher
        .media_map
        .assets
        .get(&asset_id)
        .ok_or_else(|| anyhow::anyhow!("Asset '{asset_id}' not found in MediaMap"))?;

    let mut words = asset.words.clone();
    words.sort_by(|a, b| {
        a.start_sec
            .partial_cmp(&b.start_sec)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.end_sec
                    .partial_cmp(&b.end_sec)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    let known_ids: HashSet<&str> = words.iter().map(|w| w.word_id.as_str()).collect();
    for wid in &delete_word_ids {
        if !known_ids.contains(wid.as_str()) {
            bail!("Word ID '{wid}' not found in transcript for asset '{asset_id}'");
        }
    }

    let before_text = join_word_texts(&words);
    let kept_words: Vec<WordTimestamp> = words
        .iter()
        .filter(|w| !delete_set.contains(&w.word_id))
        .cloned()
        .collect();
    let after_text = join_word_texts(&kept_words);
    let removed_words: Vec<RemovedWordPreview> = words
        .iter()
        .filter(|w| delete_set.contains(&w.word_id))
        .map(|w| RemovedWordPreview {
            word_id: w.word_id.clone(),
            text: w.text.clone(),
            start_sec: round3(w.start_sec),
            end_sec: round3(w.end_sec),
        })
        .collect();

    // Estimate removed seconds using the exact breath-padded excision semantics of viva-timeline.
    let estimated_removed_sec = estimate_excised_duration(&words, &delete_set, pad_sec);
    let now = unix_timestamp_now();
    let plan_seed = format!(
        "{asset_id}:{}:{pad_sec:.3}:{now}:{}",
        delete_word_ids.join(","),
        reason.as_deref().unwrap_or("")
    );
    let plan_id = format!("plan_{}", short_hash_hex(&plan_seed));

    let plan = SpeechCutPlan {
        plan_id: plan_id.clone(),
        asset_id: asset_id.clone(),
        delete_word_ids: delete_word_ids.clone(),
        pad_sec: round3(pad_sec),
        reason: reason.clone(),
        before_text: before_text.clone(),
        after_text: after_text.clone(),
        removed_words: removed_words.clone(),
        kept_word_count: kept_words.len(),
        estimated_removed_sec: round3(estimated_removed_sec),
        created_unix: now,
    };
    let saved_path = save_speech_plan(&dispatcher.workspace.root, &plan)?;

    Ok(json!({
        "ok": true,
        "plan_id": plan_id,
        "asset_id": asset_id,
        "delete_word_ids": delete_word_ids,
        "pad_sec": round3(pad_sec),
        "reason": reason,
        "before_text": before_text,
        "after_text": after_text,
        "removed_words": removed_words,
        "kept_word_count": kept_words.len(),
        "estimated_removed_sec": round3(estimated_removed_sec),
        "plan_path": saved_path
    }))
}

fn estimate_excised_duration(
    words: &[WordTimestamp],
    deleted_set: &HashSet<String>,
    breath_pad_sec: f64,
) -> f64 {
    let pad = breath_pad_sec.max(0.0);
    let mut spans: Vec<(f64, f64)> = Vec::new();
    let mut i = 0;
    while i < words.len() {
        if !deleted_set.contains(&words[i].word_id) {
            i += 1;
            continue;
        }
        let run_begin = i;
        let mut run_start = words[i].start_sec;
        let mut run_end = words[i].end_sec;
        i += 1;
        while i < words.len() && deleted_set.contains(&words[i].word_id) {
            run_start = run_start.min(words[i].start_sec);
            run_end = run_end.max(words[i].end_sec);
            i += 1;
        }
        let prev_kept = (0..run_begin)
            .rev()
            .find(|&k| !deleted_set.contains(&words[k].word_id))
            .map(|k| &words[k]);
        let next_kept = (i..words.len())
            .find(|&k| !deleted_set.contains(&words[k].word_id))
            .map(|k| &words[k]);
        let cut_start = match prev_kept {
            Some(prev) => (prev.end_sec + pad).min(run_start).max(prev.end_sec),
            None => run_start,
        };
        let cut_end = match next_kept {
            Some(next) => (next.start_sec - pad).max(run_end).min(next.start_sec),
            None => run_end,
        };
        if cut_end > cut_start + 1e-6 {
            if let Some(last) = spans.last_mut()
                && cut_start <= last.1 + 1e-6
            {
                last.1 = last.1.max(cut_end);
            } else {
                spans.push((cut_start, cut_end));
            }
        }
    }
    spans.iter().map(|(a, b)| (b - a).max(0.0)).sum()
}

fn tool_manage_sequences(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'action'"))?
        .trim()
        .to_ascii_lowercase();

    let source_dir = dispatcher.workspace.root.join("source");
    let manifest_path = source_dir.join("flova.html");

    let manifest = match action.as_str() {
        "list" => dispatcher.workspace.load_manifest()?,
        "create" => {
            let id = args
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("manage_sequences(create) requires 'id'"))?
                .to_string();
            let name = args
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or_else(|| id.clone());
            let href = args.get("href").and_then(Value::as_str).map(String::from);
            let width = args.get("width").and_then(Value::as_u64).map(|v| v as u32);
            let height = args.get("height").and_then(Value::as_u64).map(|v| v as u32);
            let fps = args.get("fps").and_then(Value::as_u64).map(|v| v as u32);
            let set_default = args
                .get("set_default")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            dispatcher
                .workspace
                .manage_sequences(SequenceAction::Create {
                    id,
                    name,
                    href,
                    width,
                    height,
                    fps,
                    set_default,
                })?
        }
        "duplicate" => {
            let new_id = args
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("manage_sequences(duplicate) requires new 'id'"))?
                .to_string();
            let current = dispatcher.workspace.load_manifest()?;
            let src_seq = if let Some(sid) = args.get("source_id").and_then(Value::as_str) {
                current
                    .sequences
                    .iter()
                    .find(|s| s.id == sid)
                    .ok_or_else(|| anyhow::anyhow!("Source sequence '{sid}' not found"))?
                    .clone()
            } else {
                current
                    .sequences
                    .iter()
                    .find(|s| s.is_default)
                    .or_else(|| current.sequences.first())
                    .ok_or_else(|| anyhow::anyhow!("No source sequence found to duplicate"))?
                    .clone()
            };
            let src_path = source_dir.join(&src_seq.href);
            let src_html = fs::read_to_string(&src_path).with_context(|| {
                format!("Failed to read source sequence {}", src_path.display())
            })?;
            let mut cloned_doc = TimelineDocument::from_html(&src_html)?;

            let new_name = args
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or_else(|| format!("{} (Copy)", src_seq.name));
            let width = args
                .get("width")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .unwrap_or(cloned_doc.width);
            let height = args
                .get("height")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .unwrap_or(cloned_doc.height);
            let fps = args
                .get("fps")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .unwrap_or(cloned_doc.fps);
            let href = args.get("href").and_then(Value::as_str).map(String::from);
            let set_default = args
                .get("set_default")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let updated = dispatcher
                .workspace
                .manage_sequences(SequenceAction::Create {
                    id: new_id.clone(),
                    name: new_name.clone(),
                    href,
                    width: Some(width),
                    height: Some(height),
                    fps: Some(fps),
                    set_default,
                })?;

            if let Some(created_entry) = updated.sequences.iter().find(|s| s.id == new_id) {
                cloned_doc.id = slugify(&new_id);
                cloned_doc.composition_id = new_id.clone();
                cloned_doc.title = new_name;
                cloned_doc.width = width;
                cloned_doc.height = height;
                cloned_doc.fps = fps;
                let fc2016 = validate_no_timeline_references(&cloned_doc, Some(&updated));
                if let Some(err) = fc2016.first() {
                    bail!("{}", err.message);
                }
                let dst_path = source_dir.join(&created_entry.href);
                fs::write(&dst_path, cloned_doc.to_html())?;
            }
            updated
        }
        "rename" => {
            let id = args
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("manage_sequences(rename) requires 'id'"))?
                .to_string();
            let new_name = args
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("manage_sequences(rename) requires 'name'"))?
                .to_string();
            dispatcher
                .workspace
                .manage_sequences(SequenceAction::Rename { id, new_name })?
        }
        "set_default" => {
            let id = args
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("manage_sequences(set_default) requires 'id'"))?
                .to_string();
            dispatcher
                .workspace
                .manage_sequences(SequenceAction::SetDefault { id })?
        }
        "archive" => {
            let id = args
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("manage_sequences(archive) requires 'id'"))?
                .to_string();
            dispatcher
                .workspace
                .manage_sequences(SequenceAction::Archive { id })?
        }
        "restore" => {
            let id = args
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("manage_sequences(restore) requires 'id'"))?
                .to_string();
            let raw_html = fs::read_to_string(&manifest_path)
                .with_context(|| format!("Failed to read {}", manifest_path.display()))?;
            let mut manifest = dispatcher.workspace.load_manifest()?;
            let mut archived = parse_archived_sequences_html(&raw_html)?;
            let pos = archived
                .iter()
                .position(|s| s.id == id)
                .ok_or_else(|| anyhow::anyhow!("Archived sequence '{id}' not found"))?;
            if manifest.sequences.iter().any(|s| s.id == id) {
                bail!("Active sequence '{id}' already exists");
            }
            let mut entry: SequenceEntry = archived.remove(pos);
            let old_href = entry.href.clone();
            let filename = Path::new(&old_href)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("restored.html")
                .to_string();
            let mut target_href = format!("timelines/{filename}");
            if manifest.sequences.iter().any(|s| s.href == target_href) {
                target_href = format!("timelines/{}.html", slugify(&entry.id));
            }
            let src_path = source_dir.join(&old_href);
            let dst_path = source_dir.join(&target_href);
            if src_path.exists() {
                if let Some(parent) = dst_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                let tl_html = fs::read_to_string(&src_path)?;
                let doc = TimelineDocument::from_html(&tl_html)?;
                let fc2016 = validate_no_timeline_references(&doc, Some(&manifest));
                if let Some(err) = fc2016.first() {
                    bail!("{}", err.message);
                }
                fs::rename(&src_path, &dst_path)?;
            }
            entry.href = target_href;
            entry.is_default = args
                .get("set_default")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if entry.is_default {
                for s in &mut manifest.sequences {
                    s.is_default = false;
                }
            }
            manifest.sequences.push(entry);
            let updated_html = write_project_manifest_html_with_archived(&manifest, &archived);
            let tmp = manifest_path.with_extension("html.tmp");
            fs::write(&tmp, updated_html)?;
            fs::rename(&tmp, &manifest_path)?;
            manifest
        }
        other => bail!(
            "Unsupported manage_sequences action '{other}' (expected list|create|duplicate|rename|set_default|archive|restore)"
        ),
    };

    let archived = fs::read_to_string(&manifest_path)
        .ok()
        .and_then(|h| parse_archived_sequences_html(&h).ok())
        .unwrap_or_default();
    let default_sequence_id = manifest
        .sequences
        .iter()
        .find(|s| s.is_default)
        .map(|s| s.id.clone());

    Ok(json!({
        "ok": true,
        "action": action,
        "project_id": manifest.project_id,
        "title": manifest.title,
        "default_sequence_id": default_sequence_id,
        "active_timeline": dispatcher.workspace.active_timeline_path(),
        "sequence_count": manifest.sequences.len(),
        "archived_count": archived.len(),
        "sequences": manifest.sequences,
        "archived_sequences": archived
    }))
}

fn tool_write_project_information(
    dispatcher: &mut VivaMcpDispatcher,
    args: &Value,
) -> Result<Value> {
    let raw_kind = args
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'kind'"))?
        .trim()
        .to_ascii_lowercase();
    let canonical_kind = match raw_kind.as_str() {
        "rule" => "rule",
        "best_take" | "best-take" => "best_take",
        "transcript_correction" | "transcript.correction" | "transcript-correction" => {
            "transcript_correction"
        }
        "design_doc" | "design-doc" | "design_blueprint" | "design.md" | "design" => "design_doc",
        other => bail!(
            "Unsupported project information kind '{other}' (expected rule|best_take|transcript_correction|design_doc)"
        ),
    };

    let key = args
        .get("key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("Missing non-empty 'key'"))?
        .to_string();
    let value = args
        .get("value")
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("Missing required 'value'"))?;

    if canonical_kind == "design_doc" {
        let markdown = value
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "For kind='design_doc', 'value' must be a non-empty Markdown string"
                )
            })?;
        let key_lower = key.to_ascii_lowercase();
        let (persisted_to, final_bytes) = if matches!(
            key_lower.as_str(),
            "full" | "replace" | "design.md" | "blueprint"
        ) {
            let path =
                viva_timeline::write_design_doc_atomic(&dispatcher.workspace.root, markdown)?;
            (path, markdown.len())
        } else {
            let title = dispatcher
                .workspace
                .load_manifest()
                .map(|m| m.title)
                .unwrap_or_else(|_| "Viva Project".to_string());
            let (path, _) = viva_timeline::ensure_design_doc_exists(
                &dispatcher.workspace.root,
                &title,
                "zh-CN",
            )?;
            let existing = std::fs::read_to_string(&path).unwrap_or_default();
            let updated = format!("{}\n- **{key}**: {markdown}\n", existing.trim_end());
            let saved =
                viva_timeline::write_design_doc_atomic(&dispatcher.workspace.root, &updated)?;
            (saved, updated.len())
        };
        return Ok(json!({
            "ok": true,
            "kind": "design_doc",
            "key": key,
            "persisted_to": persisted_to,
            "bytes": final_bytes
        }));
    }

    let mut store = load_project_info(&dispatcher.workspace.root);
    match canonical_kind {
        "rule" => {
            store.rules.insert(key.clone(), value.clone());
        }
        "best_take" => {
            store.best_takes.insert(key.clone(), value.clone());
        }
        "transcript_correction" => {
            store
                .transcript_corrections
                .insert(key.clone(), value.clone());
        }
        _ => {}
    }

    let now = unix_timestamp_now();
    if let Some(existing) = store
        .entries
        .iter_mut()
        .find(|e| e.kind == canonical_kind && e.key == key)
    {
        existing.value = value.clone();
        existing.updated_unix = now;
    } else {
        store.entries.push(ProjectInfoEntry {
            kind: canonical_kind.to_string(),
            key: key.clone(),
            value: value.clone(),
            updated_unix: now,
        });
    }

    let saved = save_project_info(&dispatcher.workspace.root, &store)?;
    Ok(json!({
        "ok": true,
        "kind": canonical_kind,
        "key": key,
        "value": value,
        "rules_count": store.rules.len(),
        "best_takes_count": store.best_takes.len(),
        "transcript_corrections_count": store.transcript_corrections.len(),
        "total_entries": store.entries.len(),
        "persisted_to": saved
    }))
}

fn tool_set_clip_overrides(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let clip_id = args
        .get("clip_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("Missing required 'clip_id'"))?;
    let clear = args.get("clear").and_then(Value::as_bool).unwrap_or(false);
    let merge = args.get("merge").and_then(Value::as_bool).unwrap_or(false);

    let mut doc = dispatcher.workspace.load_active_timeline()?;
    let fx_cat = global_catalog();

    let mut found = false;
    let mut final_overrides: Option<CanvasOverrideSet> = None;

    for track in &mut doc.tracks {
        for clip in &mut track.clips {
            if clip.id != clip_id {
                continue;
            }
            if track.locked {
                bail!("Track '{}' containing clip '{clip_id}' is locked", track.id);
            }
            found = true;

            if clear {
                clear_clip_overrides(clip);
                final_overrides = None;
            } else {
                let mut ov = if let Some(sub) = args.get("overrides") {
                    serde_json::from_value::<CanvasOverrideSet>(sub.clone())
                        .map_err(|e| anyhow::anyhow!("FC2401: invalid overrides object: {e}"))?
                } else if merge {
                    parse_clip_overrides(clip)?.unwrap_or_default()
                } else {
                    CanvasOverrideSet::default()
                };

                if let Some(v) = args.get("x").and_then(Value::as_f64) {
                    ov.x = Some(v);
                }
                if let Some(v) = args.get("y").and_then(Value::as_f64) {
                    ov.y = Some(v);
                }
                if let Some(v) = args.get("width").and_then(Value::as_f64) {
                    ov.width = Some(v);
                }
                if let Some(v) = args.get("height").and_then(Value::as_f64) {
                    ov.height = Some(v);
                }
                if let Some(v) = args
                    .get("scaleX")
                    .or_else(|| args.get("scale_x"))
                    .and_then(Value::as_f64)
                {
                    ov.scale_x = Some(v);
                }
                if let Some(v) = args
                    .get("scaleY")
                    .or_else(|| args.get("scale_y"))
                    .and_then(Value::as_f64)
                {
                    ov.scale_y = Some(v);
                }
                if let Some(v) = args.get("rotation").and_then(Value::as_f64) {
                    ov.rotation = Some(v);
                }
                if let Some(v) = args.get("opacity").and_then(Value::as_f64) {
                    ov.opacity = Some(v);
                }
                if let Some(mode) = args
                    .get("fitMode")
                    .or_else(|| args.get("fit_mode"))
                    .and_then(Value::as_str)
                {
                    ov.fit_mode = Some(mode.to_string());
                }
                if let Some(crop_val) = args.get("crop") {
                    let crop: CropInsets = serde_json::from_value(crop_val.clone())
                        .map_err(|e| anyhow::anyhow!("FC2401: invalid crop object: {e}"))?;
                    ov.crop = Some(crop);
                }

                set_clip_overrides(clip, &ov)?;
                final_overrides = parse_clip_overrides(clip)?;
            }
            break;
        }
        if found {
            break;
        }
    }

    if !found {
        bail!("Clip '{clip_id}' not found in active timeline");
    }

    let diags = doc.validate_in_workspace(&dispatcher.workspace.root, |id| fx_cat.contains(id));
    let errors: Vec<_> = diags
        .iter()
        .filter(|d| d.severity == DiagnosticSeverity::Error)
        .collect();
    if !errors.is_empty() {
        bail!(
            "set_clip_overrides validation failed: {}",
            serde_json::to_string(&errors)?
        );
    }

    let default_msg = if clear {
        format!("Clear canvas overrides on {clip_id}")
    } else {
        format!("Set canvas overrides on {clip_id}")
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
        "overrides": final_overrides,
        "diagnostics": diags,
        "revision_id": rev.revision_id,
        "bundle_hash": rev.bundle_hash
    }))
}

fn tool_git_pack(dispatcher: &mut VivaMcpDispatcher, args: &Value) -> Result<Value> {
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("Missing required 'action'"))?
        .trim()
        .to_ascii_lowercase();
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("Missing required non-empty 'path'"))?;

    match action.as_str() {
        "export" => {
            let out_path = resolve_sandboxed_write_path(&dispatcher.workspace.root, raw_path)?;
            let message = args
                .get("message")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Viva workspace Git PACK export");
            let summary = dispatcher
                .workspace
                .export_git_pack_file(&out_path, message)?;
            Ok(json!({
                "ok": true,
                "action": "export",
                "path": out_path,
                "message": message,
                "pack_checksum_sha1": summary.pack_checksum_sha1,
                "object_count": summary.object_count,
                "file_count": summary.file_count,
                "pack_bytes": summary.pack_bytes
            }))
        }
        "import" => {
            let in_path = resolve_sandboxed_read_path(&dispatcher.workspace.root, raw_path)?;
            let report = dispatcher.workspace.import_git_pack_file(&in_path)?;
            Ok(json!({
                "ok": true,
                "action": "import",
                "path": in_path,
                "pack_checksum_sha1": report.pack_checksum_sha1,
                "message": report.message,
                "restored_count": report.restored_files.len(),
                "restored_files": report.restored_files,
                "object_count": report.object_count,
                "active_timeline": dispatcher.workspace.active_timeline_path()
            }))
        }
        other => bail!("Unsupported git_pack action '{other}' (expected export|import)"),
    }
}

pub(crate) fn join_word_texts(words: &[WordTimestamp]) -> String {
    let mut out = String::new();
    for (idx, w) in words.iter().enumerate() {
        if idx > 0 {
            let prev_cjk = words[idx - 1].text.chars().last().is_some_and(is_cjk_char);
            let curr_cjk = w.text.chars().next().is_some_and(is_cjk_char);
            if !(prev_cjk && curr_cjk) {
                out.push(' ');
            }
        }
        out.push_str(&w.text);
    }
    out
}

fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3000..=0x303F
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFF00..=0xFFEF
    )
}

pub(crate) fn is_filler_token(raw: &str) -> bool {
    let clean = raw
        .trim()
        .trim_matches(|c: char| !c.is_alphanumeric() && !is_cjk_char(c))
        .to_ascii_lowercase();
    matches!(
        clean.as_str(),
        "um" | "uh"
            | "umm"
            | "uhh"
            | "er"
            | "erm"
            | "ah"
            | "hmm"
            | "嗯"
            | "呃"
            | "啊"
            | "那个"
            | "就是"
            | "然后"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editorial_tools::{media_map_path, save_media_map};
    use crate::mcp_server::VivaMcpDispatcher;
    use std::f64::consts::PI;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use viva_apple_sys::tts_synthesize_to_wav;
    use viva_coreai::{WavAudio, image as viva_image, write_wav_pcm16};
    use viva_render::{ExportFormat, export_sequence};
    use viva_timeline::{Clip, ClipKind, ComponentBackend, Track};

    fn unique_workflow_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "viva-mcp-workflow-{label}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp workflow dir");
        dir
    }

    fn write_stereo_tone_wav(path: &Path, duration_sec: f64, sample_rate: u32) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let frames = (duration_sec * f64::from(sample_rate)).round() as usize;
        let mut left = Vec::with_capacity(frames);
        let mut right = Vec::with_capacity(frames);
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        for i in 0..frames {
            let t = i as f64 / f64::from(sample_rate);
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let noise = (((rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64
                / ((1u64 << 53) as f64))
                * 2.0
                - 1.0)
                * 0.03;
            let voice = if (0.3..1.4).contains(&t) {
                0.28 * (2.0 * PI * 220.0 * t).sin() + 0.14 * (2.0 * PI * 440.0 * t).sin()
            } else {
                0.0
            };
            let music_l = 0.12 * (2.0 * PI * 330.0 * t).sin();
            let music_r = 0.12 * (2.0 * PI * 495.0 * t).sin();
            left.push((voice + music_l + noise).clamp(-0.98, 0.98) as f32);
            right.push((voice + music_r + noise).clamp(-0.98, 0.98) as f32);
        }
        let wav = WavAudio::from_stereo(sample_rate, &left, &right);
        write_wav_pcm16(path, &wav).expect("write stereo tone wav");
    }

    /// Synthesizes a realistic studio product photograph (a shadowed, shaded 3D-like bottle/box
    /// centered on a uniform white cyclorama backdrop) so Apple Vision's
    /// `VNGenerateForegroundInstanceMaskRequest` reliably isolates the foreground object.
    fn write_product_subject_png(path: &Path, width: u32, height: u32) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut frame = RgbaFrame::new_solid(width, height, [242, 244, 248, 255]);
        let cx = width as f32 * 0.5;
        let cy = height as f32 * 0.54;
        for y in 0..height {
            for x in 0..width {
                let fx = x as f32;
                let fy = y as f32;
                // Bottle body + neck + cap with cylindrical specular shading
                let in_body = (fx - cx).abs() < width as f32 * 0.16
                    && fy > height as f32 * 0.34
                    && fy < height as f32 * 0.82;
                let in_neck = (fx - cx).abs() < width as f32 * 0.06
                    && fy >= height as f32 * 0.22
                    && fy <= height as f32 * 0.35;
                let in_cap = (fx - cx).abs() < width as f32 * 0.075
                    && fy >= height as f32 * 0.15
                    && fy < height as f32 * 0.23;
                let in_label = (fx - cx).abs() < width as f32 * 0.13
                    && fy > height as f32 * 0.46
                    && fy < height as f32 * 0.68;

                if in_cap {
                    let shade = 1.0 - ((fx - cx).abs() / (width as f32 * 0.08)) * 0.45;
                    frame.set_pixel(
                        x,
                        y,
                        [
                            (32.0 * shade) as u8,
                            (36.0 * shade) as u8,
                            (44.0 * shade) as u8,
                            255,
                        ],
                    );
                } else if in_label {
                    let nx = (fx - cx) / (width as f32 * 0.16);
                    let spec = (-((nx + 0.35) * 4.5).powi(2)).exp() * 30.0;
                    let stripe = ((y / 8) % 2) == 0;
                    let base = if stripe {
                        [230.0, 175.0, 72.0]
                    } else {
                        [248.0, 240.0, 224.0]
                    };
                    frame.set_pixel(
                        x,
                        y,
                        [
                            (base[0] + spec).min(255.0) as u8,
                            (base[1] + spec).min(255.0) as u8,
                            (base[2] + spec).min(255.0) as u8,
                            255,
                        ],
                    );
                } else if in_body || in_neck {
                    let nx = (fx - cx) / (width as f32 * 0.16);
                    let lambert = (1.0 - (nx * 0.7).powi(2)).max(0.25);
                    let spec = (-((nx + 0.38) * 5.0).powi(2)).exp() * 145.0;
                    let r = (24.0 * lambert + spec).min(255.0) as u8;
                    let g = (98.0 * lambert + spec).min(255.0) as u8;
                    let b = (168.0 * lambert + spec).min(255.0) as u8;
                    frame.set_pixel(x, y, [r, g, b, 255]);
                } else {
                    // Subtle studio vignette / soft floor shadow
                    let dx = (fx - cx) / (width as f32 * 0.22);
                    let dy = (fy - (height as f32 * 0.83)) / (height as f32 * 0.045);
                    let dist2 = dx * dx + dy * dy;
                    if dist2 < 1.0 && fy >= cy {
                        let k = 0.72 + 0.28 * dist2;
                        frame.set_pixel(
                            x,
                            y,
                            [(242.0 * k) as u8, (244.0 * k) as u8, (248.0 * k) as u8, 255],
                        );
                    }
                }
            }
        }
        save_frame_png(&frame, path).expect("write product subject png");
    }

    #[test]
    fn test_import_local_media_avurlasset_native_on_real_wav_and_mp4() {
        let root = unique_workflow_dir("avurlasset-probe");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        // 1. Real WAV
        let wav_path = root.join("media/real-tone.wav");
        write_stereo_tone_wav(&wav_path, 1.8, 48_000);
        let imp_wav = mcp
            .call_tool(
                "import_local_media",
                &json!({ "path": "media/real-tone.wav", "asset_id": "real-tone" }),
            )
            .expect("import real wav");
        assert_eq!(imp_wav["probe_method"], "avurlasset_native");
        assert_eq!(imp_wav["media_kind"], "audio");
        assert!((imp_wav["duration_sec"].as_f64().unwrap() - 1.8).abs() < 0.1);

        // 2. Real MP4 encoded via Viva's canonical export_sequence (VideoToolbox / AVAssetWriter)
        let mut short_doc = mcp.workspace.load_active_timeline().unwrap();
        short_doc.width = 320;
        short_doc.height = 180;
        short_doc.fps = 15;
        short_doc.duration = 1.0;
        let mp4_path = root.join("media/real-clip.mp4");
        fs::create_dir_all(mp4_path.parent().unwrap()).unwrap();
        export_sequence(
            &mcp.compositor,
            &short_doc,
            ExportFormat::Mp4,
            &mp4_path,
            Some(&root),
        )
        .expect("export real test mp4");

        let imp_mp4 = mcp
            .call_tool(
                "import_local_media",
                &json!({ "path": "media/real-clip.mp4", "asset_id": "real-clip" }),
            )
            .expect("import real mp4");
        assert_eq!(imp_mp4["probe_method"], "avurlasset_native");
        assert_eq!(imp_mp4["media_kind"], "video");
        assert_eq!(imp_mp4["width"], 320);
        assert_eq!(imp_mp4["height"], 180);
        assert!(imp_mp4["duration_sec"].as_f64().unwrap() >= 0.8);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_speech_analyzer_transcript_plan_and_canonical_apply_speech_edit_links_and_anchors() {
        let root = unique_workflow_dir("speech-e2e");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        // 1. Synthesize real Mandarin TTS WAV on macOS AVSpeechSynthesizer
        let tts_wav = root.join("media/mandarin-aroll.wav");
        fs::create_dir_all(tts_wav.parent().unwrap()).unwrap();
        let frames = tts_synthesize_to_wav(
            "欢迎使用原生视频剪辑工作台，今天我们演示语音精剪与字幕联动。",
            "zh-CN",
            &tts_wav,
        )
        .expect("synthesize Mandarin TTS WAV");
        assert!(frames > 0);

        let imp = mcp
            .call_tool(
                "import_local_media",
                &json!({ "path": "media/mandarin-aroll.wav", "asset_id": "mandarin-aroll" }),
            )
            .expect("import mandarin wav");
        assert_eq!(imp["probe_method"], "avurlasset_native");
        let dur = imp["duration_sec"].as_f64().unwrap();
        assert!(dur > 1.0);

        // 2. Run request_analysis(capability: "transcript") -> real macOS 27 SpeechAnalyzer ANE
        let analysis = mcp
            .call_tool(
                "request_analysis",
                &json!({
                    "asset_id": "mandarin-aroll",
                    "capability": "transcript",
                    "language": "zh-CN"
                }),
            )
            .expect("request_analysis transcript failed");
        assert_eq!(analysis["ok"], true);
        let word_count = analysis["word_count"].as_u64().unwrap() as usize;
        assert!(
            word_count >= 3,
            "Expected >= 3 transcribed words from Mandarin TTS WAV, got {word_count}: {analysis}"
        );

        // Verify words persisted to .viva/media-map.json and pick an interior deletion span + later anchor word
        let tr = mcp
            .call_tool(
                "get_transcript",
                &json!({ "asset_id": "mandarin-aroll", "include_words": true }),
            )
            .expect("get_transcript");
        let words_arr = tr["words"].as_array().unwrap();
        assert_eq!(words_arr.len(), word_count);
        let mid_idx = word_count / 3;
        let del_word_id = words_arr[mid_idx]["word_id"].as_str().unwrap().to_string();
        let anchor_word_id = words_arr[word_count - 1]["word_id"]
            .as_str()
            .unwrap()
            .to_string();
        let anchor_word_orig_start = words_arr[word_count - 1]["start_sec"].as_f64().unwrap();

        // 3. Build a talking-head timeline with paired <video> + <audio> sharing `pair-deadbeef`
        //    and a caption clip anchored via `data-fc-anchor="asset:mandarin-aroll#w:<anchor_word_id>"`.
        let doc = TimelineDocument {
            id: "talking-head".to_string(),
            composition_id: "main".to_string(),
            title: "Talking Head Speech Edit Test".to_string(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: dur,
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
                        id: "cap-tail".to_string(),
                        label: Some("Tail Caption".to_string()),
                        start: anchor_word_orig_start,
                        duration: 0.6,
                        playback_rate: None,
                        volume: None,
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: Some(format!("asset:mandarin-aroll#w:{anchor_word_id}")),
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Component {
                            composition_src: "components/viva-caption/index.html".to_string(),
                            backend: ComponentBackend::Native,
                            playback_start: 0.0,
                            variables: BTreeMap::from([(
                                "text".to_string(),
                                json!("语音精剪与字幕联动"),
                            )]),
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
                        id: "aroll-v".to_string(),
                        label: Some("A-Roll Video".to_string()),
                        start: 0.0,
                        duration: dur,
                        playback_rate: Some(1.0),
                        volume: Some(1.0),
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: Some("pair-deadbeef".to_string()),
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Video {
                            src: "@project/media/mandarin-aroll.wav".to_string(),
                            media_start: 0.0,
                            muted: true,
                        },
                    }],
                },
                Track {
                    id: "audio-1".to_string(),
                    name: "Detached Mic Audio".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "aroll-a".to_string(),
                        label: Some("A-Roll Mic".to_string()),
                        start: 0.0,
                        duration: dur,
                        playback_rate: Some(1.0),
                        volume: Some(1.0),
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: Some("pair-deadbeef".to_string()),
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Audio {
                            src: "@project/media/mandarin-mic.wav".to_string(),
                            media_start: 0.0,
                        },
                    }],
                },
            ],
        };
        mcp.workspace
            .write_active_timeline(&doc, "Setup paired talking-head timeline")
            .unwrap();

        // 4. Plan speech edit (CutPlan saved to .viva/speech-plans/<plan_id>.json)
        let plan = mcp
            .call_tool(
                "plan_speech_edit",
                &json!({
                    "asset_id": "mandarin-aroll",
                    "delete_word_ids": [del_word_id],
                    "pad_sec": 0.02,
                    "reason": "Remove interior word to test paired split & anchor shift"
                }),
            )
            .expect("plan_speech_edit failed");
        assert_eq!(plan["ok"], true);
        let plan_id = plan["plan_id"].as_str().unwrap().to_string();
        assert!(plan_id.starts_with("plan_"));
        assert!(speech_plan_path(&root, &plan_id).unwrap().is_file());
        assert_eq!(plan["removed_words"].as_array().unwrap().len(), 1);
        assert_eq!(
            plan["kept_word_count"].as_u64().unwrap() as usize,
            word_count - 1
        );
        assert!(plan["estimated_removed_sec"].as_f64().unwrap() > 0.0);
        assert_ne!(plan["before_text"], plan["after_text"]);

        // 5. Execute apply_speech_edit using ONLY plan_id -> canonical viva_timeline engine!
        let applied = mcp
            .call_tool("apply_speech_edit", &json!({ "plan_id": plan_id }))
            .expect("apply_speech_edit(plan_id) failed");
        assert_eq!(applied["ok"], true);
        assert_eq!(
            applied["engine"],
            "viva_timeline::apply_speech_word_deletions"
        );
        assert_eq!(applied["plan_id"], plan_id);
        let new_links = applied["new_link_groups"].as_array().unwrap();
        assert!(
            new_links.len() >= 2,
            "Expected fresh pair-<hex> link groups for split video+audio pairs, got {new_links:?}"
        );
        assert!(
            applied["updated_anchors_count"].as_u64().unwrap() >= 1,
            "Expected data-fc-anchor caption to reconcile"
        );

        // Verify paired <video> and <audio> clips share matching fresh pair-<hex> link_groups!
        let updated_doc = mcp.workspace.load_active_timeline().unwrap();
        let v_clips = &updated_doc
            .tracks
            .iter()
            .find(|t| t.id == "video-1")
            .unwrap()
            .clips;
        let a_clips = &updated_doc
            .tracks
            .iter()
            .find(|t| t.id == "audio-1")
            .unwrap()
            .clips;
        assert_eq!(v_clips.len(), 2, "Video clip must split into 2 segments");
        assert_eq!(a_clips.len(), 2, "Paired audio clip must split in lockstep");
        for (vc, ac) in v_clips.iter().zip(a_clips.iter()) {
            let v_lg = vc.link_group.as_deref().expect("video segment link_group");
            let a_lg = ac.link_group.as_deref().expect("audio segment link_group");
            assert!(v_lg.starts_with("pair-"), "Expected pair-<hex>, got {v_lg}");
            assert_eq!(
                v_lg, a_lg,
                "Split video and audio must keep matching pair IDs"
            );
            assert_ne!(v_lg, "pair-deadbeef", "Split pairs must receive fresh IDs");
        }

        // Verify data-fc-anchor caption shifted earlier after interior deletion!
        let cap_tail = updated_doc
            .tracks
            .iter()
            .find(|t| t.id == "captions")
            .unwrap()
            .clips
            .iter()
            .find(|c| c.id == "cap-tail")
            .unwrap();
        assert!(
            cap_tail.start < anchor_word_orig_start - 0.01,
            "Anchored caption should shift earlier: before={anchor_word_orig_start}, after={}",
            cap_tail.start
        );

        let lint = mcp.call_tool("lint_and_validate", &json!({})).unwrap();
        assert_eq!(lint["valid"], true);
        assert_eq!(lint["error_count"], 0);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_request_analysis_retakes_stores_speech_retakes_in_media_map() {
        let root = unique_workflow_dir("retakes");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        mcp.media_map.assets.insert(
            "take-01".to_string(),
            MediaAssetEntry {
                asset_id: "take-01".to_string(),
                display_name: "take-01.mp4".to_string(),
                media_path: "@project/media/take-01.mp4".to_string(),
                duration_sec: 4.0,
                width: Some(1920),
                height: Some(1080),
                words: vec![],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );
        mcp.media_map.assets.insert(
            "take-02".to_string(),
            MediaAssetEntry {
                asset_id: "take-02".to_string(),
                display_name: "take-02.mp4".to_string(),
                media_path: "@project/media/take-02.mp4".to_string(),
                duration_sec: 4.0,
                width: Some(1920),
                height: Some(1080),
                words: vec![],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );
        mcp.media_map.observations.push(MediaObservation {
            id: "obs_t1".to_string(),
            asset_id: "take-01".to_string(),
            analysis_key: "speech.transcript".to_string(),
            start_sec: 0.2,
            end_sec: 3.4,
            text: "um welcome to viva native video editor on apple silicon".to_string(),
            speaker: Some("S1".to_string()),
            receipt_id: None,
        });
        mcp.media_map.observations.push(MediaObservation {
            id: "obs_t2".to_string(),
            asset_id: "take-02".to_string(),
            analysis_key: "speech.transcript".to_string(),
            start_sec: 0.1,
            end_sec: 3.2,
            text: "welcome to viva native video editor on apple silicon".to_string(),
            speaker: Some("S1".to_string()),
            receipt_id: None,
        });
        save_media_map(&root, &mcp.media_map).unwrap();

        let res = mcp
            .call_tool(
                "request_analysis",
                &json!({
                    "capability": "retakes",
                    "asset_ids": ["take-01", "take-02"]
                }),
            )
            .expect("request_analysis retakes failed");
        assert_eq!(res["ok"], true);
        assert_eq!(res["retake_group_count"], 1);
        assert_eq!(res["retake_groups"][0]["suggested_take_id"], "take-02#t1");
        assert!(res["stored_observations"].as_u64().unwrap() >= 2);
        assert!(media_map_path(&root).exists());

        // Reload in a fresh dispatcher and query MediaMap for "speech.retakes"
        let mut mcp2 = VivaMcpDispatcher::open(&root).expect("reopen dispatcher");
        let q = mcp2
            .call_tool(
                "query_media_map",
                &json!({
                    "asset_id": "take-02",
                    "analysis_key": "speech.retakes",
                    "text_contains": "best-take"
                }),
            )
            .expect("query speech.retakes");
        assert_eq!(q["truth"], "proven-true");
        assert_eq!(q["matches"].as_array().unwrap().len(), 1);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_process_media_denoise_vocals_extract_audio_and_product_mask() {
        let root = unique_workflow_dir("process-media");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        let stereo_wav = root.join("media/noisy-stereo.wav");
        write_stereo_tone_wav(&stereo_wav, 1.6, 48_000);
        mcp.call_tool(
            "import_local_media",
            &json!({ "path": "media/noisy-stereo.wav", "asset_id": "noisy-stereo" }),
        )
        .expect("import stereo wav");

        // 1. denoise_speech -> dpdfnet2-48k
        let denoised = mcp
            .call_tool(
                "process_media",
                &json!({
                    "operation": "denoise_speech",
                    "asset_id": "noisy-stereo"
                }),
            )
            .expect("process_media denoise_speech failed");
        assert_eq!(denoised["ok"], true);
        let d_out = &denoised["outputs"][0];
        assert!(PathBuf::from(d_out["path"].as_str().unwrap()).is_file());
        assert!(
            d_out["media_ref"]
                .as_str()
                .unwrap()
                .starts_with("@project/outputs/processed/")
        );
        assert!(
            mcp.media_map
                .assets
                .contains_key(d_out["asset_id"].as_str().unwrap())
        );

        // 2. separate_vocals -> uvr-mdx-voc-ft (registers BOTH vocals and instrumental)
        let stems = mcp
            .call_tool(
                "process_media",
                &json!({
                    "operation": "separate_vocals",
                    "asset_id": "noisy-stereo"
                }),
            )
            .expect("process_media separate_vocals failed");
        assert_eq!(stems["outputs"].as_array().unwrap().len(), 2);
        for item in stems["outputs"].as_array().unwrap() {
            assert!(PathBuf::from(item["path"].as_str().unwrap()).is_file());
            assert!(
                mcp.media_map
                    .assets
                    .contains_key(item["asset_id"].as_str().unwrap())
            );
        }

        // 3. extract_audio -> viva_apple_sys::extract_audio_to_wav(48kHz, 2ch)
        let extracted = mcp
            .call_tool(
                "process_media",
                &json!({
                    "operation": "extract_audio",
                    "asset_id": "noisy-stereo",
                    "output_name": "clean-extracted"
                }),
            )
            .expect("process_media extract_audio failed");
        assert_eq!(extracted["ok"], true);
        let ex_out = &extracted["outputs"][0];
        assert!(PathBuf::from(ex_out["path"].as_str().unwrap()).is_file());
        assert_eq!(extracted["metadata"]["sample_rate"], 48_000.0);

        // 4. product_mask -> Apple Vision VNGenerateForegroundInstanceMaskRequest
        let prod_png = root.join("media/studio-bottle.png");
        write_product_subject_png(&prod_png, 512, 512);
        mcp.call_tool(
            "import_local_media",
            &json!({ "path": "media/studio-bottle.png", "asset_id": "studio-bottle" }),
        )
        .expect("import studio-bottle");

        let mask = mcp
            .call_tool(
                "process_media",
                &json!({
                    "operation": "product_mask",
                    "asset_id": "studio-bottle"
                }),
            )
            .expect("process_media product_mask failed");
        assert_eq!(mask["ok"], true);
        let m_out = &mask["outputs"][0];
        let mask_path = PathBuf::from(m_out["path"].as_str().unwrap());
        assert!(mask_path.is_file());
        assert_eq!(
            viva_image::image_dimensions(&mask_path).unwrap(),
            (512, 512)
        );
        assert!(
            mcp.media_map
                .assets
                .contains_key(m_out["asset_id"].as_str().unwrap())
        );

        // 5. Reload MediaMap in a fresh dispatcher to verify cross-process persistence of all outputs
        let mcp2 = VivaMcpDispatcher::open(&root).expect("reopen dispatcher");
        assert!(
            mcp2.media_map
                .assets
                .contains_key(d_out["asset_id"].as_str().unwrap())
        );
        assert!(
            mcp2.media_map
                .assets
                .contains_key(m_out["asset_id"].as_str().unwrap())
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_capture_frames_receipt_manage_sequences_project_info_models_and_overrides() {
        let root = unique_workflow_dir("workflow-suite");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");
        fs::create_dir_all(root.join("media")).unwrap();
        fs::write(root.join("media/opening-aroll.mp4"), b"demo-aroll").unwrap();
        fs::write(root.join("media/product-closeup.mp4"), b"demo-broll").unwrap();

        // 1. list_model_capabilities (full 46 catalog + capability filter + model_id filter)
        let all_models = mcp
            .call_tool("list_model_capabilities", &json!({}))
            .expect("list_model_capabilities all");
        assert_eq!(all_models["total_catalog"], 46);
        assert_eq!(all_models["count"], 46);
        assert_eq!(all_models["zero_download_system_ready"], true);
        assert!(all_models["hardware_status"].is_object());

        let asr_models = mcp
            .call_tool(
                "list_model_capabilities",
                &json!({ "capability": "transcript" }),
            )
            .expect("list_model_capabilities filtered");
        assert!(asr_models["count"].as_u64().unwrap() >= 5);

        let one_model = mcp
            .call_tool(
                "list_model_capabilities",
                &json!({ "model_id": "dpdfnet2-48k" }),
            )
            .expect("list_model_capabilities by id");
        assert_eq!(one_model["count"], 1);
        assert_eq!(one_model["models"][0]["id"], "dpdfnet2-48k");

        // 2. capture_frames + record_observations using authentic capture_frames receipt_id
        let cap = mcp
            .call_tool(
                "capture_frames",
                &json!({
                    "asset_id": "aroll-01",
                    "timestamps": [0.5, 2.0, 5.5]
                }),
            )
            .expect("capture_frames failed");
        assert_eq!(cap["ok"], true);
        let cap_receipt = cap["receipt_id"].as_str().unwrap().to_string();
        assert!(cap_receipt.starts_with("rcpt_"));
        let frames = cap["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 3);
        for f in frames {
            let p = PathBuf::from(f["path"].as_str().unwrap());
            assert!(p.is_file());
            assert!(p.to_string_lossy().contains("outputs/captures"));
        }

        let obs = mcp
            .call_tool(
                "record_observations",
                &json!({
                    "asset_id": "aroll-01",
                    "receipt_id": cap_receipt,
                    "analysis_key": "visual.observation",
                    "start_sec": 0.5,
                    "end_sec": 2.0,
                    "text": "Full-res capture shows Viva hero card and A-roll frame"
                }),
            )
            .expect("record_observations with capture_frames receipt must succeed");
        assert_eq!(obs["recorded_count"], 1);

        // 3. manage_sequences full lifecycle (list -> create -> duplicate -> rename -> set_default -> archive -> restore)
        let seq_list = mcp
            .call_tool("manage_sequences", &json!({ "action": "list" }))
            .expect("manage_sequences list");
        assert_eq!(seq_list["sequence_count"], 1);

        let seq_created = mcp
            .call_tool(
                "manage_sequences",
                &json!({
                    "action": "create",
                    "id": "seq_vertical",
                    "name": "竖屏抖音版 9:16",
                    "width": 1080,
                    "height": 1920,
                    "fps": 30
                }),
            )
            .expect("manage_sequences create");
        assert_eq!(seq_created["sequence_count"], 2);

        let seq_dup = mcp
            .call_tool(
                "manage_sequences",
                &json!({
                    "action": "duplicate",
                    "id": "seq_cutdown",
                    "source_id": "seq_main",
                    "name": "30s 精简版"
                }),
            )
            .expect("manage_sequences duplicate");
        assert_eq!(seq_dup["sequence_count"], 3);

        let seq_ren = mcp
            .call_tool(
                "manage_sequences",
                &json!({
                    "action": "rename",
                    "id": "seq_vertical",
                    "name": "抖音竖屏主成片 9:16"
                }),
            )
            .expect("manage_sequences rename");
        assert!(
            seq_ren["sequences"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["id"] == "seq_vertical" && s["name"] == "抖音竖屏主成片 9:16")
        );

        let seq_def = mcp
            .call_tool(
                "manage_sequences",
                &json!({ "action": "set_default", "id": "seq_vertical" }),
            )
            .expect("manage_sequences set_default");
        assert_eq!(seq_def["default_sequence_id"], "seq_vertical");

        let seq_arch = mcp
            .call_tool(
                "manage_sequences",
                &json!({ "action": "archive", "id": "seq_cutdown" }),
            )
            .expect("manage_sequences archive");
        assert_eq!(seq_arch["sequence_count"], 2);
        assert_eq!(seq_arch["archived_count"], 1);

        let seq_rest = mcp
            .call_tool(
                "manage_sequences",
                &json!({ "action": "restore", "id": "seq_cutdown" }),
            )
            .expect("manage_sequences restore");
        assert_eq!(seq_rest["sequence_count"], 3);
        assert_eq!(seq_rest["archived_count"], 0);

        // Switch default back to seq_main for clip overrides check
        mcp.call_tool(
            "manage_sequences",
            &json!({ "action": "set_default", "id": "seq_main" }),
        )
        .unwrap();

        // 4. write_project_information (rule, best_take, transcript_correction) + get_project_context
        mcp.call_tool(
            "write_project_information",
            &json!({
                "kind": "rule",
                "key": "subtitle_style",
                "value": "Bold PingFang SC, yellow highlight on active word"
            }),
        )
        .expect("write rule");
        mcp.call_tool(
            "write_project_information",
            &json!({
                "kind": "best_take",
                "key": "hook_line_1",
                "value": { "asset_id": "aroll-01", "take_id": "aroll-01#t2" }
            }),
        )
        .expect("write best_take");
        mcp.call_tool(
            "write_project_information",
            &json!({
                "kind": "transcript_correction",
                "key": "维瓦",
                "value": "Viva"
            }),
        )
        .expect("write transcript_correction");
        mcp.call_tool(
            "write_project_information",
            &json!({
                "kind": "design_doc",
                "key": "full",
                "value": "# 剪辑设计蓝图\n\n## 2. 硬性创作约束\n- 全片节奏干脆利落\n"
            }),
        )
        .expect("write full DESIGN.md");
        mcp.call_tool(
            "write_project_information",
            &json!({
                "kind": "design_doc",
                "key": "Act 1 调整",
                "value": "开场精简至 3.2 秒并叠加高对比主标题"
            }),
        )
        .expect("append decision note to DESIGN.md");
        assert!(project_info_path(&root).is_file());
        assert!(root.join("DESIGN.md").is_file());

        let ctx = mcp
            .call_tool("get_project_context", &json!({}))
            .expect("get_project_context");
        assert_eq!(ctx["design_blueprint"]["exists"], true);
        assert!(
            ctx["design_blueprint"]["content"]
                .as_str()
                .unwrap()
                .contains("全片节奏干脆利落")
        );
        assert!(
            ctx["design_blueprint"]["content"]
                .as_str()
                .unwrap()
                .contains("开场精简至 3.2 秒并叠加高对比主标题")
        );
        assert_eq!(ctx["sequences"].as_array().unwrap().len(), 3);
        assert!(ctx["asset_count"].as_u64().unwrap() >= 2);
        assert_eq!(
            ctx["project_information"]["rules"]["subtitle_style"],
            "Bold PingFang SC, yellow highlight on active word"
        );
        assert_eq!(
            ctx["project_information"]["best_takes"]["hook_line_1"]["take_id"],
            "aroll-01#t2"
        );
        assert_eq!(
            ctx["project_information"]["transcript_corrections"]["维瓦"],
            "Viva"
        );
        assert_eq!(ctx["catalog_counts"]["builtin_effects"], 328);
        assert_eq!(ctx["catalog_counts"]["coreai_models"], 46);

        // 5. set_clip_overrides (ADR-042 valid set + FC2401 rejection + clear)
        let ov_set = mcp
            .call_tool(
                "set_clip_overrides",
                &json!({
                    "clip_id": "shot-a",
                    "x": 40.0,
                    "y": -20.0,
                    "scaleX": 1.15,
                    "scaleY": 1.15,
                    "opacity": 0.92,
                    "fitMode": "cover",
                    "crop": { "top": 5.0, "right": 10.0, "bottom": 5.0, "left": 10.0 }
                }),
            )
            .expect("set_clip_overrides failed");
        assert_eq!(ov_set["ok"], true);
        assert_eq!(ov_set["overrides"]["fitMode"], "cover");
        assert_eq!(ov_set["overrides"]["scaleX"], 1.15);

        let html = mcp.call_tool("read_timeline_html", &json!({})).unwrap();
        assert!(
            html["html"]
                .as_str()
                .unwrap()
                .contains("data-fc-overrides=")
        );

        // Reject invalid FC2401 crop sum > 99%
        let err_crop = mcp
            .call_tool(
                "set_clip_overrides",
                &json!({
                    "clip_id": "shot-a",
                    "crop": { "left": 60.0, "right": 50.0 }
                }),
            )
            .expect_err("Expected FC2401 invalid crop error");
        assert!(err_crop.to_string().contains("FC2401"));

        // Clear overrides cleanly
        let ov_clear = mcp
            .call_tool(
                "set_clip_overrides",
                &json!({ "clip_id": "shot-a", "clear": true }),
            )
            .expect("clear clip overrides");
        assert_eq!(ov_clear["cleared"], true);
        assert!(ov_clear["overrides"].is_null());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_git_pack_mcp_export_import_roundtrip_and_sandbox() {
        let root = unique_workflow_dir("git-pack-mcp");
        let outside_dir = unique_workflow_dir("git-pack-outside");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        // 1. Mutate active timeline to a distinctive V1 state
        let mut doc_v1 = mcp.workspace.load_active_timeline().unwrap();
        doc_v1.title = "GitPack Checkpoint Alpha".to_string();
        mcp.call_tool(
            "write_timeline_html",
            &json!({ "html": doc_v1.to_html(), "commit_message": "Alpha state" }),
        )
        .expect("write v1 timeline");

        // 2. Export workspace source/ to a sandboxed .pack file
        let exported = mcp
            .call_tool(
                "git_pack",
                &json!({
                    "action": "export",
                    "path": "outputs/packs/alpha.pack",
                    "message": "Checkpoint Alpha v1"
                }),
            )
            .expect("git_pack export failed");
        assert_eq!(exported["ok"], true);
        assert_eq!(exported["action"], "export");
        assert_eq!(exported["pack_checksum_sha1"].as_str().unwrap().len(), 40);
        assert!(exported["file_count"].as_u64().unwrap() >= 2);
        assert!(exported["pack_bytes"].as_u64().unwrap() > 32);
        let pack_path = root.join("outputs/packs/alpha.pack");
        assert!(pack_path.is_file());

        // 3. Overwrite timeline with a different V2 state
        let mut doc_v2 = mcp.workspace.load_active_timeline().unwrap();
        doc_v2.title = "Mutated Beta State".to_string();
        mcp.call_tool(
            "write_timeline_html",
            &json!({ "html": doc_v2.to_html(), "commit_message": "Beta state" }),
        )
        .expect("write v2 timeline");
        let beta_html = mcp.call_tool("read_timeline_html", &json!({})).unwrap();
        assert!(
            beta_html["html"]
                .as_str()
                .unwrap()
                .contains("Mutated Beta State")
        );

        // 4. Import the .pack back and confirm Alpha state is fully restored
        let imported = mcp
            .call_tool(
                "git_pack",
                &json!({
                    "action": "import",
                    "path": "outputs/packs/alpha.pack"
                }),
            )
            .expect("git_pack import failed");
        assert_eq!(imported["ok"], true);
        assert_eq!(imported["action"], "import");
        assert_eq!(imported["message"], "Checkpoint Alpha v1");
        assert_eq!(
            imported["pack_checksum_sha1"],
            exported["pack_checksum_sha1"]
        );
        assert!(imported["restored_count"].as_u64().unwrap() >= 2);

        let restored_html = mcp.call_tool("read_timeline_html", &json!({})).unwrap();
        assert!(
            restored_html["html"]
                .as_str()
                .unwrap()
                .contains("GitPack Checkpoint Alpha"),
            "Expected restored timeline to contain Alpha title"
        );

        // 5. Sandbox enforcement: reject traversal, external absolute paths, and symlink escapes
        let outside_pack = outside_dir.join("escape.pack");
        fs::copy(&pack_path, &outside_pack).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside_pack, root.join("escape_link.pack")).unwrap();

        assert!(
            mcp.call_tool(
                "git_pack",
                &json!({ "action": "export", "path": "../../escape.pack" })
            )
            .is_err()
        );
        assert!(
            mcp.call_tool(
                "git_pack",
                &json!({ "action": "export", "path": outside_pack.to_string_lossy() })
            )
            .is_err()
        );
        assert!(
            mcp.call_tool(
                "git_pack",
                &json!({ "action": "import", "path": "../../escape.pack" })
            )
            .is_err()
        );
        assert!(
            mcp.call_tool(
                "git_pack",
                &json!({ "action": "import", "path": "/etc/hosts" })
            )
            .is_err()
        );
        #[cfg(unix)]
        {
            assert!(
                mcp.call_tool(
                    "git_pack",
                    &json!({ "action": "export", "path": "escape_link.pack" })
                )
                .is_err()
            );
            assert!(
                mcp.call_tool(
                    "git_pack",
                    &json!({ "action": "import", "path": "escape_link.pack" })
                )
                .is_err()
            );
        }

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&outside_dir);
    }

    #[test]
    fn test_process_media_trim_copy_native_avfoundation_without_ffmpeg() {
        let root = unique_workflow_dir("native-trim-copy");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        // 1. Encode a real 1.5s MP4 natively via VideoToolbox / AVAssetWriter
        let mut src_doc = mcp.workspace.load_active_timeline().unwrap();
        src_doc.width = 320;
        src_doc.height = 180;
        src_doc.fps = 15;
        src_doc.duration = 1.5;
        let src_mp4 = root.join("media/trim-source.mp4");
        fs::create_dir_all(src_mp4.parent().unwrap()).unwrap();
        export_sequence(
            &mcp.compositor,
            &src_doc,
            ExportFormat::Mp4,
            &src_mp4,
            Some(&root),
        )
        .expect("export source mp4");

        let imp = mcp
            .call_tool(
                "import_local_media",
                &json!({ "path": "media/trim-source.mp4", "asset_id": "trim-source" }),
            )
            .expect("import source mp4");
        let src_dur = imp["duration_sec"].as_f64().unwrap();
        assert!(src_dur >= 1.2, "Expected >=1.2s source mp4, got {src_dur}");

        // 2. Run process_media(operation: "trim_copy") -> must succeed natively via AVFoundation
        let res = mcp
            .call_tool(
                "process_media",
                &json!({
                    "operation": "trim_copy",
                    "asset_id": "trim-source",
                    "start_sec": 0.25,
                    "end_sec": 1.0,
                    "output_name": "native-cut"
                }),
            )
            .expect("process_media trim_copy via AVFoundation failed");
        assert_eq!(res["ok"], true);
        assert_eq!(res["operation"], "trim_copy");
        assert_eq!(
            res["metadata"]["backend"],
            "avfoundation_lossless_passthrough"
        );
        let out_entry = &res["outputs"][0];
        assert_eq!(out_entry["media_kind"], "video");
        let out_path = PathBuf::from(out_entry["path"].as_str().unwrap());
        assert!(out_path.is_file());

        let probed = viva_apple_sys::probe_media_file(&out_path).expect("probe trimmed mp4");
        assert!(probed.has_video);
        assert_eq!(probed.width, 320);
        assert_eq!(probed.height, 180);
        assert!(
            probed.duration_sec >= 0.35 && probed.duration_sec <= 1.25,
            "Expected trimmed duration ~0.75s (within keyframe bounds), got {}",
            probed.duration_sec
        );
        assert!(
            probed.duration_sec < src_dur,
            "Trimmed clip ({:.3}s) should be shorter than source ({:.3}s)",
            probed.duration_sec,
            src_dur
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_process_media_path_enforces_read_sandbox() {
        let base = unique_workflow_dir("process-media-sandbox");
        let root = base.join("nested").join("project");
        let external_dir = base.join("external_media");
        fs::create_dir_all(root.join("media")).unwrap();
        fs::create_dir_all(&external_dir).unwrap();

        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        // Export a short valid WAV inside the workspace to use as test audio media.
        let mut src_doc = mcp.workspace.load_active_timeline().unwrap();
        src_doc.width = 320;
        src_doc.height = 180;
        src_doc.fps = 15;
        src_doc.duration = 0.5;
        for track in &mut src_doc.tracks {
            track.clips.retain(|c| c.start < 0.5);
            for clip in &mut track.clips {
                if clip.end() > 0.5 {
                    clip.duration = (0.5 - clip.start).max(0.1);
                }
            }
        }
        src_doc.transitions.clear();
        let ws_wav = root.join("media/inside.wav");
        export_sequence(
            &mcp.compositor,
            &src_doc,
            ExportFormat::Wav,
            &ws_wav,
            Some(&root),
        )
        .expect("export workspace wav");

        let unregistered_ext = external_dir.join("unregistered.wav");
        let registered_ext = external_dir.join("registered.wav");
        fs::copy(&ws_wav, &unregistered_ext).unwrap();
        fs::copy(&ws_wav, &registered_ext).unwrap();

        // Register only `registered_ext` in .viva/media-map.json as @external/...
        let canon_reg = fs::canonicalize(&registered_ext).unwrap();
        let ext_uri = format!(
            "@external/{}",
            canon_reg
                .to_string_lossy()
                .replace('\\', "/")
                .trim_start_matches('/')
        );
        mcp.media_map.assets.insert(
            "ext-audio".to_string(),
            MediaAssetEntry {
                asset_id: "ext-audio".to_string(),
                display_name: "registered.wav".to_string(),
                media_path: ext_uri.clone(),
                duration_sec: 0.5,
                width: None,
                height: None,
                words: vec![],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );
        save_media_map(&root, &mcp.media_map).unwrap();

        // 1. Unregistered outside absolute path & relative traversal MUST be rejected
        let err_unreg = mcp
            .call_tool(
                "process_media",
                &json!({
                    "operation": "denoise_speech",
                    "path": unregistered_ext.to_string_lossy()
                }),
            )
            .expect_err("process_media must reject unregistered external path");
        assert!(
            err_unreg.to_string().contains("Sandbox violation"),
            "Expected sandbox violation for unregistered external path, got: {err_unreg}"
        );

        let err_rel = mcp
            .call_tool(
                "process_media",
                &json!({
                    "operation": "denoise_speech",
                    "path": "../../external_media/unregistered.wav"
                }),
            )
            .expect_err("process_media must reject relative traversal outside workspace");
        assert!(
            err_rel.to_string().contains("Sandbox violation"),
            "Expected sandbox violation for relative escape, got: {err_rel}"
        );

        // 2. In-workspace relative path succeeds
        let ws_res = mcp
            .call_tool(
                "process_media",
                &json!({
                    "operation": "denoise_speech",
                    "path": "media/inside.wav",
                    "output_name": "ws-denoised"
                }),
            )
            .expect("process_media should succeed for in-workspace path");
        assert_eq!(ws_res["ok"], true);
        assert!(PathBuf::from(ws_res["outputs"][0]["path"].as_str().unwrap()).is_file());

        // 3. Registered @external asset succeeds via both @external/... URI and absolute path
        let ext_uri_res = mcp
            .call_tool(
                "process_media",
                &json!({
                    "operation": "denoise_speech",
                    "path": ext_uri,
                    "output_name": "ext-uri-denoised"
                }),
            )
            .expect("process_media should succeed for registered @external URI");
        assert_eq!(ext_uri_res["ok"], true);

        let ext_abs_res = mcp
            .call_tool(
                "process_media",
                &json!({
                    "operation": "denoise_speech",
                    "path": registered_ext.to_string_lossy(),
                    "output_name": "ext-abs-denoised"
                }),
            )
            .expect("process_media should succeed for registered @external absolute path");
        assert_eq!(ext_abs_res["ok"], true);

        let _ = fs::remove_dir_all(&base);
    }
}
