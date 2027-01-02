//! Embedded Viva MCP Server (`viva mcp --project <DIR>`) over JSON-RPC 2.0 stdio.

use crate::editorial_tools::{dispatch_editorial_tool, editorial_tool_specs, load_media_map};
use crate::session_pool::{resolve_sandboxed_read_path, resolve_sandboxed_write_path};
use crate::workflow_tools::load_project_info;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;
use viva_coreai::{
    CoreAiExecutionRequest, CoreAiRuntime, MediaMap, MediaMapQuery, global_model_catalog,
};
use viva_effects::global_catalog;
use viva_render::{
    CompositorOptions, ExportFormat, RouteCCompositor, export_sequence,
    review_timeline_output_with_root, save_frame_png,
};
use viva_timeline::{
    DiagnosticSeverity, EffectInstance, ProjectWorkspace, TimelineDiagnostic, TimelineDocument,
    parse_archived_sequences_html, validate_raw_timeline_html,
};

fn collect_asset_durations(media_map: &MediaMap) -> HashMap<String, f64> {
    let mut durations = HashMap::new();
    for asset in media_map.assets.values() {
        if asset.duration_sec.is_finite() && asset.duration_sec > 0.0 {
            durations.insert(asset.media_path.clone(), asset.duration_sec);
            durations.insert(format!("asset:{}", asset.asset_id), asset.duration_sec);
            if let Some(rel) = asset.media_path.strip_prefix("@project/") {
                durations.insert(rel.to_string(), asset.duration_sec);
            }
        }
    }
    durations
}

fn dedup_diagnostics(diags: &mut Vec<TimelineDiagnostic>) {
    let mut seen = HashSet::new();
    diags.retain(|d| seen.insert((d.code.clone(), d.target_id.clone(), d.message.clone())));
}

pub struct VivaMcpDispatcher {
    pub workspace: ProjectWorkspace,
    pub media_map: MediaMap,
    pub compositor: RouteCCompositor,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolSpec {
    pub name: &'static str,
    pub description: &'static str,
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
}

impl VivaMcpDispatcher {
    pub fn open(project_root: impl AsRef<Path>) -> Result<Self> {
        let workspace = ProjectWorkspace::init_or_open(project_root, "Viva Project")?;
        let media_map = load_media_map(&workspace.root);
        Ok(Self {
            workspace,
            media_map,
            compositor: RouteCCompositor::new(),
        })
    }

    pub fn list_tools() -> Vec<McpToolSpec> {
        let mut tools = vec![
            McpToolSpec {
                name: "get_project_context",
                description: "Inspect Viva project title, source/flova.html sequences, active HTML timeline stats & bundle_hash, asset count, persisted .viva/project-info.json rules/best_takes/transcript_corrections, revision count, and Apple Silicon CoreAI status.",
                input_schema: json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            },
            McpToolSpec {
                name: "read_timeline_html",
                description: "Read the canonical Protocol v2 HTML5 source of the active timeline.",
                input_schema: json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            },
            McpToolSpec {
                name: "write_timeline_html",
                description: "Validate and write updated Protocol v2 HTML5 timeline source, apply main-track magnet if requested, and save an immutable revision snapshot.",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "html": { "type": "string" },
                        "commit_message": { "type": "string" },
                        "apply_magnet": { "type": "boolean" }
                    },
                    "required": ["html"],
                    "additionalProperties": false
                }),
            },
            McpToolSpec {
                name: "lint_and_validate",
                description: "Run compiler-grade FC1xxx/FC2xxx checks against the active timeline, all 328 registered effects, on-disk component manifest.json files (FC2008-FC2010, FC2032-FC2036), and source/flova.html sequence rules (FC2016).",
                input_schema: json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            },
            McpToolSpec {
                name: "search_effects",
                description: "Search Viva's 328 built-in AE-grade builtin.*@1 effects and transitions by keyword or category.",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 328 }
                    },
                    "additionalProperties": false
                }),
            },
            McpToolSpec {
                name: "describe_effect",
                description: "Inspect exact parameter names, bounds, defaults, stage, and Apple GPU/DSP backend for one builtin.*@1 effect.",
                input_schema: json!({
                    "type": "object",
                    "properties": { "id": { "type": "string" } },
                    "required": ["id"],
                    "additionalProperties": false
                }),
            },
            McpToolSpec {
                name: "apply_clip_effect",
                description: "Attach or update a builtin.*@1 effect with typed parameters on a clip by clip_id and commit a revision.",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "clip_id": { "type": "string" },
                        "effect_type": { "type": "string" },
                        "params": { "type": "object" }
                    },
                    "required": ["clip_id", "effect_type"],
                    "additionalProperties": false
                }),
            },
            McpToolSpec {
                name: "list_coreai_models",
                description: "List all 46 Apple native CoreAI / Neural Engine models and runtime capabilities.",
                input_schema: json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            },
            McpToolSpec {
                name: "run_coreai_model",
                description: "Execute one of the 46 Apple CoreAI models natively (OCR, matting, face landmarks, embeddings, SoundAnalysis, TTS, FoundationModels, beat tracking, or custom CoreAI asset specialization).",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "model_id": { "type": "string" },
                        "input_path": { "type": "string" },
                        "output_path": { "type": "string" },
                        "text_prompt": { "type": "string" },
                        "language": { "type": "string" },
                        "custom_coreai_bundle": { "type": "string" }
                    },
                    "required": ["model_id"],
                    "additionalProperties": false
                }),
            },
            McpToolSpec {
                name: "query_media_map",
                description: "Query Viva's Three-Valued Logic (ProvenTrue / ProvenFalse / Unknown) Media Map and inspect unanalyzed gaps.",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "asset_id": { "type": "string" },
                        "analysis_key": { "type": "string" },
                        "text_contains": { "type": "string" }
                    },
                    "additionalProperties": false
                }),
            },
            McpToolSpec {
                name: "preview_composition",
                description: "Seal the current timeline bundleHash and render a Route-C composited PNG frame at time_sec.",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "time_sec": { "type": "number" },
                        "output_png": { "type": "string" }
                    },
                    "additionalProperties": false
                }),
            },
            McpToolSpec {
                name: "review_output",
                description: "Run automated output QA (black frames, freeze detection, luminance flashes) across the timeline.",
                input_schema: json!({
                    "type": "object",
                    "properties": { "sample_fps": { "type": "number" } },
                    "additionalProperties": false
                }),
            },
            McpToolSpec {
                name: "export_sequence",
                description: "Export the validated timeline to mp4, mov, mov-alpha/prores4444 (transparent ProRes 4444), wav (PCM audio mix), png, srt, vtt, fcpxml (Final Cut Pro 1.11), otio (DaVinci Resolve), xml/xmeml (Adobe Premiere Pro / FCP7), or jianying (Jianying Pro draft).",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "format": {
                            "type": "string",
                            "enum": [
                                "mp4",
                                "mov",
                                "mov-alpha",
                                "prores4444",
                                "wav",
                                "png",
                                "srt",
                                "vtt",
                                "fcpxml",
                                "otio",
                                "xml",
                                "xmeml",
                                "jianying"
                            ]
                        },
                        "destination": { "type": "string" }
                    },
                    "required": ["format", "destination"],
                    "additionalProperties": false
                }),
            },
            McpToolSpec {
                name: "list_revisions",
                description: "List immutable timeline revision snapshots available for instant undo/restore.",
                input_schema: json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            },
        ];
        tools.extend(editorial_tool_specs());
        tools
    }

    pub fn call_tool(&mut self, name: &str, args: &Value) -> Result<Value> {
        let fx_cat = global_catalog();
        match name {
            "get_project_context" => {
                let doc = self.workspace.load_active_timeline()?;
                let revs = self.workspace.list_revisions()?;
                let hw = CoreAiRuntime::hardware_status().ok();
                let manifest = self.workspace.load_manifest().ok();
                let archived_sequences =
                    fs::read_to_string(self.workspace.root.join("source/flova.html"))
                        .ok()
                        .and_then(|raw| parse_archived_sequences_html(&raw).ok())
                        .unwrap_or_default();
                let project_info = load_project_info(&self.workspace.root);
                let design_path = self.workspace.root.join(viva_timeline::DESIGN_DOC_FILENAME);
                let agents_path = self.workspace.root.join(viva_timeline::AGENTS_DOC_FILENAME);
                let design_snap = viva_timeline::read_project_design_context(
                    &self.workspace.root,
                    viva_timeline::MAX_DESIGN_DOC_CONTEXT_CHARS,
                );
                let project_title = manifest
                    .as_ref()
                    .map(|m| m.title.clone())
                    .unwrap_or_else(|| doc.title.clone());
                let sequences = manifest
                    .as_ref()
                    .map(|m| m.sequences.clone())
                    .unwrap_or_default();
                let clip_count: usize = doc.tracks.iter().map(|t| t.clips.len()).sum();

                Ok(json!({
                    "project_title": project_title,
                    "workspace": {
                        "project_root": self.workspace.root,
                        "source_root": self.workspace.root.join("source"),
                        "manifest_path": self.workspace.root.join("source/flova.html"),
                        "active_timeline": self.workspace.active_timeline_path(),
                        "design_blueprint_path": design_path
                    },
                    "design_blueprint": {
                        "path": design_path,
                        "rel_path": viva_timeline::DESIGN_DOC_FILENAME,
                        "exists": design_path.is_file(),
                        "content": design_snap.design_md
                    },
                    "agents_rules": {
                        "path": agents_path,
                        "rel_path": viva_timeline::AGENTS_DOC_FILENAME,
                        "exists": agents_path.is_file(),
                        "content": design_snap.agents_md
                    },
                    "sequences": sequences,
                    "archived_sequences": archived_sequences,
                    "timeline": {
                        "title": doc.title,
                        "width": doc.width,
                        "height": doc.height,
                        "fps": doc.fps,
                        "duration_sec": doc.duration,
                        "track_count": doc.tracks.len(),
                        "clip_count": clip_count,
                        "bundle_hash": doc.seal_bundle_hash()
                    },
                    "asset_count": self.media_map.assets.len(),
                    "project_information": {
                        "rules": project_info.rules,
                        "best_takes": project_info.best_takes,
                        "transcript_corrections": project_info.transcript_corrections,
                        "entries": project_info.entries
                    },
                    "catalog_counts": {
                        "builtin_effects": fx_cat.len(),
                        "coreai_models": global_model_catalog().len(),
                        "saved_revisions": revs.len(),
                        "media_assets": self.media_map.assets.len()
                    },
                    "coreai_hardware": hw
                }))
            }
            "read_timeline_html" => {
                let doc = self.workspace.load_active_timeline()?;
                Ok(json!({
                    "path": self.workspace.active_timeline_path(),
                    "bundle_hash": doc.seal_bundle_hash(),
                    "html": doc.to_html()
                }))
            }
            "write_timeline_html" => {
                let html = args
                    .get("html")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("Missing 'html'"))?;
                let mut doc = TimelineDocument::from_html(html)?;
                if args
                    .get("apply_magnet")
                    .and_then(Value::as_bool)
                    .unwrap_or(true)
                {
                    doc.apply_main_track_magnet();
                }
                let durations = collect_asset_durations(&self.media_map);
                let mut diags = validate_raw_timeline_html(html);
                diags.extend(doc.validate_in_workspace_with_media_durations(
                    &self.workspace.root,
                    &durations,
                    |id| fx_cat.contains(id),
                ));
                dedup_diagnostics(&mut diags);
                let errors: Vec<_> = diags
                    .iter()
                    .filter(|d| d.severity == DiagnosticSeverity::Error)
                    .collect();
                if !errors.is_empty() {
                    bail!(
                        "Timeline validation failed: {}",
                        serde_json::to_string(&errors)?
                    );
                }
                let msg = args
                    .get("commit_message")
                    .and_then(Value::as_str)
                    .unwrap_or("ACP Agent timeline update");
                let rev = self.workspace.write_active_timeline(&doc, msg)?;
                Ok(json!({
                    "ok": true,
                    "revision_id": rev.revision_id,
                    "bundle_hash": rev.bundle_hash,
                    "diagnostics": diags
                }))
            }
            "lint_and_validate" => {
                let raw_html = fs::read_to_string(self.workspace.active_timeline_path()).ok();
                let doc = self.workspace.load_active_timeline()?;
                let durations = collect_asset_durations(&self.media_map);
                let mut diags = raw_html
                    .as_deref()
                    .map(validate_raw_timeline_html)
                    .unwrap_or_default();
                diags.extend(doc.validate_in_workspace_with_media_durations(
                    &self.workspace.root,
                    &durations,
                    |id| fx_cat.contains(id),
                ));
                dedup_diagnostics(&mut diags);
                let error_count = diags
                    .iter()
                    .filter(|d| d.severity == DiagnosticSeverity::Error)
                    .count();
                Ok(json!({
                    "valid": error_count == 0,
                    "error_count": error_count,
                    "bundle_hash": doc.seal_bundle_hash(),
                    "diagnostics": diags
                }))
            }
            "search_effects" => {
                let q = args.get("query").and_then(Value::as_str).unwrap_or("");
                let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(32) as usize;
                let hits: Vec<_> = fx_cat
                    .search(q)
                    .into_iter()
                    .take(limit)
                    .map(|m| {
                        json!({
                            "id": m.id,
                            "name": m.name,
                            "category": m.category,
                            "stage": m.stage,
                            "apple_backend": m.apple_backend
                        })
                    })
                    .collect();
                Ok(json!({ "total_catalog": fx_cat.len(), "matches": hits }))
            }
            "describe_effect" => {
                let id = args
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("Missing 'id'"))?;
                let m = fx_cat.get(id).ok_or_else(|| {
                    anyhow::anyhow!("Effect '{id}' not found in 328-effect catalog")
                })?;
                Ok(serde_json::to_value(m)?)
            }
            "apply_clip_effect" => {
                let clip_id = args
                    .get("clip_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("Missing 'clip_id'"))?;
                let effect_type = args
                    .get("effect_type")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("Missing 'effect_type'"))?;
                if !fx_cat.contains(effect_type) {
                    bail!("FC2301: Unregistered effect '{effect_type}'");
                }
                let params: BTreeMap<String, Value> = args
                    .get("params")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_default();

                let mut doc = self.workspace.load_active_timeline()?;
                let mut found = false;
                for track in &mut doc.tracks {
                    for clip in &mut track.clips {
                        if clip.id == clip_id {
                            if let Some(existing) = clip
                                .effects
                                .iter_mut()
                                .find(|e| e.effect_type == effect_type)
                            {
                                existing.params = params.clone();
                                existing.enabled = true;
                            } else {
                                clip.effects.push(EffectInstance {
                                    id: format!("fx-{}", clip.effects.len() + 1),
                                    effect_type: effect_type.to_string(),
                                    enabled: true,
                                    params: params.clone(),
                                });
                            }
                            found = true;
                        }
                    }
                }
                if !found {
                    bail!("Clip '{clip_id}' not found in active timeline");
                }
                let rev = self
                    .workspace
                    .write_active_timeline(&doc, &format!("Apply {effect_type} on {clip_id}"))?;
                Ok(json!({
                    "ok": true,
                    "revision_id": rev.revision_id,
                    "bundle_hash": rev.bundle_hash
                }))
            }
            "list_coreai_models" => {
                let models = global_model_catalog().all();
                Ok(json!({ "count": models.len(), "models": models }))
            }
            "run_coreai_model" => {
                let model_id = args
                    .get("model_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("Missing 'model_id'"))?
                    .to_string();
                let input_path = match args.get("input_path").and_then(Value::as_str) {
                    Some(raw_in) => {
                        Some(resolve_sandboxed_read_path(&self.workspace.root, raw_in)?)
                    }
                    None => None,
                };
                let output_path = match args.get("output_path").and_then(Value::as_str) {
                    Some(raw_out) => {
                        Some(resolve_sandboxed_write_path(&self.workspace.root, raw_out)?)
                    }
                    None => None,
                };
                let custom_coreai_bundle =
                    match args.get("custom_coreai_bundle").and_then(Value::as_str) {
                        Some(raw_bundle) => Some(resolve_sandboxed_read_path(
                            &self.workspace.root,
                            raw_bundle,
                        )?),
                        None => None,
                    };
                let req = CoreAiExecutionRequest {
                    model_id,
                    input_path,
                    output_path,
                    text_prompt: args
                        .get("text_prompt")
                        .and_then(Value::as_str)
                        .map(String::from),
                    language: args
                        .get("language")
                        .and_then(Value::as_str)
                        .map(String::from),
                    custom_coreai_bundle,
                };
                let out = CoreAiRuntime::execute(&req)?;
                Ok(serde_json::to_value(out)?)
            }
            "query_media_map" => {
                let q = MediaMapQuery {
                    asset_id: args
                        .get("asset_id")
                        .and_then(Value::as_str)
                        .map(String::from),
                    analysis_key: args
                        .get("analysis_key")
                        .and_then(Value::as_str)
                        .map(String::from),
                    text_contains: args
                        .get("text_contains")
                        .and_then(Value::as_str)
                        .map(String::from),
                    include_candidates_from_unknown: false,
                };
                Ok(serde_json::to_value(self.media_map.query(&q))?)
            }
            "preview_composition" => {
                let out_path = match args.get("output_png").and_then(Value::as_str) {
                    Some(raw_out) => resolve_sandboxed_write_path(&self.workspace.root, raw_out)?,
                    None => self.workspace.root.join("outputs/preview.png"),
                };
                let doc = self.workspace.load_active_timeline()?;
                let t = args.get("time_sec").and_then(Value::as_f64).unwrap_or(1.0);
                let frame = self.compositor.render_frame(
                    &doc,
                    t,
                    &CompositorOptions {
                        width: 960,
                        height: 540,
                        show_safe_zones: false,
                        project_root: Some(self.workspace.root.clone()),
                    },
                );
                save_frame_png(&frame, &out_path)?;
                Ok(json!({
                    "bundle_hash": doc.seal_bundle_hash(),
                    "time_sec": t,
                    "preview_png": out_path
                }))
            }
            "review_output" => {
                let doc = self.workspace.load_active_timeline()?;
                let fps = args
                    .get("sample_fps")
                    .and_then(Value::as_f64)
                    .unwrap_or(2.0);
                let rep = review_timeline_output_with_root(
                    &self.compositor,
                    &doc,
                    fps,
                    Some(&self.workspace.root),
                );
                Ok(serde_json::to_value(rep)?)
            }
            "export_sequence" => {
                let fmt_str = args
                    .get("format")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("Missing 'format'"))?;
                let fmt = ExportFormat::parse(fmt_str)
                    .ok_or_else(|| anyhow::anyhow!("Unsupported export format '{fmt_str}'"))?;
                let raw_dest = args
                    .get("destination")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("Missing 'destination'"))?;
                let dest = resolve_sandboxed_write_path(&self.workspace.root, raw_dest)?;
                let doc = self.workspace.load_active_timeline()?;
                let diags =
                    doc.validate_in_workspace(&self.workspace.root, |id| fx_cat.contains(id));
                if diags
                    .iter()
                    .any(|d| d.severity == DiagnosticSeverity::Error)
                {
                    bail!("Export refused: timeline has validation errors");
                }
                let outcome = export_sequence(
                    &self.compositor,
                    &doc,
                    fmt,
                    &dest,
                    Some(&self.workspace.root),
                )?;
                Ok(serde_json::to_value(outcome)?)
            }
            "list_revisions" => {
                let revs: Vec<_> = self
                    .workspace
                    .list_revisions()?
                    .into_iter()
                    .map(|r| {
                        json!({
                            "revision_id": r.revision_id,
                            "message": r.message,
                            "timestamp_unix": r.timestamp_unix,
                            "bundle_hash": r.bundle_hash
                        })
                    })
                    .collect();
                Ok(json!({ "revisions": revs }))
            }
            other => {
                if let Some(res) = dispatch_editorial_tool(self, other, args) {
                    res
                } else {
                    bail!("Unknown Viva MCP tool '{other}'")
                }
            }
        }
    }
}

/// Processes a single MCP JSON-RPC 2.0 request message, returning `None` for notifications.
pub fn handle_mcp_jsonrpc_message(
    dispatcher: &mut VivaMcpDispatcher,
    msg: &Value,
) -> Option<Value> {
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let req_id = msg.get("id")?.clone();

    let reply = match method {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2025-11-25",
                "capabilities": { "tools": { "listChanged": false } },
                "serverInfo": { "name": "viva", "version": env!("CARGO_PKG_VERSION") }
            }
        }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": { "tools": VivaMcpDispatcher::list_tools() }
        }),
        "tools/call" => {
            let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let arguments = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let started = std::time::Instant::now();
            match dispatcher.call_tool(name, &arguments) {
                Ok(val) => {
                    tracing::info!(
                        tool = name,
                        elapsed_ms = started.elapsed().as_millis() as u64,
                        "MCP tool call succeeded"
                    );
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{ "type": "text", "text": serde_json::to_string_pretty(&val).unwrap_or_default() }],
                            "isError": false
                        }
                    })
                }
                Err(e) => {
                    tracing::warn!(
                        tool = name,
                        elapsed_ms = started.elapsed().as_millis() as u64,
                        error = %e,
                        "MCP tool call failed"
                    );
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{ "type": "text", "text": format!("ERROR: {e:#}") }],
                            "isError": true
                        }
                    })
                }
            }
        }
        _ => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": { "code": -32601, "message": format!("Method not found: {method}") }
        }),
    };
    Some(reply)
}

/// Runs Viva's MCP JSON-RPC 2.0 server over `stdin` / `stdout`.
pub fn run_mcp_stdio_server(project_root: &Path) -> Result<()> {
    let mut dispatcher = VivaMcpDispatcher::open(project_root)?;
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if let Some(reply) = handle_mcp_jsonrpc_message(&mut dispatcher, &msg) {
            writeln!(stdout, "{}", serde_json::to_string(&reply)?)?;
            stdout.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use viva_apple_sys::probe_media_file;
    use viva_timeline::{Clip, ClipKind, ComponentBackend};

    fn unique_mcp_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "viva-mcp-server-{label}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp mcp dir");
        dir
    }

    #[test]
    fn test_export_sequence_schema_enum_and_wav_xml_mov_alpha_execution() {
        let tools = VivaMcpDispatcher::list_tools();
        let export_spec = tools
            .iter()
            .find(|t| t.name == "export_sequence")
            .expect("export_sequence tool must exist");
        let enum_vals: Vec<&str> = export_spec.input_schema["properties"]["format"]["enum"]
            .as_array()
            .expect("export_sequence format enum array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        let expected_formats = [
            "mp4",
            "mov",
            "mov-alpha",
            "prores4444",
            "wav",
            "png",
            "srt",
            "vtt",
            "fcpxml",
            "otio",
            "xml",
            "xmeml",
            "jianying",
        ];
        for fmt in expected_formats {
            assert!(
                enum_vals.contains(&fmt),
                "export_sequence schema format enum missing '{fmt}': {enum_vals:?}"
            );
            assert!(
                ExportFormat::parse(fmt).is_some(),
                "ExportFormat::parse must accept '{fmt}'"
            );
        }
        assert_eq!(enum_vals.len(), expected_formats.len());

        let root = unique_mcp_dir("export-formats");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        // Keep the test sequence compact (320x180, 15fps, 0.5s) so mov-alpha encodes quickly.
        let mut doc = mcp.workspace.load_active_timeline().unwrap();
        doc.width = 320;
        doc.height = 180;
        doc.fps = 15;
        doc.duration = 0.5;
        for track in &mut doc.tracks {
            track.clips.retain(|c| c.start < 0.5);
            for clip in &mut track.clips {
                if clip.end() > 0.5 {
                    clip.duration = (0.5 - clip.start).max(0.1);
                }
            }
        }
        doc.transitions.clear();
        mcp.workspace
            .write_active_timeline(&doc, "Compact export test timeline")
            .unwrap();

        // 1. WAV export via MCP
        let wav_res = mcp
            .call_tool(
                "export_sequence",
                &json!({ "format": "wav", "destination": "outputs/mix.wav" }),
            )
            .expect("MCP export_sequence wav failed");
        let wav_path = PathBuf::from(wav_res["output_path"].as_str().unwrap());
        assert!(wav_path.is_file());
        let wav_bytes = fs::read(&wav_path).unwrap();
        assert!(wav_bytes.len() > 44);
        assert_eq!(&wav_bytes[0..4], b"RIFF");
        assert_eq!(&wav_bytes[8..12], b"WAVE");

        // 2. Premiere XML (`xml`) export via MCP
        let xml_res = mcp
            .call_tool(
                "export_sequence",
                &json!({ "format": "xml", "destination": "outputs/premiere.xml" }),
            )
            .expect("MCP export_sequence xml failed");
        let xml_path = PathBuf::from(xml_res["output_path"].as_str().unwrap());
        assert!(xml_path.is_file());
        let xml_text = fs::read_to_string(&xml_path).unwrap();
        assert!(
            xml_text.contains("<xmeml"),
            "Expected Premiere xmeml payload, got: {}",
            &xml_text[..xml_text.len().min(200)]
        );

        // 3. Transparent ProRes 4444 (`mov-alpha`) export via MCP
        let alpha_res = mcp
            .call_tool(
                "export_sequence",
                &json!({ "format": "mov-alpha", "destination": "outputs/alpha-overlay.mov" }),
            )
            .expect("MCP export_sequence mov-alpha failed");
        let alpha_path = PathBuf::from(alpha_res["output_path"].as_str().unwrap());
        assert!(alpha_path.is_file());
        let probed = probe_media_file(&alpha_path).expect("probe mov-alpha output");
        assert!(probed.has_video);
        assert_eq!(probed.width, 320);
        assert_eq!(probed.height, 180);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_lint_and_validate_catches_component_manifest_fc2008_fc2009_and_fc2016() {
        let root = unique_mcp_dir("manifest-lint");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        // Write an invalid component manifest under source/components/bad-widget/manifest.json:
        // - empty "id" triggers FC2008
        // - unsupported variable type "invalid-type" + missing required "title" triggers FC2009
        let comp_dir = root.join("source/components/bad-widget");
        fs::create_dir_all(&comp_dir).unwrap();
        fs::write(
            comp_dir.join("index.html"),
            "<!DOCTYPE html><div>bad widget</div>",
        )
        .unwrap();
        fs::write(
            comp_dir.join("manifest.json"),
            r#"{
                "id": "",
                "name": "Bad Widget",
                "version": 1,
                "backend": "web",
                "entry": "index.html",
                "variables": {
                    "title": { "type": "string", "required": true },
                    "broken_var": { "type": "matrix4x4" }
                },
                "resources": {
                    "complete": true,
                    "items": [
                        { "id": "entry-html", "path": "index.html", "type": "html" }
                    ]
                }
            }"#,
        )
        .unwrap();

        let mut doc = mcp.workspace.load_active_timeline().unwrap();
        doc.tracks[0].clips.push(Clip {
            id: "comp-bad-widget".to_string(),
            label: Some("Bad Widget Instance".to_string()),
            start: doc.duration + 0.5,
            duration: 2.0,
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
                composition_src: "components/bad-widget/index.html".to_string(),
                backend: ComponentBackend::Web,
                playback_start: 0.0,
                variables: BTreeMap::new(),
            },
        });
        doc.recompute_duration();

        // 1. write_timeline_html must reject HTML referencing the invalid component manifest
        let bad_html = doc.to_html();
        let write_err = mcp
            .call_tool("write_timeline_html", &json!({ "html": bad_html }))
            .expect_err("write_timeline_html must fail on FC2008/FC2009 manifest errors");
        let write_err_msg = write_err.to_string();
        assert!(
            write_err_msg.contains("FC2008") && write_err_msg.contains("FC2009"),
            "Expected FC2008 & FC2009 in write_timeline_html error, got: {write_err_msg}"
        );

        // 2. Write directly to disk to simulate external edit, then verify lint_and_validate catches FC2008 + FC2009
        fs::write(mcp.workspace.active_timeline_path(), doc.to_html()).unwrap();
        let lint = mcp
            .call_tool("lint_and_validate", &json!({}))
            .expect("lint_and_validate call");
        assert_eq!(lint["valid"], false);
        assert!(lint["error_count"].as_u64().unwrap() >= 2);
        let codes: HashSet<&str> = lint["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|d| d["code"].as_str())
            .collect();
        assert!(codes.contains("FC2008"), "Expected FC2008 in {lint}");
        assert!(codes.contains("FC2009"), "Expected FC2009 in {lint}");

        // 3. set_clip_overrides must also enforce workspace manifest validation
        let ov_err = mcp
            .call_tool(
                "set_clip_overrides",
                &json!({ "clip_id": "shot-a", "opacity": 0.8 }),
            )
            .expect_err("set_clip_overrides must reject timeline with workspace manifest errors");
        assert!(
            ov_err.to_string().contains("FC2008"),
            "Expected FC2008 in set_clip_overrides error, got: {ov_err}"
        );

        // 4. Verify FC2016 check against source/flova.html in write_timeline_html
        let mut fc2016_doc = TimelineDocument::default_demo("FC2016 Check");
        fc2016_doc.tracks[0].clips.push(Clip {
            id: "bad-seq-ref".to_string(),
            label: None,
            start: fc2016_doc.duration + 0.5,
            duration: 2.0,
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
                composition_src: "timelines/landscape-main.html".to_string(),
                backend: ComponentBackend::Timeline,
                playback_start: 0.0,
                variables: BTreeMap::new(),
            },
        });
        fc2016_doc.recompute_duration();
        let fc2016_err = mcp
            .call_tool(
                "write_timeline_html",
                &json!({ "html": fc2016_doc.to_html() }),
            )
            .expect_err("write_timeline_html must reject FC2016 timeline-as-component ref");
        assert!(
            fc2016_err.to_string().contains("FC2016"),
            "Expected FC2016 error, got: {fc2016_err}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_core_mcp_tools_enforce_workspace_path_sandboxing() {
        let base = unique_mcp_dir("tool-sandbox");
        let root = base.join("nested").join("project");
        let external_dir = base.join("external_media");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&external_dir).unwrap();

        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");

        // Keep timeline tiny for fast preview/export verification.
        let mut doc = mcp.workspace.load_active_timeline().unwrap();
        doc.width = 320;
        doc.height = 180;
        doc.fps = 15;
        doc.duration = 0.5;
        for track in &mut doc.tracks {
            track.clips.retain(|c| c.start < 0.5);
            for clip in &mut track.clips {
                if clip.end() > 0.5 {
                    clip.duration = (0.5 - clip.start).max(0.1);
                }
            }
        }
        doc.transitions.clear();
        mcp.workspace
            .write_active_timeline(&doc, "Compact sandbox test timeline")
            .unwrap();

        let outside_abs_png = format!("/tmp/outside_escape_{}.png", std::process::id());
        let outside_abs_wav = format!("/tmp/outside_escape_{}.wav", std::process::id());
        let _ = fs::remove_file(&outside_abs_png);
        let _ = fs::remove_file(&outside_abs_wav);

        // 1. export_sequence rejects absolute outside path & relative `../../` escape
        assert!(
            mcp.call_tool(
                "export_sequence",
                &json!({ "format": "wav", "destination": outside_abs_wav })
            )
            .is_err(),
            "export_sequence must reject absolute outside destination"
        );
        assert!(
            mcp.call_tool(
                "export_sequence",
                &json!({ "format": "wav", "destination": "../../outside_escape.wav" })
            )
            .is_err(),
            "export_sequence must reject ../../ destination escape"
        );
        assert!(!Path::new(&outside_abs_wav).exists());
        assert!(!base.join("outside_escape.wav").exists());

        // Valid workspace-relative export succeeds
        let wav_res = mcp
            .call_tool(
                "export_sequence",
                &json!({ "format": "wav", "destination": "outputs/safe_seed.wav" }),
            )
            .expect("export_sequence inside workspace should succeed");
        let seed_wav = PathBuf::from(wav_res["output_path"].as_str().unwrap());
        assert!(seed_wav.is_file());
        assert!(seed_wav.starts_with(fs::canonicalize(&root).unwrap()));

        // 2. preview_composition rejects absolute outside path & relative `../../` escape
        assert!(
            mcp.call_tool(
                "preview_composition",
                &json!({ "time_sec": 0.1, "output_png": outside_abs_png })
            )
            .is_err(),
            "preview_composition must reject absolute outside output_png"
        );
        assert!(
            mcp.call_tool(
                "preview_composition",
                &json!({ "time_sec": 0.1, "output_png": "../../outside_escape.png" })
            )
            .is_err(),
            "preview_composition must reject ../../ output_png escape"
        );
        assert!(!Path::new(&outside_abs_png).exists());
        assert!(!base.join("outside_escape.png").exists());

        // Valid workspace-relative & default preview_composition succeed
        let prev_res = mcp
            .call_tool(
                "preview_composition",
                &json!({ "time_sec": 0.1, "output_png": "outputs/safe_preview.png" }),
            )
            .expect("preview_composition inside workspace should succeed");
        let prev_path = PathBuf::from(prev_res["preview_png"].as_str().unwrap());
        assert!(prev_path.is_file());
        assert!(prev_path.starts_with(fs::canonicalize(&root).unwrap()));

        let default_prev = mcp
            .call_tool("preview_composition", &json!({ "time_sec": 0.1 }))
            .expect("preview_composition default output_png should succeed");
        let default_prev_path = PathBuf::from(default_prev["preview_png"].as_str().unwrap());
        assert!(default_prev_path.is_file());
        assert_eq!(default_prev_path, root.join("outputs/preview.png"));

        // 3. run_coreai_model rejects escaped input_path, output_path, and custom_coreai_bundle
        for bad_in in [
            "/etc/hosts",
            "/tmp/outside_escape.wav",
            "../../outside_escape.wav",
        ] {
            let err = mcp
                .call_tool(
                    "run_coreai_model",
                    &json!({ "model_id": "silero-vad", "input_path": bad_in }),
                )
                .expect_err("run_coreai_model must reject outside input_path");
            assert!(
                err.to_string().contains("Sandbox violation"),
                "Expected sandbox violation for input_path '{bad_in}', got: {err}"
            );
        }
        for bad_out in [&outside_abs_wav, "../../outside_escape.wav"] {
            let err = mcp
                .call_tool(
                    "run_coreai_model",
                    &json!({
                        "model_id": "dpdfnet2-48k",
                        "input_path": "outputs/safe_seed.wav",
                        "output_path": bad_out
                    }),
                )
                .expect_err("run_coreai_model must reject outside output_path");
            assert!(
                err.to_string().contains("Write outside Viva project root"),
                "Expected write sandbox error for output_path '{bad_out}', got: {err}"
            );
        }
        for bad_bundle in [
            "/tmp/outside_escape.mlmodelc",
            "../../outside_escape.mlmodelc",
        ] {
            let err = mcp
                .call_tool(
                    "run_coreai_model",
                    &json!({
                        "model_id": "silero-vad",
                        "input_path": "outputs/safe_seed.wav",
                        "custom_coreai_bundle": bad_bundle
                    }),
                )
                .expect_err("run_coreai_model must reject outside custom_coreai_bundle");
            assert!(
                err.to_string().contains("Sandbox violation"),
                "Expected sandbox violation for custom_coreai_bundle '{bad_bundle}', got: {err}"
            );
        }
        assert!(!Path::new(&outside_abs_wav).exists());

        // Valid workspace-relative run_coreai_model with both input_path & output_path succeeds
        let denoise_res = mcp
            .call_tool(
                "run_coreai_model",
                &json!({
                    "model_id": "dpdfnet2-48k",
                    "input_path": "outputs/safe_seed.wav",
                    "output_path": "outputs/safe_denoised.wav"
                }),
            )
            .expect("run_coreai_model with workspace-relative input/output should succeed");
        let denoised_path = PathBuf::from(denoise_res["output_wav"].as_str().unwrap());
        assert!(denoised_path.is_file());
        assert!(denoised_path.starts_with(fs::canonicalize(&root).unwrap()));

        // Authorized @external/... input registered in .viva/media-map.json succeeds,
        // while an unauthorized sibling in the same external folder is rejected.
        let ext_authorized = external_dir.join("authorized_clip.wav");
        let ext_unauthorized = external_dir.join("unauthorized_sibling.wav");
        fs::copy(&seed_wav, &ext_authorized).unwrap();
        fs::copy(&seed_wav, &ext_unauthorized).unwrap();
        let canon_ext = fs::canonicalize(&ext_authorized).unwrap();
        let ext_uri = format!(
            "@external/{}",
            canon_ext
                .to_string_lossy()
                .replace('\\', "/")
                .trim_start_matches('/')
        );
        mcp.media_map.assets.insert(
            "ext-wav".to_string(),
            viva_coreai::MediaAssetEntry {
                asset_id: "ext-wav".to_string(),
                display_name: "authorized_clip.wav".to_string(),
                media_path: ext_uri.clone(),
                duration_sec: 0.5,
                width: None,
                height: None,
                words: vec![],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );
        crate::editorial_tools::save_media_map(&root, &mcp.media_map).unwrap();

        let ext_vad = mcp
            .call_tool(
                "run_coreai_model",
                &json!({ "model_id": "silero-vad", "input_path": ext_uri }),
            )
            .expect("run_coreai_model should allow authorized @external input_path");
        assert_eq!(ext_vad["model_id"], "silero-vad");

        assert!(
            mcp.call_tool(
                "run_coreai_model",
                &json!({
                    "model_id": "silero-vad",
                    "input_path": ext_unauthorized.to_string_lossy()
                }),
            )
            .is_err(),
            "run_coreai_model must reject unauthorized external sibling file"
        );

        let _ = fs::remove_file(&outside_abs_png);
        let _ = fs::remove_file(&outside_abs_wav);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn test_mcp_write_and_lint_validate_raw_html_and_media_map_fc2003() {
        let root = unique_mcp_dir("raw-html-and-fc2003");
        let mut mcp = VivaMcpDispatcher::open(&root).expect("open dispatcher");
        fs::create_dir_all(root.join("media")).unwrap();
        fs::write(root.join("media/short.mp4"), b"demo-short").unwrap();
        fs::write(root.join("media/opening-aroll.mp4"), b"demo-aroll").unwrap();
        fs::write(root.join("media/product-closeup.mp4"), b"demo-broll").unwrap();

        // Register a 2.5s media asset in MediaMap to drive FC2003 checks.
        mcp.media_map.assets.insert(
            "short-clip".to_string(),
            viva_coreai::MediaAssetEntry {
                asset_id: "short-clip".to_string(),
                display_name: "short.mp4".to_string(),
                media_path: "@project/media/short.mp4".to_string(),
                duration_sec: 2.5,
                width: Some(1920),
                height: Some(1080),
                words: vec![],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );
        crate::editorial_tools::save_media_map(&root, &mcp.media_map).unwrap();

        let durations = collect_asset_durations(&mcp.media_map);
        assert_eq!(durations.get("@project/media/short.mp4"), Some(&2.5));
        assert_eq!(durations.get("asset:short-clip"), Some(&2.5));
        assert_eq!(durations.get("media/short.mp4"), Some(&2.5));

        // 1. Unsaved raw HTML with FC1009 (invalid fc-output-color), FC1118 (unknown data-fc-*),
        //    and FC1122 (unknown key inside data-fc-overrides JSON) MUST fail in write_timeline_html.
        let mut base_doc = TimelineDocument::default_demo("Raw HTML Lint Test");
        base_doc.tracks[0].clips[0].kind = ClipKind::Video {
            src: "@project/media/short.mp4".to_string(),
            media_start: 0.0,
            muted: false,
        };
        base_doc.tracks[0].clips[0].duration = 2.0;
        base_doc.recompute_duration();

        let raw_bad_html = base_doc
            .to_html()
            .replace(
                "</head>",
                r#"  <meta name="fc-output-color" content="rec9999-invalid">
</head>"#,
            )
            .replace(
                "<video ",
                r#"<video data-fc-bogus-attr="1" data-fc-overrides='{"x":10,"bogusKey":true}' "#,
            );

        let write_raw_err = mcp
            .call_tool("write_timeline_html", &json!({ "html": raw_bad_html }))
            .expect_err(
                "write_timeline_html must reject unsaved raw HTML with FC1009/FC1118/FC1122",
            );
        let write_raw_msg = write_raw_err.to_string();
        assert!(
            write_raw_msg.contains("FC1009"),
            "Expected FC1009 in write_timeline_html error, got: {write_raw_msg}"
        );
        assert!(
            write_raw_msg.contains("FC1118"),
            "Expected FC1118 in write_timeline_html error, got: {write_raw_msg}"
        );
        assert!(
            write_raw_msg.contains("FC1122"),
            "Expected FC1122 in write_timeline_html error, got: {write_raw_msg}"
        );

        // 2. FC2003 source duration overrun MUST fail in write_timeline_html.
        let mut overrun_doc = base_doc.clone();
        overrun_doc.tracks[0].clips[0].duration = 5.0; // exceeds 2.5s asset duration
        overrun_doc.recompute_duration();
        let overrun_err = mcp
            .call_tool(
                "write_timeline_html",
                &json!({ "html": overrun_doc.to_html() }),
            )
            .expect_err("write_timeline_html must reject FC2003 media duration overrun");
        assert!(
            overrun_err.to_string().contains("FC2003"),
            "Expected FC2003 in write_timeline_html error, got: {overrun_err}"
        );

        // 3. Simulate external disk edit combining raw HTML errors + FC2003, then verify
        //    lint_and_validate catches all of them AND deduplicates identical diagnostics.
        let disk_bad_html = overrun_doc
            .to_html()
            .replace(
                "</head>",
                r#"  <meta name="fc-output-color" content="rec9999-invalid">
</head>"#,
            )
            .replace(
                "<video ",
                r#"<video data-fc-bogus-attr="1" data-fc-overrides='{"x":10,"bogusKey":true}' "#,
            );
        fs::write(mcp.workspace.active_timeline_path(), &disk_bad_html).unwrap();

        let lint = mcp
            .call_tool("lint_and_validate", &json!({}))
            .expect("lint_and_validate should succeed");
        assert_eq!(lint["valid"], false);
        let diags = lint["diagnostics"].as_array().unwrap();
        let codes: HashSet<&str> = diags.iter().filter_map(|d| d["code"].as_str()).collect();
        assert!(codes.contains("FC1009"), "Expected FC1009 in {lint}");
        assert!(codes.contains("FC1118"), "Expected FC1118 in {lint}");
        assert!(codes.contains("FC1122"), "Expected FC1122 in {lint}");
        assert!(codes.contains("FC2003"), "Expected FC2003 in {lint}");

        let mut seen_tuples = HashSet::new();
        for d in diags {
            let key = (
                d["code"].as_str().unwrap_or_default().to_string(),
                d["target_id"].as_str().map(String::from),
                d["message"].as_str().unwrap_or_default().to_string(),
            );
            assert!(
                seen_tuples.insert(key.clone()),
                "Duplicate diagnostic emitted by lint_and_validate: {key:?}"
            );
        }

        // 4. Clean timeline within 2.5s asset duration succeeds in both write_timeline_html and lint_and_validate.
        let write_ok = mcp
            .call_tool(
                "write_timeline_html",
                &json!({ "html": base_doc.to_html() }),
            )
            .expect("valid timeline within media duration should write cleanly");
        assert_eq!(write_ok["ok"], true);
        let lint_ok = mcp.call_tool("lint_and_validate", &json!({})).unwrap();
        assert_eq!(lint_ok["valid"], true, "Expected clean lint: {lint_ok}");

        let _ = fs::remove_dir_all(&root);
    }
}
