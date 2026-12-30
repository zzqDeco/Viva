//! Embedded Viva MCP Server (`viva mcp --project <DIR>`) over JSON-RPC 2.0 stdio.

use crate::editorial_tools::{dispatch_editorial_tool, editorial_tool_specs, load_media_map};
use crate::workflow_tools::load_project_info;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use viva_coreai::{
    CoreAiExecutionRequest, CoreAiRuntime, MediaMap, MediaMapQuery, global_model_catalog,
};
use viva_effects::global_catalog;
use viva_render::{
    CompositorOptions, ExportFormat, RouteCCompositor, export_sequence,
    review_timeline_output_with_root, save_frame_png,
};
use viva_timeline::{
    DiagnosticSeverity, EffectInstance, ProjectWorkspace, TimelineDocument,
    parse_archived_sequences_html,
};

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
                description: "Run compiler-grade FC1xxx/FC2xxx checks against the active timeline and all 328 registered effects.",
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
                        "language": { "type": "string" }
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
                description: "Export the validated timeline to mp4, mov, png, srt, vtt, fcpxml (Final Cut Pro 1.11), otio (DaVinci Resolve), or jianying (Jianying Pro draft).",
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "format": { "type": "string", "enum": ["mp4", "mov", "png", "srt", "vtt", "fcpxml", "otio", "jianying"] },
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
                        "active_timeline": self.workspace.active_timeline_path()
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
                let diags = doc.validate(|id| fx_cat.contains(id));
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
                let doc = self.workspace.load_active_timeline()?;
                let diags = doc.validate(|id| fx_cat.contains(id));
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
                let req = CoreAiExecutionRequest {
                    model_id,
                    input_path: args
                        .get("input_path")
                        .and_then(Value::as_str)
                        .map(PathBuf::from),
                    output_path: args
                        .get("output_path")
                        .and_then(Value::as_str)
                        .map(PathBuf::from),
                    text_prompt: args
                        .get("text_prompt")
                        .and_then(Value::as_str)
                        .map(String::from),
                    language: args
                        .get("language")
                        .and_then(Value::as_str)
                        .map(String::from),
                    custom_coreai_bundle: None,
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
                let doc = self.workspace.load_active_timeline()?;
                let t = args.get("time_sec").and_then(Value::as_f64).unwrap_or(1.0);
                let out_path = args
                    .get("output_png")
                    .and_then(Value::as_str)
                    .map(PathBuf::from)
                    .unwrap_or_else(|| self.workspace.root.join("outputs/preview.png"));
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
                let doc = self.workspace.load_active_timeline()?;
                let diags = doc.validate(|id| fx_cat.contains(id));
                if diags
                    .iter()
                    .any(|d| d.severity == DiagnosticSeverity::Error)
                {
                    bail!("Export refused: timeline has validation errors");
                }
                let fmt_str = args
                    .get("format")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("Missing 'format'"))?;
                let fmt = ExportFormat::parse(fmt_str)
                    .ok_or_else(|| anyhow::anyhow!("Unsupported export format '{fmt_str}'"))?;
                let dest = PathBuf::from(
                    args.get("destination")
                        .and_then(Value::as_str)
                        .ok_or_else(|| anyhow::anyhow!("Missing 'destination'"))?,
                );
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
                "serverInfo": { "name": "viva", "version": "0.1.0" }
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
            match dispatcher.call_tool(name, &arguments) {
                Ok(val) => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{ "type": "text", "text": serde_json::to_string_pretty(&val).unwrap_or_default() }],
                        "isError": false
                    }
                }),
                Err(e) => json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{ "type": "text", "text": format!("ERROR: {e:#}") }],
                        "isError": true
                    }
                }),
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
