//! Canvas Instance Overrides (`data-fc-overrides` ADR-042), Component `manifest.json`
//! Validator (`FC2008`/`FC2009`/`FC2010`/`FC2032`/`FC2033`/`FC2035`/`FC2036`), and
//! Multi-Sequence Management on `source/flova.html` (`FC2016`).

use crate::{
    Clip, ClipKind, ComponentBackend, DiagnosticSeverity, ProjectManifest, ProjectWorkspace,
    SequenceEntry, TimelineDiagnostic, TimelineDocument, escape_attr, escape_html, extract_between,
    extract_meta_content, find_tag_close, parse_attrs, unescape_html,
};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

const EPS: f64 = 1e-6;
const OVERRIDES_CSS_KEY: &str = "--fc-overrides:";
const OVERRIDES_ALT_KEY: &str = "data-fc-overrides:";

// ===========================================================================
// 1. Canvas Instance Overrides (`data-fc-overrides`, ADR-042)
// ===========================================================================

/// Percentage crop insets `[0, 99]` per edge (`left + right <= 99` and `top + bottom <= 99`).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct CropInsets {
    #[serde(default)]
    pub top: f64,
    #[serde(default)]
    pub right: f64,
    #[serde(default)]
    pub bottom: f64,
    #[serde(default)]
    pub left: f64,
}

fn default_override_version() -> u32 {
    1
}

/// Typed representation of a clip's `data-fc-overrides` JSON payload (ADR-042).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasOverrideSet {
    #[serde(default = "default_override_version")]
    pub version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f64>,
    #[serde(
        default,
        rename = "scaleX",
        alias = "scale_x",
        skip_serializing_if = "Option::is_none"
    )]
    pub scale_x: Option<f64>,
    #[serde(
        default,
        rename = "scaleY",
        alias = "scale_y",
        skip_serializing_if = "Option::is_none"
    )]
    pub scale_y: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<CropInsets>,
    #[serde(
        default,
        rename = "fitMode",
        alias = "fit_mode",
        skip_serializing_if = "Option::is_none"
    )]
    pub fit_mode: Option<String>,
}

impl Default for CanvasOverrideSet {
    fn default() -> Self {
        Self {
            version: 1,
            x: None,
            y: None,
            width: None,
            height: None,
            scale_x: None,
            scale_y: None,
            rotation: None,
            opacity: None,
            crop: None,
            fit_mode: None,
        }
    }
}

/// Parses a `data-fc-overrides` JSON string into a [`CanvasOverrideSet`].
pub fn parse_canvas_overrides_json(raw: &str) -> Result<CanvasOverrideSet> {
    serde_json::from_str::<CanvasOverrideSet>(raw)
        .map_err(|e| anyhow::anyhow!("FC2401: invalid data-fc-overrides JSON: {e}"))
}

/// Validates a [`CanvasOverrideSet`] against ADR-042 (`FC2401`) constraints:
/// - `version == 1`
/// - `crop`: each inset in `0..=99`, `left + right <= 99`, `top + bottom <= 99`
/// - `scaleX` / `scaleY`: finite, `abs(scale)` in `0.001..=1000.0` (negative values allowed for mirror flip)
/// - whole-clip `opacity`: finite, in `0.0..=1.0`
/// - `x`/`y`/`rotation`: finite; `width`/`height`: finite & `> 0.0`
/// - `fitMode`: `"contain" | "cover" | "fill" | "none" | "scale-down"`
pub fn validate_canvas_overrides(
    overrides: &CanvasOverrideSet,
    target_id: Option<&str>,
) -> Vec<TimelineDiagnostic> {
    let mut diags = Vec::new();
    let target = target_id.map(str::to_string);

    if overrides.version != 1 {
        diags.push(TimelineDiagnostic {
            code: "FC2401".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!(
                "FC2401: unsupported data-fc-overrides version {}, expected 1",
                overrides.version
            ),
            target_id: target.clone(),
        });
    }

    if let Some(crop) = overrides.crop {
        for (edge, val) in [
            ("top", crop.top),
            ("right", crop.right),
            ("bottom", crop.bottom),
            ("left", crop.left),
        ] {
            if !val.is_finite() || !(0.0..=99.0).contains(&val) {
                diags.push(TimelineDiagnostic {
                    code: "FC2401".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!("FC2401: crop.{edge} ({val}) must be finite within 0..=99"),
                    target_id: target.clone(),
                });
            }
        }
        if crop.left.is_finite() && crop.right.is_finite() && crop.left + crop.right > 99.0 + EPS {
            diags.push(TimelineDiagnostic {
                code: "FC2401".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2401: crop left + right ({:.3}) exceeds 99%",
                    crop.left + crop.right
                ),
                target_id: target.clone(),
            });
        }
        if crop.top.is_finite() && crop.bottom.is_finite() && crop.top + crop.bottom > 99.0 + EPS {
            diags.push(TimelineDiagnostic {
                code: "FC2401".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2401: crop top + bottom ({:.3}) exceeds 99%",
                    crop.top + crop.bottom
                ),
                target_id: target.clone(),
            });
        }
    }

    for (axis, scale_opt) in [("scaleX", overrides.scale_x), ("scaleY", overrides.scale_y)] {
        if let Some(s) = scale_opt {
            let mag = s.abs();
            if !s.is_finite() || !(0.001..=1000.0).contains(&mag) {
                diags.push(TimelineDiagnostic {
                    code: "FC2401".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2401: {axis} ({s}) magnitude must be within 0.001..=1000.0 (negative values allowed for mirror)"
                    ),
                    target_id: target.clone(),
                });
            }
        }
    }

    if let Some(opacity) = overrides.opacity
        && (!opacity.is_finite() || !(0.0..=1.0).contains(&opacity))
    {
        diags.push(TimelineDiagnostic {
            code: "FC2401".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!("FC2401: clip opacity ({opacity}) must be within 0.0..=1.0"),
            target_id: target.clone(),
        });
    }

    for (name, val_opt) in [
        ("x", overrides.x),
        ("y", overrides.y),
        ("rotation", overrides.rotation),
    ] {
        if let Some(v) = val_opt
            && !v.is_finite()
        {
            diags.push(TimelineDiagnostic {
                code: "FC2401".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!("FC2401: override '{name}' must be finite"),
                target_id: target.clone(),
            });
        }
    }

    for (name, val_opt) in [("width", overrides.width), ("height", overrides.height)] {
        if let Some(v) = val_opt
            && (!v.is_finite() || v <= 0.0)
        {
            diags.push(TimelineDiagnostic {
                code: "FC2401".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!("FC2401: override '{name}' ({v}) must be positive and finite"),
                target_id: target.clone(),
            });
        }
    }

    if let Some(ref mode) = overrides.fit_mode
        && !matches!(
            mode.as_str(),
            "contain" | "cover" | "fill" | "none" | "scale-down"
        )
    {
        diags.push(TimelineDiagnostic {
            code: "FC2401".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!("FC2401: unsupported fitMode '{mode}'"),
            target_id: target,
        });
    }

    diags
}

/// Parses and validates raw `data-fc-overrides` JSON in one call.
pub fn parse_and_validate_canvas_overrides(
    raw: &str,
    target_id: Option<&str>,
) -> (Option<CanvasOverrideSet>, Vec<TimelineDiagnostic>) {
    match parse_canvas_overrides_json(raw) {
        Ok(parsed) => {
            let diags = validate_canvas_overrides(&parsed, target_id);
            (Some(parsed), diags)
        }
        Err(err) => (
            None,
            vec![TimelineDiagnostic {
                code: "FC2401".to_string(),
                severity: DiagnosticSeverity::Error,
                message: err.to_string(),
                target_id: target_id.map(str::to_string),
            }],
        ),
    }
}

/// Extracts raw `data-fc-overrides` JSON carried on `clip.style` (via `--fc-overrides:{...}`,
/// `data-fc-overrides:{...}`, or a bare JSON object string).
pub fn extract_clip_overrides_raw(clip: &Clip) -> Option<String> {
    let style = clip.style.as_deref()?;
    strip_overrides_from_style(style).1
}

/// Parses `data-fc-overrides` from a [`Clip`] (if present).
pub fn parse_clip_overrides(clip: &Clip) -> Result<Option<CanvasOverrideSet>> {
    match extract_clip_overrides_raw(clip) {
        Some(raw) => Ok(Some(parse_canvas_overrides_json(&raw)?)),
        None => Ok(None),
    }
}

/// Validates and attaches a [`CanvasOverrideSet`] onto `clip` without altering `Clip`'s struct
/// schema (serialized cleanly as `data-fc-overrides='...'` during `TimelineDocument::to_html()`).
pub fn set_clip_overrides(clip: &mut Clip, overrides: &CanvasOverrideSet) -> Result<()> {
    let diags = validate_canvas_overrides(overrides, Some(&clip.id));
    if let Some(err) = diags
        .iter()
        .find(|d| d.severity == DiagnosticSeverity::Error)
    {
        bail!("{}", err.message);
    }
    let json = serde_json::to_string(overrides)?;
    let clean_css = clip
        .style
        .as_deref()
        .and_then(|s| strip_overrides_from_style(s).0);
    clip.style = merge_style_and_overrides(clean_css, Some(json));
    Ok(())
}

/// Removes any `data-fc-overrides` payload attached to `clip`, preserving ordinary CSS `style`.
pub fn clear_clip_overrides(clip: &mut Clip) {
    if let Some(style) = clip.style.as_deref() {
        clip.style = strip_overrides_from_style(style).0;
    }
}

/// Splits a `Clip::style` string into `(clean_css_style, raw_overrides_json)`.
pub(crate) fn strip_overrides_from_style(style: &str) -> (Option<String>, Option<String>) {
    let trimmed = style.trim();
    if trimmed.is_empty() {
        return (None, None);
    }
    // Support bare JSON stored directly in `clip.style`.
    if trimmed.starts_with('{') {
        return (None, Some(trimmed.to_string()));
    }

    for marker in [OVERRIDES_CSS_KEY, OVERRIDES_ALT_KEY] {
        if let Some(pos) = style.find(marker) {
            let val_start = pos + marker.len();
            let after_marker = &style[val_start..];
            let ws_len = after_marker.len() - after_marker.trim_start().len();
            let json_start = val_start + ws_len;
            let rest = &style[json_start..];

            let (json_len, trailing_semi) = if rest.starts_with('{') {
                if let Some(end_rel) = scan_json_object_end(rest) {
                    let after_obj = &rest[end_rel..];
                    let extra = consume_trailing_semicolon(after_obj);
                    (end_rel, extra)
                } else {
                    (rest.len(), 0)
                }
            } else if let Some(semi) = rest.find(';') {
                (semi, 1)
            } else {
                (rest.len(), 0)
            };

            let raw_json = rest[..json_len].trim().to_string();
            let before = style[..pos].trim().trim_end_matches(';').trim();
            let after = style[json_start + json_len + trailing_semi..].trim();

            let clean_css = match (before.is_empty(), after.is_empty()) {
                (true, true) => None,
                (false, true) => Some(before.to_string()),
                (true, false) => Some(after.to_string()),
                (false, false) => Some(format!("{before}; {after}")),
            };
            return (clean_css, (!raw_json.is_empty()).then_some(raw_json));
        }
    }

    (Some(trimmed.to_string()), None)
}

/// Repeatedly strips any internal `--fc-overrides:{...}` / `data-fc-overrides:{...}` pseudo-CSS
/// segments from `style`, returning only genuine CSS declarations (if any remain).
pub(crate) fn strip_all_overrides_from_style(style: &str) -> Option<String> {
    let mut current = Some(style.to_string());
    while let Some(ref s) = current {
        let (clean_css, raw_ov) = strip_overrides_from_style(s);
        if raw_ov.is_none() {
            return clean_css;
        }
        current = clean_css;
    }
    None
}

/// Combines an optional CSS `style` attribute and optional `data-fc-overrides` attribute into
/// `Clip::style`.
pub(crate) fn merge_style_and_overrides(
    style: Option<String>,
    overrides_raw: Option<String>,
) -> Option<String> {
    let clean_style = style
        .map(|s| s.trim().trim_end_matches(';').trim().to_string())
        .filter(|s| !s.is_empty());
    let clean_overrides = overrides_raw
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    match (clean_style, clean_overrides) {
        (None, None) => None,
        (Some(css), None) => Some(css),
        (None, Some(ov)) => Some(format!("{OVERRIDES_CSS_KEY}{ov}")),
        (Some(css), Some(ov)) => Some(format!("{css}; {OVERRIDES_CSS_KEY}{ov}")),
    }
}

fn scan_json_object_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;

    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

fn consume_trailing_semicolon(s: &str) -> usize {
    for (i, ch) in s.char_indices() {
        if ch.is_whitespace() {
            continue;
        }
        if ch == ';' {
            return i + 1;
        }
        break;
    }
    0
}

// ===========================================================================
// 2. Component `manifest.json` Parser & Validator
// ===========================================================================

fn default_manifest_version() -> u32 {
    1
}

fn default_backend_str() -> String {
    "native".to_string()
}

fn default_media_type() -> String {
    "image".to_string()
}

fn default_resource_type() -> String {
    "asset".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentVariableSpec {
    #[serde(rename = "type")]
    pub var_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<serde_json::Value>,
    #[serde(default)]
    pub required: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentMediaSlot {
    pub id: String,
    #[serde(rename = "type", alias = "kind", default = "default_media_type")]
    pub media_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub src: Option<String>,
    #[serde(default)]
    pub required: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentResourceItem {
    pub id: String,
    pub path: String,
    #[serde(rename = "type", alias = "kind", default = "default_resource_type")]
    pub resource_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ComponentResources {
    #[serde(default)]
    pub complete: bool,
    #[serde(default)]
    pub items: Vec<ComponentResourceItem>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentScene {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub start: f64,
    pub end: f64,
}

/// Parsed component `manifest.json` schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComponentManifest {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_manifest_version")]
    pub version: u32,
    #[serde(default = "default_backend_str")]
    pub backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default)]
    pub variables: BTreeMap<String, ComponentVariableSpec>,
    #[serde(default)]
    pub media: Vec<ComponentMediaSlot>,
    #[serde(default)]
    pub resources: ComponentResources,
    #[serde(default)]
    pub scenes: Vec<ComponentScene>,
}

/// Parses a component `manifest.json` string.
pub fn parse_component_manifest_json(raw: &str) -> Result<ComponentManifest> {
    serde_json::from_str::<ComponentManifest>(raw)
        .map_err(|e| anyhow::anyhow!("FC2008: invalid component manifest.json: {e}"))
}

/// Validates a [`ComponentManifest`] in memory, enforcing:
/// - `FC2008`: root schema & metadata (`id`, `version`, `backend`, `entry`, `duration`, `fps`, dimensions)
/// - `FC2009`: `variables` definitions (supported types, `min <= max`, enum options, default value type/range)
/// - `FC2010`: `media` slots (unique non-empty IDs, supported types, safe `src` paths/schemes)
/// - `FC2032`: `resources.complete` completeness check
/// - `FC2033`: `scenes` non-overlapping, sorted, unique IDs, valid bounds within `duration`
/// - `FC2035`: `resources.items` validity (unique non-empty IDs, safe local relative paths, valid sha256)
/// - `FC2036`: resource consistency (local `media[].src` declared in `resources.items` when complete)
pub fn validate_component_manifest(manifest: &ComponentManifest) -> Vec<TimelineDiagnostic> {
    validate_component_manifest_impl(manifest, None)
}

/// Validates a [`ComponentManifest`] plus on-disk existence & SHA-256 digests under `component_dir`
/// (`FC2036`).
pub fn validate_component_manifest_in_dir(
    manifest: &ComponentManifest,
    component_dir: impl AsRef<Path>,
) -> Vec<TimelineDiagnostic> {
    validate_component_manifest_impl(manifest, Some(component_dir.as_ref()))
}

fn validate_component_manifest_impl(
    manifest: &ComponentManifest,
    component_dir: Option<&Path>,
) -> Vec<TimelineDiagnostic> {
    let mut diags = Vec::new();
    let root_target = (!manifest.id.trim().is_empty()).then(|| manifest.id.clone());

    // --- FC2008: root manifest metadata ---
    if manifest.id.trim().is_empty() {
        diags.push(TimelineDiagnostic {
            code: "FC2008".to_string(),
            severity: DiagnosticSeverity::Error,
            message: "FC2008: component manifest 'id' must not be empty".to_string(),
            target_id: None,
        });
    }
    if manifest.version == 0 {
        diags.push(TimelineDiagnostic {
            code: "FC2008".to_string(),
            severity: DiagnosticSeverity::Error,
            message: "FC2008: component manifest 'version' must be >= 1".to_string(),
            target_id: root_target.clone(),
        });
    }
    if !matches!(
        manifest.backend.as_str(),
        "native" | "timeline" | "web" | "remotion" | "hyperframes"
    ) {
        diags.push(TimelineDiagnostic {
            code: "FC2008".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!(
                "FC2008: unsupported component backend '{}'",
                manifest.backend
            ),
            target_id: root_target.clone(),
        });
    }
    if let Some(ref entry) = manifest.entry
        && !is_safe_relative_path(entry)
    {
        diags.push(TimelineDiagnostic {
            code: "FC2008".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!("FC2008: invalid component entry path '{entry}'"),
            target_id: root_target.clone(),
        });
    }
    if let Some(dur) = manifest.duration
        && (!dur.is_finite() || dur <= 0.0)
    {
        diags.push(TimelineDiagnostic {
            code: "FC2008".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!("FC2008: component duration ({dur}) must be positive and finite"),
            target_id: root_target.clone(),
        });
    }
    if let Some(fps) = manifest.fps
        && fps == 0
    {
        diags.push(TimelineDiagnostic {
            code: "FC2008".to_string(),
            severity: DiagnosticSeverity::Error,
            message: "FC2008: component fps must be > 0".to_string(),
            target_id: root_target.clone(),
        });
    }
    if matches!(manifest.width, Some(0)) || matches!(manifest.height, Some(0)) {
        diags.push(TimelineDiagnostic {
            code: "FC2008".to_string(),
            severity: DiagnosticSeverity::Error,
            message: "FC2008: component width/height must be > 0".to_string(),
            target_id: root_target.clone(),
        });
    }

    // --- FC2009: variables schema ---
    for (key, spec) in &manifest.variables {
        if key.trim().is_empty() {
            diags.push(TimelineDiagnostic {
                code: "FC2009".to_string(),
                severity: DiagnosticSeverity::Error,
                message: "FC2009: component variable key must not be empty".to_string(),
                target_id: root_target.clone(),
            });
            continue;
        }
        if !matches!(
            spec.var_type.as_str(),
            "string" | "number" | "boolean" | "color" | "enum" | "asset" | "json"
        ) {
            diags.push(TimelineDiagnostic {
                code: "FC2009".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2009: variable '{key}' has unsupported type '{}'",
                    spec.var_type
                ),
                target_id: Some(key.clone()),
            });
            continue;
        }
        if let (Some(min), Some(max)) = (spec.min, spec.max)
            && (!min.is_finite() || !max.is_finite() || min > max)
        {
            diags.push(TimelineDiagnostic {
                code: "FC2009".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2009: variable '{key}' has invalid range min={min} > max={max}"
                ),
                target_id: Some(key.clone()),
            });
        }
        if spec.var_type == "enum" && spec.options.is_empty() {
            diags.push(TimelineDiagnostic {
                code: "FC2009".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!("FC2009: enum variable '{key}' must declare non-empty options"),
                target_id: Some(key.clone()),
            });
        }
        if let Some(ref def) = spec.default {
            validate_variable_value(key, spec, def, &mut diags);
        }
    }

    // --- FC2010: media declarations ---
    let mut media_ids = HashSet::new();
    for slot in &manifest.media {
        if slot.id.trim().is_empty() {
            diags.push(TimelineDiagnostic {
                code: "FC2010".to_string(),
                severity: DiagnosticSeverity::Error,
                message: "FC2010: component media slot 'id' must not be empty".to_string(),
                target_id: root_target.clone(),
            });
        } else if !media_ids.insert(slot.id.clone()) {
            diags.push(TimelineDiagnostic {
                code: "FC2010".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!("FC2010: duplicate component media slot id '{}'", slot.id),
                target_id: Some(slot.id.clone()),
            });
        }
        if !matches!(
            slot.media_type.as_str(),
            "video" | "image" | "audio" | "font"
        ) {
            diags.push(TimelineDiagnostic {
                code: "FC2010".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2010: media slot '{}' has unsupported type '{}'",
                    slot.id, slot.media_type
                ),
                target_id: Some(slot.id.clone()),
            });
        }
        if let Some(ref src) = slot.src {
            if src.trim().is_empty()
                || src.starts_with("javascript:")
                || src.starts_with("file:")
                || (!src.starts_with("@project/") && !is_safe_relative_path(src))
            {
                diags.push(TimelineDiagnostic {
                    code: "FC2010".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2010: media slot '{}' has invalid or unsafe src '{src}'",
                        slot.id
                    ),
                    target_id: Some(slot.id.clone()),
                });
            }
        } else if slot.required {
            diags.push(TimelineDiagnostic {
                code: "FC2010".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!("FC2010: required media slot '{}' is missing 'src'", slot.id),
                target_id: Some(slot.id.clone()),
            });
        }
    }

    // --- FC2032: resources.complete ---
    if !manifest.resources.complete {
        diags.push(TimelineDiagnostic {
            code: "FC2032".to_string(),
            severity: DiagnosticSeverity::Error,
            message: "FC2032: component manifest resources.complete must be true for deterministic bundling"
                .to_string(),
            target_id: root_target.clone(),
        });
    }

    // --- FC2035: resources.items validation ---
    let mut resource_ids = HashSet::new();
    let mut declared_resource_paths = HashSet::new();
    for item in &manifest.resources.items {
        if item.id.trim().is_empty() {
            diags.push(TimelineDiagnostic {
                code: "FC2035".to_string(),
                severity: DiagnosticSeverity::Error,
                message: "FC2035: resource item 'id' must not be empty".to_string(),
                target_id: root_target.clone(),
            });
        } else if !resource_ids.insert(item.id.clone()) {
            diags.push(TimelineDiagnostic {
                code: "FC2035".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!("FC2035: duplicate resource item id '{}'", item.id),
                target_id: Some(item.id.clone()),
            });
        }

        if !matches!(
            item.resource_type.as_str(),
            "asset"
                | "font"
                | "image"
                | "video"
                | "audio"
                | "script"
                | "style"
                | "wasm"
                | "json"
                | "html"
        ) {
            diags.push(TimelineDiagnostic {
                code: "FC2035".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2035: resource '{}' has unsupported type '{}'",
                    item.id, item.resource_type
                ),
                target_id: Some(item.id.clone()),
            });
        }

        if !is_safe_relative_path(&item.path)
            || item.path.starts_with("http://")
            || item.path.starts_with("https://")
        {
            diags.push(TimelineDiagnostic {
                code: "FC2035".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2035: resource '{}' path '{}' must be a safe local relative path",
                    item.id, item.path
                ),
                target_id: Some(item.id.clone()),
            });
        } else {
            declared_resource_paths.insert(normalize_rel_path(&item.path));
        }

        if let Some(ref hash) = item.sha256
            && (hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            diags.push(TimelineDiagnostic {
                code: "FC2035".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2035: resource '{}' has malformed sha256 digest '{}'",
                    item.id, hash
                ),
                target_id: Some(item.id.clone()),
            });
        }
    }

    // --- FC2036: resource consistency & on-disk verification ---
    if manifest.resources.complete {
        for slot in &manifest.media {
            if let Some(ref src) = slot.src
                && !src.starts_with("@project/")
                && is_safe_relative_path(src)
                && !declared_resource_paths.contains(&normalize_rel_path(src))
            {
                diags.push(TimelineDiagnostic {
                    code: "FC2036".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2036: local media slot '{}' src '{}' is not listed in resources.items",
                        slot.id, src
                    ),
                    target_id: Some(slot.id.clone()),
                });
            }
        }
    }

    if let Some(dir) = component_dir {
        if let Some(ref entry) = manifest.entry
            && is_safe_relative_path(entry)
            && !dir.join(entry).is_file()
        {
            diags.push(TimelineDiagnostic {
                code: "FC2036".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!("FC2036: component entry file '{entry}' does not exist"),
                target_id: root_target.clone(),
            });
        }
        for item in &manifest.resources.items {
            if !is_safe_relative_path(&item.path) {
                continue;
            }
            let full = dir.join(&item.path);
            match fs::read(&full) {
                Err(_) => {
                    diags.push(TimelineDiagnostic {
                        code: "FC2036".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC2036: declared resource '{}' missing on disk at '{}'",
                            item.id, item.path
                        ),
                        target_id: Some(item.id.clone()),
                    });
                }
                Ok(bytes) => {
                    if let Some(ref expected) = item.sha256 {
                        let actual = hex::encode(Sha256::digest(&bytes));
                        if !actual.eq_ignore_ascii_case(expected) {
                            diags.push(TimelineDiagnostic {
                                code: "FC2036".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC2036: resource '{}' sha256 mismatch (expected {}, got {})",
                                    item.id, expected, actual
                                ),
                                target_id: Some(item.id.clone()),
                            });
                        }
                    }
                }
            }
        }
    }

    // --- FC2033: scenes non-overlapping, sorted, valid bounds ---
    let mut scene_ids = HashSet::new();
    let mut prev_start: Option<f64> = None;
    let mut prev_end: Option<f64> = None;
    let mut prev_id: Option<&str> = None;

    for scene in &manifest.scenes {
        if scene.id.trim().is_empty() {
            diags.push(TimelineDiagnostic {
                code: "FC2033".to_string(),
                severity: DiagnosticSeverity::Error,
                message: "FC2033: component scene 'id' must not be empty".to_string(),
                target_id: root_target.clone(),
            });
        } else if !scene_ids.insert(scene.id.clone()) {
            diags.push(TimelineDiagnostic {
                code: "FC2033".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!("FC2033: duplicate scene id '{}'", scene.id),
                target_id: Some(scene.id.clone()),
            });
        }

        if !scene.start.is_finite()
            || !scene.end.is_finite()
            || scene.start < 0.0
            || scene.end <= scene.start + EPS
        {
            diags.push(TimelineDiagnostic {
                code: "FC2033".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2033: scene '{}' has invalid range [{:.3}, {:.3}]",
                    scene.id, scene.start, scene.end
                ),
                target_id: Some(scene.id.clone()),
            });
            continue;
        }

        if let Some(dur) = manifest.duration
            && dur.is_finite()
            && scene.end > dur + EPS
        {
            diags.push(TimelineDiagnostic {
                code: "FC2033".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2033: scene '{}' end ({:.3}s) exceeds component duration ({:.3}s)",
                    scene.id, scene.end, dur
                ),
                target_id: Some(scene.id.clone()),
            });
        }

        if let (Some(ps), Some(pe), Some(pid)) = (prev_start, prev_end, prev_id) {
            if scene.start < ps - EPS {
                diags.push(TimelineDiagnostic {
                    code: "FC2033".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2033: scenes are not sorted: '{}' ({:.3}s) precedes '{}' ({:.3}s)",
                        scene.id, scene.start, pid, ps
                    ),
                    target_id: Some(scene.id.clone()),
                });
            } else if scene.start < pe - EPS {
                diags.push(TimelineDiagnostic {
                    code: "FC2033".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2033: scenes '{}' (ends {:.3}s) and '{}' (starts {:.3}s) overlap",
                        pid, pe, scene.id, scene.start
                    ),
                    target_id: Some(scene.id.clone()),
                });
            }
        }

        prev_start = Some(scene.start);
        prev_end = Some(scene.end);
        prev_id = Some(scene.id.as_str());
    }

    diags
}

/// Validates runtime `data-variable-values` passed on a component clip against `manifest.variables`
/// (`FC2008` for undeclared keys, `FC2009` for missing required keys or type/range mismatches).
pub fn validate_component_variable_values(
    manifest: &ComponentManifest,
    values: &BTreeMap<String, serde_json::Value>,
    target_id: Option<&str>,
) -> Vec<TimelineDiagnostic> {
    let mut diags = Vec::new();
    for (key, spec) in &manifest.variables {
        match values.get(key) {
            Some(val) => validate_variable_value(key, spec, val, &mut diags),
            None if spec.required && spec.default.is_none() => {
                diags.push(TimelineDiagnostic {
                    code: "FC2009".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!("FC2009: missing required component variable '{key}'"),
                    target_id: target_id.map(str::to_string),
                });
            }
            None => {}
        }
    }
    if !manifest.variables.is_empty() {
        for key in values.keys() {
            if !manifest.variables.contains_key(key)
                && !matches!(key.as_str(), "trackDefaults" | "defaults" | "captionStyle")
            {
                diags.push(TimelineDiagnostic {
                    code: "FC2008".to_string(),
                    severity: DiagnosticSeverity::Warning,
                    message: format!(
                        "FC2008: component variable '{key}' is not declared in manifest.json"
                    ),
                    target_id: target_id.map(str::to_string),
                });
            }
        }
    }
    diags
}

fn validate_variable_value(
    key: &str,
    spec: &ComponentVariableSpec,
    val: &serde_json::Value,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    let ok = match spec.var_type.as_str() {
        "string" | "color" | "asset" => val.is_string(),
        "boolean" => val.is_boolean(),
        "number" => {
            if let Some(n) = val.as_f64() {
                let min_ok = spec.min.is_none_or(|m| n >= m);
                let max_ok = spec.max.is_none_or(|m| n <= m);
                n.is_finite() && min_ok && max_ok
            } else {
                false
            }
        }
        "enum" => spec.options.contains(val),
        "json" => true,
        _ => false,
    };

    if !ok {
        diags.push(TimelineDiagnostic {
            code: "FC2009".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!(
                "FC2009: variable '{key}' value {val} does not satisfy type '{}'",
                spec.var_type
            ),
            target_id: Some(key.to_string()),
        });
    }
}

// ===========================================================================
// 3. Multi-Sequence Management on `source/flova.html` & FC2016 Enforcement
// ===========================================================================

/// Mutation operation for [`manage_sequences`] and [`apply_sequence_action`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "kebab-case")]
pub enum SequenceAction {
    Create {
        id: String,
        name: String,
        #[serde(default)]
        href: Option<String>,
        #[serde(default)]
        width: Option<u32>,
        #[serde(default)]
        height: Option<u32>,
        #[serde(default)]
        fps: Option<u32>,
        #[serde(default)]
        set_default: bool,
    },
    Rename {
        id: String,
        new_name: String,
    },
    Archive {
        id: String,
    },
    SetDefault {
        id: String,
    },
}

/// Checks a [`TimelineDocument`] for `FC2016` (no timeline-referencing-timeline).
///
/// Per Flova Protocol v2, `FC2016` forbids referencing a top-level sequence timeline
/// (`timelines/*.html`, `flova.html`, `viva.html`, or any active/archived sequence `href` listed in
/// `source/flova.html`). A `ComponentBackend::Timeline` clip referencing a reusable
/// sub-composition under `components/<slug>/...` or `compositions/...` is valid.
pub fn validate_no_timeline_references(
    doc: &TimelineDocument,
    manifest: Option<&ProjectManifest>,
) -> Vec<TimelineDiagnostic> {
    validate_no_timeline_references_with_archived(doc, manifest, &[])
}

pub(crate) fn validate_no_timeline_references_with_archived(
    doc: &TimelineDocument,
    manifest: Option<&ProjectManifest>,
    archived_sequences: &[SequenceEntry],
) -> Vec<TimelineDiagnostic> {
    let mut diags = Vec::new();
    let mut known_hrefs: HashSet<String> = manifest
        .map(|m| {
            m.sequences
                .iter()
                .map(|s| normalize_rel_path(&s.href))
                .collect()
        })
        .unwrap_or_default();
    for seq in archived_sequences {
        known_hrefs.insert(normalize_rel_path(&seq.href));
    }

    for track in &doc.tracks {
        for clip in &track.clips {
            if let ClipKind::Component {
                composition_src,
                backend,
                ..
            } = &clip.kind
            {
                let norm = normalize_rel_path(composition_src);
                let rel_in_source = norm.strip_prefix("source/").unwrap_or(&norm);
                let targets_timeline_path = norm.starts_with("timelines/")
                    || norm.contains("/timelines/")
                    || norm == "flova.html"
                    || norm.ends_with("/flova.html")
                    || norm == "viva.html"
                    || norm.ends_with("/viva.html")
                    || known_hrefs.contains(&norm)
                    || known_hrefs.contains(rel_in_source);

                let is_valid_subcomposition = is_safe_relative_path(rel_in_source)
                    && (rel_in_source
                        .strip_prefix("components/")
                        .is_some_and(|rest| !rest.is_empty())
                        || rel_in_source
                            .strip_prefix("compositions/")
                            .is_some_and(|rest| !rest.is_empty()));

                if targets_timeline_path
                    || (*backend == ComponentBackend::Timeline && !is_valid_subcomposition)
                {
                    diags.push(TimelineDiagnostic {
                        code: "FC2016".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC2016: clip '{}' cannot reference another timeline ('{}')",
                            clip.id, composition_src
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                }
            }
        }
    }
    diags
}

/// Parses active sequences from `source/flova.html` into a [`ProjectManifest`].
pub fn parse_project_manifest_html(html: &str) -> Result<ProjectManifest> {
    let (manifest, _) = parse_manifest_and_archived(html)?;
    Ok(manifest)
}

/// Parses archived `<a data-fc-timeline data-fc-archived ...>` entries from `source/flova.html`.
pub fn parse_archived_sequences_html(html: &str) -> Result<Vec<SequenceEntry>> {
    let (_, archived) = parse_manifest_and_archived(html)?;
    Ok(archived)
}

fn parse_manifest_and_archived(html: &str) -> Result<(ProjectManifest, Vec<SequenceEntry>)> {
    let main_pos = html.find("<main ").ok_or_else(|| {
        anyhow::anyhow!("FC1001: Could not locate <main data-fc-project=...> in flova.html")
    })?;
    let main_tag_end = find_tag_close(&html[main_pos..])
        .ok_or_else(|| anyhow::anyhow!("FC1001: Malformed <main> tag in flova.html"))?;
    let main_open = &html[main_pos..main_pos + main_tag_end + 1];
    let main_attrs = parse_attrs(main_open);
    let project_id = main_attrs
        .get("data-fc-project")
        .cloned()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("FC1001: Missing data-fc-project attribute on <main>"))?;

    let title = extract_between(html, "<title>", "</title>")
        .map(unescape_html)
        .unwrap_or_else(|| "Untitled Project".to_string());
    let format_version = extract_meta_content(html, "fc-format-version")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(2);

    let body_start = main_pos + main_tag_end + 1;
    let body_end = html[body_start..]
        .find("</main>")
        .map(|i| body_start + i)
        .unwrap_or(html.len());
    let body = &html[body_start..body_end];

    let mut sequences = Vec::new();
    let mut archived = Vec::new();
    let mut cursor = 0;

    while let Some(a_rel) = body[cursor..].find("<a ") {
        let a_pos = cursor + a_rel;
        let Some(open_len) = find_tag_close(&body[a_pos..]) else {
            break;
        };
        let open_tag = &body[a_pos..a_pos + open_len + 1];
        let text_start = a_pos + open_len + 1;
        let Some(close_rel) = body[text_start..].find("</a>") else {
            break;
        };
        let inner = unescape_html(body[text_start..text_start + close_rel].trim());
        cursor = text_start + close_rel + "</a>".len();

        let attrs = parse_attrs(open_tag);
        if !attrs.contains_key("data-fc-timeline") {
            continue;
        }
        let id = attrs
            .get("id")
            .cloned()
            .unwrap_or_else(|| format!("seq_{}", sequences.len() + archived.len() + 1));
        let href = attrs.get("href").cloned().unwrap_or_default();
        let entry = SequenceEntry {
            id,
            name: if inner.is_empty() {
                href.clone()
            } else {
                inner
            },
            href,
            is_default: attrs.contains_key("data-fc-default"),
        };

        if attrs.contains_key("data-fc-archived") {
            archived.push(entry);
        } else {
            sequences.push(entry);
        }
    }

    Ok((
        ProjectManifest {
            project_id,
            title,
            format_version,
            sequences,
        },
        archived,
    ))
}

/// Serializes a [`ProjectManifest`] into canonical `source/flova.html`.
pub fn write_project_manifest_html(manifest: &ProjectManifest) -> String {
    write_project_manifest_html_with_archived(manifest, &[])
}

/// Serializes a [`ProjectManifest`] together with archived sequence links into `source/flova.html`.
pub fn write_project_manifest_html_with_archived(
    manifest: &ProjectManifest,
    archived: &[SequenceEntry],
) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("<!DOCTYPE html>\n<html>\n<head>\n  <meta charset=\"utf-8\">\n");
    out.push_str(&format!(
        "  <meta name=\"fc-format-version\" content=\"{}\">\n",
        manifest.format_version
    ));
    out.push_str(&format!(
        "  <title>{}</title>\n</head>\n<body>\n",
        escape_html(&manifest.title)
    ));
    out.push_str(&format!(
        "  <main data-fc-project=\"{}\">\n",
        escape_attr(&manifest.project_id)
    ));
    for seq in &manifest.sequences {
        let def = if seq.is_default {
            " data-fc-default"
        } else {
            ""
        };
        out.push_str(&format!(
            "    <a data-fc-timeline id=\"{}\" href=\"{}\"{}>{}</a>\n",
            escape_attr(&seq.id),
            escape_attr(&seq.href),
            def,
            escape_html(&seq.name)
        ));
    }
    for seq in archived {
        out.push_str(&format!(
            "    <a data-fc-timeline data-fc-archived id=\"{}\" href=\"{}\">{}</a>\n",
            escape_attr(&seq.id),
            escape_attr(&seq.href),
            escape_html(&seq.name)
        ));
    }
    out.push_str("  </main>\n</body>\n</html>\n");
    out
}

/// Applies a [`SequenceAction`] directly to an in-memory [`ProjectManifest`] (returning any newly
/// archived [`SequenceEntry`] when `SequenceAction::Archive` runs).
pub fn apply_sequence_action(
    manifest: &mut ProjectManifest,
    action: SequenceAction,
) -> Result<Option<SequenceEntry>> {
    match action {
        SequenceAction::Create {
            id,
            name,
            href,
            set_default,
            ..
        } => {
            if id.trim().is_empty() || name.trim().is_empty() {
                bail!("Sequence id and name must not be empty");
            }
            if manifest.sequences.iter().any(|s| s.id == id) {
                bail!("Sequence id '{id}' already exists");
            }
            let resolved_href =
                href.unwrap_or_else(|| format!("timelines/{}.html", sanitize_slug(&id)));
            validate_sequence_href(&resolved_href)?;
            let norm_href = normalize_rel_path(&resolved_href);
            if manifest
                .sequences
                .iter()
                .any(|s| normalize_rel_path(&s.href) == norm_href)
            {
                bail!("Sequence href '{resolved_href}' is already registered");
            }
            let make_default = set_default || manifest.sequences.is_empty();
            if make_default {
                for s in &mut manifest.sequences {
                    s.is_default = false;
                }
            }
            manifest.sequences.push(SequenceEntry {
                id,
                name,
                href: norm_href,
                is_default: make_default,
            });
            Ok(None)
        }
        SequenceAction::Rename { id, new_name } => {
            if new_name.trim().is_empty() {
                bail!("New sequence name must not be empty");
            }
            let seq = manifest
                .sequences
                .iter_mut()
                .find(|s| s.id == id)
                .ok_or_else(|| anyhow::anyhow!("Sequence '{id}' not found"))?;
            seq.name = new_name;
            Ok(None)
        }
        SequenceAction::Archive { id } => {
            if manifest.sequences.len() <= 1 {
                bail!("Cannot archive the only remaining active sequence '{id}'");
            }
            let pos = manifest
                .sequences
                .iter()
                .position(|s| s.id == id)
                .ok_or_else(|| anyhow::anyhow!("Sequence '{id}' not found"))?;
            let mut removed = manifest.sequences.remove(pos);
            let was_default = removed.is_default;
            removed.is_default = false;
            let filename = Path::new(&removed.href)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("archived.html");
            removed.href = format!("timelines/archive/{filename}");
            if was_default && let Some(first) = manifest.sequences.first_mut() {
                first.is_default = true;
            }
            Ok(Some(removed))
        }
        SequenceAction::SetDefault { id } => {
            if !manifest.sequences.iter().any(|s| s.id == id) {
                bail!("Sequence '{id}' not found");
            }
            for seq in &mut manifest.sequences {
                seq.is_default = seq.id == id;
            }
            Ok(None)
        }
    }
}

/// Manages sequences on `source/flova.html` inside a [`ProjectWorkspace`] (create, rename,
/// archive, set-default) while enforcing `FC2016` (no timeline-referencing-timeline).
pub fn manage_sequences(
    workspace: &ProjectWorkspace,
    action: SequenceAction,
) -> Result<ProjectManifest> {
    let source_dir = workspace.root.join("source");
    let manifest_path = source_dir.join("flova.html");
    let html = fs::read_to_string(&manifest_path)
        .with_context(|| format!("Failed to read {}", manifest_path.display()))?;
    let (mut manifest, mut archived) = parse_manifest_and_archived(&html)?;

    // Capture source href before Archive mutates it, and creation params for Create.
    let pre_archive_href = if let SequenceAction::Archive { ref id } = action {
        manifest
            .sequences
            .iter()
            .find(|s| s.id == *id)
            .map(|s| s.href.clone())
    } else {
        None
    };

    let create_params = if let SequenceAction::Create {
        ref id,
        ref name,
        width,
        height,
        fps,
        ..
    } = action
    {
        Some((
            id.clone(),
            name.clone(),
            width.unwrap_or(1920),
            height.unwrap_or(1080),
            fps.unwrap_or(30),
        ))
    } else {
        None
    };

    let rename_params = if let SequenceAction::Rename {
        ref id,
        ref new_name,
    } = action
    {
        Some((id.clone(), new_name.clone()))
    } else {
        None
    };

    let archived_entry = apply_sequence_action(&mut manifest, action)?;

    // Handle filesystem side effects cleanly.
    if let Some((seq_id, seq_name, width, height, fps)) = create_params
        && let Some(entry) = manifest.sequences.iter().find(|s| s.id == seq_id)
    {
        let tl_path = source_dir.join(&entry.href);
        if let Some(parent) = tl_path.parent() {
            fs::create_dir_all(parent)?;
        }
        if tl_path.exists() {
            let existing_html = fs::read_to_string(&tl_path)?;
            let existing_doc = TimelineDocument::from_html(&existing_html)?;
            let fc2016 = validate_no_timeline_references(&existing_doc, Some(&manifest));
            if let Some(err) = fc2016.first() {
                bail!("{}", err.message);
            }
        } else {
            let doc = TimelineDocument {
                id: sanitize_slug(&seq_id),
                composition_id: seq_id,
                title: seq_name,
                format_version: 2,
                fps,
                width,
                height,
                duration: 10.0,
                main_magnet_track_id: Some("video-1".to_string()),
                transitions: Vec::new(),
                markers: Vec::new(),
                tracks: vec![crate::Track {
                    id: "video-1".to_string(),
                    name: "主画面轨 V1 (磁吸)".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: Vec::new(),
                    clips: Vec::new(),
                }],
            };
            fs::write(&tl_path, doc.to_html())?;
        }
    }

    if let Some((seq_id, new_name)) = rename_params
        && let Some(entry) = manifest.sequences.iter().find(|s| s.id == seq_id)
    {
        let tl_path = source_dir.join(&entry.href);
        if tl_path.exists()
            && let Ok(existing_html) = fs::read_to_string(&tl_path)
            && let Ok(mut doc) = TimelineDocument::from_html(&existing_html)
        {
            doc.title = new_name;
            fs::write(&tl_path, doc.to_html())?;
        }
    }

    if let Some(entry) = archived_entry {
        if let Some(old_href) = pre_archive_href {
            let src_path = source_dir.join(&old_href);
            let dst_path = source_dir.join(&entry.href);
            if src_path.exists() {
                if let Some(parent) = dst_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::rename(&src_path, &dst_path)?;
            }
        }
        archived.push(entry);
    }

    // Enforce FC2016 across all active sequence HTML files present on disk.
    for seq in &manifest.sequences {
        let tl_path = source_dir.join(&seq.href);
        if tl_path.exists() {
            let tl_html = fs::read_to_string(&tl_path)?;
            let doc = TimelineDocument::from_html(&tl_html)?;
            let fc2016 = validate_no_timeline_references(&doc, Some(&manifest));
            if let Some(err) = fc2016.first() {
                bail!("{}", err.message);
            }
        }
    }

    let updated_html = write_project_manifest_html_with_archived(&manifest, &archived);
    fs::write(&manifest_path, updated_html)?;
    Ok(manifest)
}

fn validate_sequence_href(href: &str) -> Result<()> {
    let norm = normalize_rel_path(href);
    if !is_safe_relative_path(&norm) {
        bail!("FC2016: sequence href '{href}' must be a safe relative path");
    }
    if norm == "flova.html" || norm == "viva.html" {
        bail!("FC2016: sequence href cannot reference project manifest '{href}'");
    }
    if !norm.starts_with("timelines/") || !norm.ends_with(".html") {
        bail!("FC2016: sequence href '{href}' must reside under timelines/*.html");
    }
    Ok(())
}

fn sanitize_slug(raw: &str) -> String {
    let slug: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "sequence".to_string()
    } else {
        trimmed.to_string()
    }
}

pub(crate) fn is_safe_relative_path(path: &str) -> bool {
    let trimmed = path.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.contains('\0')
        || trimmed.contains('\\')
    {
        return false;
    }
    !trimmed.split('/').any(|seg| seg == "..")
}

pub(crate) fn normalize_rel_path(path: &str) -> String {
    path.trim()
        .trim_start_matches("./")
        .trim_start_matches("@project/")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(prefix: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "viva-timeline-{prefix}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_canvas_overrides_roundtrip_and_fc2401_validation() {
        // Valid override with negative mirror scaleX, max valid 99% crop sum, and opacity.
        let valid = CanvasOverrideSet {
            version: 1,
            scale_x: Some(-1.0),
            scale_y: Some(1.25),
            opacity: Some(0.85),
            crop: Some(CropInsets {
                top: 10.0,
                bottom: 89.0,
                left: 49.5,
                right: 49.5,
            }),
            fit_mode: Some("cover".to_string()),
            ..Default::default()
        };
        assert!(validate_canvas_overrides(&valid, Some("shot-a")).is_empty());

        let mut doc = TimelineDocument::default_demo("Overrides Test");
        doc.tracks[2].clips[0].style = Some("left: 24px; top: 12px".to_string());
        set_clip_overrides(&mut doc.tracks[2].clips[0], &valid).unwrap();

        let html = doc.to_html();
        assert!(html.contains("style=\"left: 24px; top: 12px\""));
        assert!(html.contains("data-fc-overrides='"));

        let parsed = TimelineDocument::from_html(&html).unwrap();
        let parsed_ov = parse_clip_overrides(&parsed.tracks[2].clips[0])
            .unwrap()
            .expect("expected parsed overrides");
        assert_eq!(parsed_ov, valid);
        assert!(
            parsed
                .validate(|_| true)
                .iter()
                .all(|d| d.severity != DiagnosticSeverity::Error)
        );

        // FC2401: crop left + right > 99, top + bottom > 99, scale out of bounds, opacity > 1.
        let invalid = CanvasOverrideSet {
            version: 1,
            scale_x: Some(0.0),
            scale_y: Some(-1001.0),
            opacity: Some(1.25),
            crop: Some(CropInsets {
                top: 60.0,
                bottom: 45.0,
                left: 55.0,
                right: 50.0,
            }),
            ..Default::default()
        };
        let diags = validate_canvas_overrides(&invalid, Some("bad-clip"));
        assert!(diags.len() >= 5);
        assert!(diags.iter().all(|d| d.code == "FC2401"));

        // Verify TimelineDocument::validate catches FC2401 from raw HTML data-fc-overrides.
        let bad_html = html.replace(
            "\"right\":49.5,\"bottom\":89.0,\"left\":49.5",
            "\"right\":60.0,\"bottom\":89.0,\"left\":50.0",
        );
        assert_ne!(bad_html, html);
        let bad_doc = TimelineDocument::from_html(&bad_html).unwrap();
        let doc_diags = bad_doc.validate(|_| true);
        assert!(
            doc_diags.iter().any(|d| d.code == "FC2401"),
            "Expected FC2401 in {doc_diags:?}"
        );
    }

    #[test]
    fn test_component_manifest_validator_all_fc2xxx_codes() {
        let valid_json = r#"{
            "id": "viva-hero-title",
            "name": "Hero Title",
            "version": 1,
            "backend": "web",
            "entry": "index.html",
            "duration": 6.0,
            "fps": 30,
            "width": 1920,
            "height": 1080,
            "variables": {
                "title": { "type": "string", "default": "Hello", "required": true },
                "speed": { "type": "number", "default": 1.0, "min": 0.1, "max": 4.0 },
                "theme": { "type": "enum", "default": "dark", "options": ["dark", "light"] }
            },
            "media": [
                { "id": "bg-img", "type": "image", "src": "assets/bg.png", "required": true }
            ],
            "resources": {
                "complete": true,
                "items": [
                    { "id": "res-entry", "path": "index.html", "type": "html" },
                    { "id": "res-bg", "path": "assets/bg.png", "type": "image" }
                ]
            },
            "scenes": [
                { "id": "intro", "start": 0.0, "end": 2.0 },
                { "id": "hold", "start": 2.0, "end": 4.5 },
                { "id": "outro", "start": 4.5, "end": 6.0 }
            ]
        }"#;
        let valid = parse_component_manifest_json(valid_json).unwrap();
        assert!(validate_component_manifest(&valid).is_empty());

        // Trigger FC2008, FC2009, FC2010, FC2032, FC2033, FC2035 in one malformed manifest.
        let mut broken = valid.clone();
        broken.id.clear(); // FC2008
        broken.variables.insert(
            "bad_num".into(),
            ComponentVariableSpec {
                var_type: "number".into(),
                default: Some(serde_json::json!("not-a-number")),
                required: false,
                label: None,
                min: Some(10.0),
                max: Some(1.0),
                options: vec![],
            },
        ); // FC2009
        broken.media.push(ComponentMediaSlot {
            id: "bad-media".into(),
            media_type: "image".into(),
            src: Some("../escape.png".into()),
            required: true,
        }); // FC2010
        broken.resources.complete = false; // FC2032
        broken.resources.items.push(ComponentResourceItem {
            id: "remote".into(),
            path: "https://cdn.example.com/font.woff2".into(),
            resource_type: "font".into(),
            sha256: Some("not-hex".into()),
        }); // FC2035
        broken.scenes = vec![
            ComponentScene {
                id: "s1".into(),
                label: None,
                start: 0.0,
                end: 3.0,
            },
            ComponentScene {
                id: "s2".into(),
                label: None,
                start: 2.5, // overlaps s1 -> FC2033
                end: 5.0,
            },
            ComponentScene {
                id: "s3".into(),
                label: None,
                start: 1.0, // unsorted -> FC2033
                end: 2.0,
            },
        ];

        let diags = validate_component_manifest(&broken);
        let codes: HashSet<&str> = diags.iter().map(|d| d.code.as_str()).collect();
        for expected in ["FC2008", "FC2009", "FC2010", "FC2032", "FC2033", "FC2035"] {
            assert!(codes.contains(expected), "Expected {expected} in {codes:?}");
        }

        // Trigger FC2036: local media unlisted when resources.complete == true + missing file on disk.
        let mut unlisted = valid.clone();
        unlisted.media.push(ComponentMediaSlot {
            id: "logo".into(),
            media_type: "image".into(),
            src: Some("assets/logo.png".into()),
            required: false,
        });
        let unlisted_diags = validate_component_manifest(&unlisted);
        assert!(unlisted_diags.iter().any(|d| d.code == "FC2036"));

        let comp_dir = unique_temp_dir("comp-manifest");
        let disk_diags = validate_component_manifest_in_dir(&valid, &comp_dir);
        assert!(disk_diags.iter().any(|d| d.code == "FC2036"));
        let _ = fs::remove_dir_all(&comp_dir);
    }

    #[test]
    fn test_multi_sequence_management_and_fc2016_enforcement() {
        let dir = unique_temp_dir("multi-seq");
        let ws = ProjectWorkspace::init_or_open(&dir, "Multi Seq Demo").unwrap();

        let initial = ws.load_manifest().unwrap();
        assert_eq!(initial.sequences.len(), 1);
        assert_eq!(initial.sequences[0].id, "seq_main");
        assert!(initial.sequences[0].is_default);

        // Create vertical 9:16 sequence.
        let m2 = manage_sequences(
            &ws,
            SequenceAction::Create {
                id: "seq_shorts".into(),
                name: "竖屏短视频 9:16".into(),
                href: Some("timelines/vertical-shorts.html".into()),
                width: Some(1080),
                height: Some(1920),
                fps: Some(60),
                set_default: false,
            },
        )
        .unwrap();
        assert_eq!(m2.sequences.len(), 2);
        assert!(dir.join("source/timelines/vertical-shorts.html").exists());

        // Rename sequence.
        let m3 = manage_sequences(
            &ws,
            SequenceAction::Rename {
                id: "seq_shorts".into(),
                new_name: "抖音竖屏版 9:16".into(),
            },
        )
        .unwrap();
        assert_eq!(
            m3.sequences
                .iter()
                .find(|s| s.id == "seq_shorts")
                .unwrap()
                .name,
            "抖音竖屏版 9:16"
        );

        // Switch default sequence.
        let m4 = manage_sequences(
            &ws,
            SequenceAction::SetDefault {
                id: "seq_shorts".into(),
            },
        )
        .unwrap();
        assert!(
            m4.sequences
                .iter()
                .find(|s| s.id == "seq_shorts")
                .unwrap()
                .is_default
        );
        assert!(
            !m4.sequences
                .iter()
                .find(|s| s.id == "seq_main")
                .unwrap()
                .is_default
        );
        assert_eq!(
            ws.active_timeline_path(),
            dir.join("source/timelines/vertical-shorts.html")
        );

        // FC2016: inject a clip referencing another timeline and verify rejection!
        let mut nested_doc = ws.load_active_timeline().unwrap();
        nested_doc.tracks[0].clips.push(Clip {
            id: "bad-nested-tl".into(),
            label: None,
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
            kind: ClipKind::Component {
                composition_src: "timelines/landscape-main.html".into(),
                backend: ComponentBackend::Timeline,
                playback_start: 0.0,
                variables: BTreeMap::new(),
            },
        });
        let fc2016_diags = nested_doc.validate(|_| true);
        assert!(fc2016_diags.iter().any(|d| d.code == "FC2016"));

        // Write bad timeline and ensure manage_sequences enforces FC2016.
        fs::write(ws.active_timeline_path(), nested_doc.to_html()).unwrap();
        let err = manage_sequences(
            &ws,
            SequenceAction::Rename {
                id: "seq_main".into(),
                new_name: "Renamed".into(),
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("FC2016"), "Expected FC2016 error, got: {err}");

        // Clean up bad clip so archive succeeds.
        nested_doc.tracks[0].clips.clear();
        fs::write(ws.active_timeline_path(), nested_doc.to_html()).unwrap();

        // Archive default sequence -> promotes remaining active sequence to default and moves file.
        let m5 = manage_sequences(
            &ws,
            SequenceAction::Archive {
                id: "seq_shorts".into(),
            },
        )
        .unwrap();
        assert_eq!(m5.sequences.len(), 1);
        assert_eq!(m5.sequences[0].id, "seq_main");
        assert!(m5.sequences[0].is_default);
        assert!(
            dir.join("source/timelines/archive/vertical-shorts.html")
                .exists()
        );
        let archived = parse_archived_sequences_html(
            &fs::read_to_string(dir.join("source/flova.html")).unwrap(),
        )
        .unwrap();
        assert_eq!(archived.len(), 1);
        assert_eq!(archived[0].id, "seq_shorts");

        // Archiving the last active sequence must fail.
        assert!(
            manage_sequences(
                &ws,
                SequenceAction::Archive {
                    id: "seq_main".into(),
                },
            )
            .is_err()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_manifest_html_roundtrip_preserves_escaping() {
        let manifest = ProjectManifest {
            project_id: "proj_demo".into(),
            title: "Viva <Studio> & Cut".into(),
            format_version: 2,
            sequences: vec![
                SequenceEntry {
                    id: "seq_1".into(),
                    name: "Main 16:9".into(),
                    href: "timelines/main.html".into(),
                    is_default: true,
                },
                SequenceEntry {
                    id: "seq_2".into(),
                    name: "Cutdown & Teaser".into(),
                    href: "timelines/teaser.html".into(),
                    is_default: false,
                },
            ],
        };
        let html = write_project_manifest_html(&manifest);
        let parsed = parse_project_manifest_html(&html).unwrap();
        assert_eq!(parsed, manifest);
    }
}
