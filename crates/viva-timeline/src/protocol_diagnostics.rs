//! Flova Protocol v2 Compiler Diagnostics (`FC1xxx` / `FC2xxx` / `FC3xxx` / `FC7xxx`).
//!
//! Completes full 51/51 REA parity with Flova Protocol v2 diagnostic codes (plus Viva's
//! existing diagnostic codes, exported via [`ALL_SUPPORTED_FC_CODES`]).

use crate::{
    Clip, ClipKind, ComponentBackend, ComponentManifest, DiagnosticSeverity, TimelineDiagnostic,
    TimelineDocument, WordAnchor, find_tag_close, overrides_and_manifests, parse_attrs,
};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

const EPS: f64 = 1e-6;

/// Complete list of all 55 supported diagnostic codes in `viva-timeline` / Viva workspace
/// (all 51 Flova Protocol v2 codes plus Viva's `FC1001`, `FC1102`, `FC1105`, `FC3012`).
pub const ALL_SUPPORTED_FC_CODES: &[&str] = &[
    "FC1001", "FC1008", "FC1009", "FC1102", "FC1105", "FC1108", "FC1118", "FC1120", "FC1121",
    "FC1122", "FC1125", "FC1126", "FC1127", "FC1202", "FC1302", "FC1601", "FC1602", "FC1701",
    "FC1801", "FC1805", "FC1807", "FC2001", "FC2003", "FC2008", "FC2009", "FC2010", "FC2016",
    "FC2017", "FC2030", "FC2032", "FC2033", "FC2034", "FC2035", "FC2036", "FC2037", "FC2038",
    "FC2039", "FC2040", "FC2041", "FC2301", "FC2302", "FC2304", "FC2305", "FC2312", "FC2313",
    "FC2401", "FC2701", "FC2702", "FC2703", "FC2704", "FC3005", "FC3006", "FC3012", "FC3020",
    "FC7159",
];

/// Returns `true` if `composition_src` refers to a built-in Flova/Viva caption component
/// (`flova-caption` or `viva-caption`) that does not require a materialized `manifest.json`.
pub fn is_builtin_caption_component(composition_src: &str) -> bool {
    let norm = overrides_and_manifests::normalize_rel_path(composition_src).to_ascii_lowercase();
    let rel = norm.strip_prefix("source/").unwrap_or(&norm);
    rel == "components/flova-caption/index.html"
        || rel == "components/viva-caption/index.html"
        || rel == "components/flova-caption"
        || rel == "components/viva-caption"
        || rel.ends_with("/flova-caption/index.html")
        || rel.ends_with("/viva-caption/index.html")
        || rel.starts_with("components/flova-caption/")
        || rel.starts_with("components/viva-caption/")
}

const KNOWN_DATA_FC_ATTRS: &[&str] = &[
    "data-fc-project",
    "data-fc-timeline",
    "data-fc-default",
    "data-fc-archived",
    "data-fc-transitions",
    "data-fc-markers",
    "data-fc-motion-paths",
    "data-fc-format-version",
    "data-fc-fps",
    "data-fc-output-color",
    "data-fc-track-name",
    "data-fc-track-kind",
    "data-fc-caption-style",
    "data-fc-hidden",
    "data-fc-muted",
    "data-fc-locked",
    "data-fc-duck",
    "data-fc-label",
    "data-fc-disabled",
    "data-fc-anchor",
    "data-fc-anchor-end",
    "data-fc-speed",
    "data-fc-volume-envelope",
    "data-fc-effects",
    "data-fc-overrides",
    "data-fc-backend",
    "data-fc-caption",
];

const PIXEL_TRANSITION_SLUGS: &[&str] = &[
    "jaws-transition",
    "radial-scale-wipe-transition",
    "grid-wipe-transition",
    "line-sweep-transition",
    "light-wipe-transition",
    "iris-wipe-transition",
    "image-wipe-transition",
    "twister-transition",
    "block-dissolve-transition",
    "glass-wipe-transition",
    "warpomatic-transition",
    "card-wipe-transition",
];

const GEOMETRIC_DISTORTION_SLUGS: &[&str] = &[
    "twirl",
    "bulge",
    "spherize",
    "wave-warp",
    "corner-pin",
    "cc-power-pin",
    "bezier-warp",
    "mesh-warp",
    "optics-compensation",
    "perspective",
    "liquify",
    "displacement-map",
    "turbulent-displace",
    "polar-coordinates",
    "ripple",
    "mirror",
    "offset",
    "transform",
];

const NON_MEDIA_EXTENSIONS: &[&str] = &[
    "json", "csv", "tsv", "woff", "woff2", "ttf", "otf", "eot", "css", "js", "mjs", "cjs", "ts",
    "tsx", "html", "htm", "txt", "md", "xml", "yaml", "yml", "toml", "wasm",
];

/// Validates raw Timeline-as-HTML markup for HTML-level Protocol v2 rules that operate directly
/// on tags, `<meta>` headers, `<style>` blocks, and structured JSON attributes:
/// - `FC1009`: invalid or duplicate `<meta name="fc-output-color">`
/// - `FC1118`: unknown `data-fc-*` extension attributes
/// - `FC1120`: clips nested inside another clip
/// - `FC1121`: CSS `transition` or non-clip CSS `animation` on root/`<section>`/pseudo-elements
/// - `FC1122`: unknown keys in structured `data-fc-*` JSON attributes
/// - `FC1126`: invalid track-level `data-fc-caption-style` shape
/// - `FC1601` / `FC1602`: malformed raw `data-fc-volume-envelope` JSON or unsupported version
/// - `FC1801`: malformed raw `data-fc-speed` JSON
/// - `FC2037` / `FC2038` / `FC2039` / `FC2040`: ADR-095 track `data-fc-caption-style` checks
pub fn validate_raw_timeline_html(html: &str) -> Vec<TimelineDiagnostic> {
    let mut diags = Vec::new();

    // --- FC1009: <meta name="fc-output-color" content="..."> ---
    check_output_color_meta(html, &mut diags);

    // --- FC1121: <style> blocks with CSS transition or root/section/pseudo animation ---
    check_style_blocks_fc1121(html, &mut diags);

    // Track per-section context for FC1120 (nested clips) and FC1126/FC2037-FC2040 (caption style).
    struct SectionCaptionStyleCtx {
        track_id: String,
        styles_map: HashMap<String, serde_json::Map<String, Value>>,
        used_components: HashSet<String>,
    }

    let mut current_section: Option<SectionCaptionStyleCtx> = None;
    let mut open_clip_stack: Vec<(String, Option<String>)> = Vec::new();

    let mut idx = 0;
    while let Some(lt_rel) = html[idx..].find('<') {
        let lt = idx + lt_rel;
        if html[lt..].starts_with("<!--") {
            if let Some(end_c) = html[lt + 4..].find("-->") {
                idx = lt + 4 + end_c + 3;
                continue;
            }
            break;
        }
        if html[lt..].starts_with("<script") {
            if let Some(end_s) = html[lt..].find("</script>") {
                idx = lt + end_s + "</script>".len();
                continue;
            }
            break;
        }
        if html[lt..].starts_with("<style") {
            if let Some(end_s) = html[lt..].find("</style>") {
                idx = lt + end_s + "</style>".len();
                continue;
            }
            break;
        }

        let Some(tag_len) = find_tag_close(&html[lt..]) else {
            break;
        };
        let raw_tag = &html[lt..lt + tag_len + 1];
        idx = lt + tag_len + 1;

        if let Some(rest) = raw_tag.strip_prefix("</") {
            let close_name = rest.trim().trim_end_matches('>').to_ascii_lowercase();
            if close_name == "section" {
                if let Some(sec_ctx) = current_section.take() {
                    for comp_src in sec_ctx.styles_map.keys() {
                        let norm_key = normalize_comp_key(comp_src);
                        if !sec_ctx.used_components.contains(&norm_key) {
                            diags.push(TimelineDiagnostic {
                                code: "FC2040".to_string(),
                                severity: DiagnosticSeverity::Warning,
                                message: format!(
                                    "FC2040: track '{}' data-fc-caption-style references component '{}' which is unused on this track",
                                    sec_ctx.track_id, comp_src
                                ),
                                target_id: Some(sec_ctx.track_id.clone()),
                            });
                        }
                    }
                }
                open_clip_stack.clear();
            } else if matches!(close_name.as_str(), "video" | "audio" | "div")
                && let Some(pos) = open_clip_stack
                    .iter()
                    .rposition(|(tag, _)| tag == &close_name)
            {
                open_clip_stack.truncate(pos);
            }
            continue;
        }

        let tag_name = raw_tag[1..]
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches(['>', '/'])
            .to_ascii_lowercase();

        if !matches!(
            tag_name.as_str(),
            "main" | "section" | "video" | "audio" | "img" | "div" | "a"
        ) {
            continue;
        }

        let attrs = parse_attrs(raw_tag);
        let target_id = attrs.get("id").cloned();

        // --- FC1118: unknown data-fc-* attributes ---
        for attr_name in attrs.keys() {
            if attr_name.starts_with("data-fc-")
                && !KNOWN_DATA_FC_ATTRS.contains(&attr_name.as_str())
            {
                diags.push(TimelineDiagnostic {
                    code: "FC1118".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!("FC1118: unknown data-fc-* extension attribute '{attr_name}'"),
                    target_id: target_id.clone(),
                });
            }
        }

        // --- FC1121: inline style on <main> / <section> (no transition or animation) ---
        if matches!(tag_name.as_str(), "main" | "section")
            && let Some(st) = attrs.get("style")
        {
            for (prop, _) in parse_css_declarations(st) {
                if prop == "transition"
                    || prop.starts_with("transition-")
                    || prop == "animation"
                    || prop.starts_with("animation-")
                {
                    diags.push(TimelineDiagnostic {
                        code: "FC1121".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC1121: CSS '{prop}' is not permitted on <{tag_name}> elements"
                        ),
                        target_id: target_id.clone(),
                    });
                }
            }
        }

        // --- FC1122 & structured JSON attribute validation ---
        if let Some(raw_speed) = attrs.get("data-fc-speed") {
            validate_structured_json_attr(
                "data-fc-speed",
                raw_speed,
                &["version", "reverse", "keys"],
                Some(("keys", &["t", "rate", "ease"])),
                "FC1801",
                target_id.as_deref(),
                &mut diags,
            );
        }
        if let Some(raw_env) = attrs.get("data-fc-volume-envelope") {
            match serde_json::from_str::<Value>(raw_env) {
                Err(err) => {
                    diags.push(TimelineDiagnostic {
                        code: "FC1601".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!("FC1601: malformed data-fc-volume-envelope JSON: {err}"),
                        target_id: target_id.clone(),
                    });
                }
                Ok(val) => {
                    if let Some(obj) = val.as_object() {
                        check_unknown_keys(
                            "data-fc-volume-envelope",
                            obj,
                            &["version", "points"],
                            target_id.as_deref(),
                            &mut diags,
                        );
                        if let Some(ver) = obj.get("version").and_then(Value::as_u64)
                            && ver != 1
                        {
                            diags.push(TimelineDiagnostic {
                                code: "FC1602".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC1602: unsupported data-fc-volume-envelope version {ver}, expected 1"
                                ),
                                target_id: target_id.clone(),
                            });
                        }
                        if let Some(pts) = obj.get("points") {
                            if let Some(arr) = pts.as_array() {
                                for pt in arr {
                                    if let Some(pobj) = pt.as_object() {
                                        check_unknown_keys(
                                            "data-fc-volume-envelope.points[]",
                                            pobj,
                                            &["t", "gain"],
                                            target_id.as_deref(),
                                            &mut diags,
                                        );
                                    } else {
                                        diags.push(TimelineDiagnostic {
                                            code: "FC1601".to_string(),
                                            severity: DiagnosticSeverity::Error,
                                            message: "FC1601: volume envelope point must be a JSON object".to_string(),
                                            target_id: target_id.clone(),
                                        });
                                    }
                                }
                            } else {
                                diags.push(TimelineDiagnostic {
                                    code: "FC1601".to_string(),
                                    severity: DiagnosticSeverity::Error,
                                    message: "FC1601: volume envelope 'points' must be an array"
                                        .to_string(),
                                    target_id: target_id.clone(),
                                });
                            }
                        }
                    } else {
                        diags.push(TimelineDiagnostic {
                            code: "FC1601".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: "FC1601: data-fc-volume-envelope must be a JSON object"
                                .to_string(),
                            target_id: target_id.clone(),
                        });
                    }
                }
            }
        }
        if let Some(raw_fx) = attrs.get("data-fc-effects") {
            validate_structured_json_attr(
                "data-fc-effects",
                raw_fx,
                &["version", "nodes"],
                Some(("nodes", &["id", "type", "enabled", "params"])),
                "FC1122",
                target_id.as_deref(),
                &mut diags,
            );
        }
        if let Some(raw_tr) = attrs.get("data-fc-transitions") {
            validate_structured_json_attr(
                "data-fc-transitions",
                raw_tr,
                &["version", "items"],
                Some((
                    "items",
                    &[
                        "id", "from", "to", "type", "start", "duration", "params", "audio",
                    ],
                )),
                "FC1122",
                target_id.as_deref(),
                &mut diags,
            );
        }
        if let Some(raw_mk) = attrs.get("data-fc-markers") {
            validate_structured_json_attr(
                "data-fc-markers",
                raw_mk,
                &["version", "items"],
                Some(("items", &["id", "t", "label", "kind"])),
                "FC1122",
                target_id.as_deref(),
                &mut diags,
            );
        }
        if let Some(raw_duck) = attrs.get("data-fc-duck") {
            validate_structured_json_attr(
                "data-fc-duck",
                raw_duck,
                &["version", "spans"],
                Some(("spans", &["start", "end", "gain"])),
                "FC1122",
                target_id.as_deref(),
                &mut diags,
            );
        }
        if let Some(raw_ov) = attrs.get("data-fc-overrides")
            && let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(raw_ov)
        {
            check_unknown_keys(
                "data-fc-overrides",
                &obj,
                &[
                    "version", "x", "y", "width", "height", "scaleX", "scale_x", "scaleY",
                    "scale_y", "rotation", "opacity", "crop", "fitMode", "fit_mode", "items",
                ],
                target_id.as_deref(),
                &mut diags,
            );
        }

        // --- Track-level data-fc-caption-style (FC1126, FC2008, FC2037, FC2038, FC2039, FC2040) ---
        if tag_name == "section" {
            let track_id = target_id.clone().unwrap_or_else(|| "section".to_string());
            let mut styles_map = HashMap::new();
            if let Some(raw_cs) = attrs.get("data-fc-caption-style") {
                match serde_json::from_str::<Value>(raw_cs) {
                    Err(err) => {
                        diags.push(TimelineDiagnostic {
                            code: "FC1126".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "FC1126: invalid data-fc-caption-style JSON on track '{track_id}': {err}"
                            ),
                            target_id: Some(track_id.clone()),
                        });
                    }
                    Ok(Value::Object(obj)) => {
                        check_unknown_keys(
                            "data-fc-caption-style",
                            &obj,
                            &["version", "styles"],
                            Some(&track_id),
                            &mut diags,
                        );
                        let version_ok = obj.get("version").and_then(Value::as_u64) == Some(1);
                        if !version_ok {
                            diags.push(TimelineDiagnostic {
                                code: "FC1126".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC1126: data-fc-caption-style on track '{track_id}' must declare version: 1"
                                ),
                                target_id: Some(track_id.clone()),
                            });
                        }
                        match obj.get("styles") {
                            Some(Value::Object(styles_obj)) => {
                                for (comp_src, entry_val) in styles_obj {
                                    match entry_val.as_object() {
                                        None => {
                                            diags.push(TimelineDiagnostic {
                                                code: "FC1126".to_string(),
                                                severity: DiagnosticSeverity::Error,
                                                message: format!(
                                                    "FC1126: data-fc-caption-style entry for '{comp_src}' on track '{track_id}' must be an object"
                                                ),
                                                target_id: Some(track_id.clone()),
                                            });
                                        }
                                        Some(entry_map) => {
                                            // FC2039: non-builtin / legacy customized caption component
                                            if !is_builtin_caption_component(comp_src) {
                                                diags.push(TimelineDiagnostic {
                                                    code: "FC2039".to_string(),
                                                    severity: DiagnosticSeverity::Error,
                                                    message: format!(
                                                        "FC2039: legacy/custom caption component '{comp_src}' on track '{track_id}' does not support track-level data-fc-caption-style"
                                                    ),
                                                    target_id: Some(track_id.clone()),
                                                });
                                            }
                                            // FC2008: content key 'text' cannot be inherited in track style
                                            if entry_map.contains_key("text") {
                                                diags.push(TimelineDiagnostic {
                                                    code: "FC2008".to_string(),
                                                    severity: DiagnosticSeverity::Error,
                                                    message: format!(
                                                        "FC2008: content key 'text' cannot be set in track data-fc-caption-style for '{comp_src}'"
                                                    ),
                                                    target_id: Some(track_id.clone()),
                                                });
                                            }
                                            // ADR-095 FC2037 / FC2038 checks inside track style entry
                                            check_adr095_caption_style_object(
                                                entry_map,
                                                None,
                                                Some(&track_id),
                                                &mut diags,
                                            );
                                            styles_map.insert(comp_src.clone(), entry_map.clone());
                                        }
                                    }
                                }
                            }
                            _ => {
                                diags.push(TimelineDiagnostic {
                                    code: "FC1126".to_string(),
                                    severity: DiagnosticSeverity::Error,
                                    message: format!(
                                        "FC1126: data-fc-caption-style on track '{track_id}' must contain a 'styles' object"
                                    ),
                                    target_id: Some(track_id.clone()),
                                });
                            }
                        }
                    }
                    Ok(_) => {
                        diags.push(TimelineDiagnostic {
                            code: "FC1126".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "FC1126: data-fc-caption-style on track '{track_id}' must be a JSON object"
                            ),
                            target_id: Some(track_id.clone()),
                        });
                    }
                }
            }
            current_section = Some(SectionCaptionStyleCtx {
                track_id,
                styles_map,
                used_components: HashSet::new(),
            });
            open_clip_stack.clear();
        } else if matches!(tag_name.as_str(), "video" | "audio" | "img" | "div") {
            let is_clip_tag = tag_name != "div" || attrs.contains_key("data-composition-src");
            if is_clip_tag {
                // --- FC1120: clip nested inside another clip ---
                if !open_clip_stack.is_empty() {
                    diags.push(TimelineDiagnostic {
                        code: "FC1120".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC1120: clip <{tag_name}> ('{}') is nested inside another clip and will not play or export",
                            target_id.as_deref().unwrap_or("<unnamed>")
                        ),
                        target_id: target_id.clone(),
                    });
                }
                if tag_name == "div"
                    && let Some(comp_src) = attrs.get("data-composition-src")
                    && let Some(ref mut sec_ctx) = current_section
                {
                    sec_ctx.used_components.insert(normalize_comp_key(comp_src));
                }
                let is_self_closing = raw_tag.ends_with("/>") || tag_name == "img";
                if !is_self_closing {
                    open_clip_stack.push((tag_name, target_id));
                }
            }
        }
    }

    diags
}

/// Runs in-memory Protocol v2 static validation rules on a [`TimelineDocument`].
///
/// Wired automatically into [`TimelineDocument::validate`] and
/// [`TimelineDocument::validate_in_workspace`].
pub(crate) fn validate_document_protocol_rules<F>(
    doc: &TimelineDocument,
    _effect_exists: &mut F,
) -> Vec<TimelineDiagnostic>
where
    F: FnMut(&str) -> bool,
{
    let mut diags = Vec::new();

    // Index all clips by ID for transition, pixel-layer, and anchor semantic checks.
    let mut clips_by_id: HashMap<&str, (&str, &Clip)> = HashMap::new();
    let mut media_clips: Vec<&Clip> = Vec::new();
    let mut non_media_clips: Vec<&Clip> = Vec::new();
    let mut html_pixel_clips: Vec<&Clip> = Vec::new();

    for track in &doc.tracks {
        for clip in &track.clips {
            clips_by_id.insert(clip.id.as_str(), (track.id.as_str(), clip));
            match &clip.kind {
                ClipKind::Video { .. } | ClipKind::Audio { .. } => media_clips.push(clip),
                ClipKind::Image { .. } | ClipKind::Component { .. } => non_media_clips.push(clip),
            }
            if !clip.disabled
                && matches!(
                    &clip.kind,
                    ClipKind::Component {
                        backend: ComponentBackend::Web
                            | ComponentBackend::Remotion
                            | ComponentBackend::Hyperframes,
                        ..
                    }
                )
                && clip
                    .effects
                    .iter()
                    .any(|fx| fx.enabled && is_pixel_effect(&fx.effect_type))
            {
                html_pixel_clips.push(clip);
            }
        }
    }

    for track in &doc.tracks {
        for clip in &track.clips {
            // --- FC2001: empty src / composition_src ---
            match &clip.kind {
                ClipKind::Video {
                    src, media_start, ..
                }
                | ClipKind::Audio { src, media_start } => {
                    if src.trim().is_empty() {
                        diags.push(TimelineDiagnostic {
                            code: "FC2001".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!("FC2001: clip '{}' has an empty media src", clip.id),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                    if !media_start.is_finite() || *media_start < -EPS {
                        diags.push(TimelineDiagnostic {
                            code: "FC2003".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "FC2003: clip '{}' has invalid negative/non-finite media_start ({media_start})",
                                clip.id
                            ),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                }
                ClipKind::Image { src } => {
                    if src.trim().is_empty() {
                        diags.push(TimelineDiagnostic {
                            code: "FC2001".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!("FC2001: image clip '{}' has an empty src", clip.id),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                }
                ClipKind::Component {
                    composition_src,
                    variables,
                    ..
                } => {
                    if composition_src.trim().is_empty() {
                        diags.push(TimelineDiagnostic {
                            code: "FC2001".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "FC2001: component clip '{}' has an empty data-composition-src",
                                clip.id
                            ),
                            target_id: Some(clip.id.clone()),
                        });
                    }

                    // --- FC1126 / FC2039: captionStyle / trackDefaults shape on clips ---
                    for key in ["captionStyle", "trackDefaults"] {
                        if let Some(val) = variables.get(key) {
                            if !val.is_object() {
                                diags.push(TimelineDiagnostic {
                                    code: "FC1126".to_string(),
                                    severity: DiagnosticSeverity::Error,
                                    message: format!(
                                        "FC1126: clip '{}' caption style container '{key}' must be a JSON object",
                                        clip.id
                                    ),
                                    target_id: Some(clip.id.clone()),
                                });
                            } else if !is_builtin_caption_component(composition_src) {
                                diags.push(TimelineDiagnostic {
                                    code: "FC2039".to_string(),
                                    severity: DiagnosticSeverity::Error,
                                    message: format!(
                                        "FC2039: clip '{}' uses legacy/custom caption component '{}' which does not support track-level caption styles ('{key}')",
                                        clip.id, composition_src
                                    ),
                                    target_id: Some(clip.id.clone()),
                                });
                            }
                        }
                    }

                    // --- ADR-095 FC2037 (Error) & FC2038 (Warning) on built-in captions ---
                    if is_builtin_caption_component(composition_src) {
                        let clean_clip_css = clip
                            .style
                            .as_deref()
                            .and_then(|s| overrides_and_manifests::strip_overrides_from_style(s).0);
                        let vars_map: serde_json::Map<String, Value> = variables
                            .iter()
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect();
                        check_adr095_caption_style_object(
                            &vars_map,
                            clean_clip_css.as_deref(),
                            Some(&clip.id),
                            &mut diags,
                        );
                    }
                }
            }

            // --- FC1121: CSS `transition` property on clip inline style ---
            // --- FC1122: unknown keys inside clip data-fc-overrides JSON ---
            if let Some(raw_style) = clip.style.as_deref() {
                let (clean_css, raw_overrides) =
                    overrides_and_manifests::strip_overrides_from_style(raw_style);
                if let Some(css) = clean_css {
                    for (prop, _) in parse_css_declarations(&css) {
                        if prop == "transition" || prop.starts_with("transition-") {
                            diags.push(TimelineDiagnostic {
                                code: "FC1121".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC1121: CSS '{prop}' is unsupported on timeline clip '{}'",
                                    clip.id
                                ),
                                target_id: Some(clip.id.clone()),
                            });
                        } else if prop.starts_with("data-fc-")
                            && !KNOWN_DATA_FC_ATTRS.contains(&prop.as_str())
                        {
                            diags.push(TimelineDiagnostic {
                                code: "FC1118".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC1118: unknown data-fc-* extension '{prop}' on clip '{}'",
                                    clip.id
                                ),
                                target_id: Some(clip.id.clone()),
                            });
                        }
                    }
                }
                if let Some(ov_raw) = raw_overrides
                    && let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&ov_raw)
                {
                    check_unknown_keys(
                        "data-fc-overrides",
                        &obj,
                        &[
                            "version", "x", "y", "width", "height", "scaleX", "scale_x", "scaleY",
                            "scale_y", "rotation", "opacity", "crop", "fitMode", "fit_mode",
                            "items",
                        ],
                        Some(&clip.id),
                        &mut diags,
                    );
                }
            }

            // --- FC1601 / FC1602: VolumeEnvelope validation ---
            if let Some(ref env) = clip.volume_envelope {
                if env.version != 1 {
                    diags.push(TimelineDiagnostic {
                        code: "FC1602".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC1602: clip '{}' has unsupported volume envelope version {}, expected 1",
                            clip.id, env.version
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                }
                if env.points.is_empty() {
                    diags.push(TimelineDiagnostic {
                        code: "FC1601".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC1601: clip '{}' volume envelope must contain at least one point",
                            clip.id
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                } else {
                    let mut prev_t: Option<f64> = None;
                    for pt in &env.points {
                        if !pt.t.is_finite() || pt.t < -EPS || pt.t > clip.duration + 1e-4 {
                            diags.push(TimelineDiagnostic {
                                code: "FC1601".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC1601: clip '{}' volume envelope point t={:.3} is outside [0, {:.3}]",
                                    clip.id, pt.t, clip.duration
                                ),
                                target_id: Some(clip.id.clone()),
                            });
                        }
                        if !pt.gain.is_finite() || pt.gain < -EPS || pt.gain > 4.0 + EPS {
                            diags.push(TimelineDiagnostic {
                                code: "FC1601".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC1601: clip '{}' volume envelope gain={} must be within 0.0..=4.0",
                                    clip.id, pt.gain
                                ),
                                target_id: Some(clip.id.clone()),
                            });
                        }
                        if let Some(prev) = prev_t
                            && pt.t <= prev + 1e-9
                        {
                            diags.push(TimelineDiagnostic {
                                code: "FC1601".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC1601: clip '{}' volume envelope timestamps must be strictly increasing ({:.3} <= {:.3})",
                                    clip.id, pt.t, prev
                                ),
                                target_id: Some(clip.id.clone()),
                            });
                        }
                        prev_t = Some(pt.t);
                    }
                }
            }

            // --- FC1801: SpeedCurve validation ---
            if let Some(ref curve) = clip.speed_curve {
                if !matches!(clip.kind, ClipKind::Video { .. }) {
                    diags.push(TimelineDiagnostic {
                        code: "FC1801".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC1801: data-fc-speed is only supported on <video> clips (found on '{}')",
                            clip.id
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                }
                if curve.version != 1 {
                    diags.push(TimelineDiagnostic {
                        code: "FC1801".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC1801: clip '{}' has unsupported speed curve version {}, expected 1",
                            clip.id, curve.version
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                }
                if !curve.reverse && curve.keys.is_empty() {
                    diags.push(TimelineDiagnostic {
                        code: "FC1801".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC1801: clip '{}' speed curve requires non-empty keys or reverse=true",
                            clip.id
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                }
                let mut prev_t: Option<f64> = None;
                for k in &curve.keys {
                    if !k.t.is_finite() || k.t < -EPS || k.t > clip.duration + 1e-4 {
                        diags.push(TimelineDiagnostic {
                            code: "FC1801".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "FC1801: clip '{}' speed keyframe t={:.3} is outside [0, {:.3}]",
                                clip.id, k.t, clip.duration
                            ),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                    if !k.rate.is_finite() || k.rate <= 0.0 || k.rate > 32.0 + EPS {
                        diags.push(TimelineDiagnostic {
                            code: "FC1801".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "FC1801: clip '{}' speed keyframe rate={} must be finite and in (0, 32]",
                                clip.id, k.rate
                            ),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                    if !matches!(
                        k.ease.as_str(),
                        "linear"
                            | "hold"
                            | "smooth"
                            | "ease"
                            | "ease-in"
                            | "ease-out"
                            | "ease-in-out"
                    ) {
                        diags.push(TimelineDiagnostic {
                            code: "FC1801".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "FC1801: clip '{}' speed keyframe uses unsupported ease '{}'",
                                clip.id, k.ease
                            ),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                    if let Some(prev) = prev_t
                        && k.t <= prev + 1e-9
                    {
                        diags.push(TimelineDiagnostic {
                            code: "FC1801".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "FC1801: clip '{}' speed keyframe timestamps must be strictly increasing ({:.3} <= {:.3})",
                                clip.id, k.t, prev
                            ),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                    prev_t = Some(k.t);
                }
            }

            // --- Effects: FC1302, FC2305, FC2312, FC2313, FC7159 ---
            let mut saw_geometric_distortion = false;
            for fx in &clip.effects {
                // FC1302: legacy or unversioned effect type
                if !is_valid_versioned_type(&fx.effect_type) {
                    diags.push(TimelineDiagnostic {
                        code: "FC1302".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC1302: effect '{}' on clip '{}' must use a versioned ID (<namespace>.<name>@<version>)",
                            fx.effect_type, clip.id
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                }

                // FC2305: visual/pixel effect applied to an audio-only clip
                if fx.enabled
                    && matches!(clip.kind, ClipKind::Audio { .. })
                    && is_pixel_effect(&fx.effect_type)
                {
                    diags.push(TimelineDiagnostic {
                        code: "FC2305".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC2305: visual/pixel effect '{}' cannot be applied to audio-only clip '{}'",
                            fx.effect_type, clip.id
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                }

                let slug = effect_slug(&fx.effect_type);

                // FC2312: camera tracker solve validation
                if fx.enabled && (slug == "camera-tracker" || slug == "3d-camera-tracker") {
                    validate_camera_tracker_fc2312(clip, fx, &mut diags);
                }

                // FC2313: warp stabilizer solve & ordering validation
                if fx.enabled && slug == "warp-stabilizer" {
                    validate_warp_stabilizer_fc2313(clip, fx, saw_geometric_distortion, &mut diags);
                }

                if fx.enabled && GEOMETRIC_DISTORTION_SLUGS.contains(&slug) {
                    saw_geometric_distortion = true;
                }

                // FC7159: Colorama customCycle & hex color parameter validation
                validate_effect_color_params_fc7159(
                    &clip.id,
                    &fx.effect_type,
                    &fx.params,
                    &mut diags,
                );
            }

            // --- Word Anchor semantic warnings (FC2701..FC2704) ---
            validate_clip_word_anchor_semantics_in_memory(
                clip,
                &media_clips,
                &non_media_clips,
                &mut diags,
            );
        }
    }

    // --- Transitions: FC1202, FC2305, FC7159 ---
    for tr in &doc.transitions {
        if !is_valid_versioned_type(&tr.transition_type) {
            diags.push(TimelineDiagnostic {
                code: "FC1202".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC1202: transition '{}' type '{}' must use a versioned ID (<namespace>.<name>@<version>)",
                    tr.id, tr.transition_type
                ),
                target_id: Some(tr.id.clone()),
            });
        }

        if tr.from == tr.to {
            diags.push(TimelineDiagnostic {
                code: "FC2305".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2305: transition '{}' cannot target the same clip '{}' for both 'from' and 'to'",
                    tr.id, tr.from
                ),
                target_id: Some(tr.id.clone()),
            });
        }

        if !tr.duration.is_finite()
            || tr.duration <= 0.0
            || !tr.start.is_finite()
            || tr.start < -EPS
        {
            diags.push(TimelineDiagnostic {
                code: "FC2305".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2305: transition '{}' has invalid timing start={:.3}, duration={:.3}",
                    tr.id, tr.start, tr.duration
                ),
                target_id: Some(tr.id.clone()),
            });
        }

        if !matches!(tr.audio.as_str(), "none" | "crossfade") {
            diags.push(TimelineDiagnostic {
                code: "FC2305".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2305: transition '{}' has invalid audio mode '{}', expected \"none\" or \"crossfade\"",
                    tr.id, tr.audio
                ),
                target_id: Some(tr.id.clone()),
            });
        }

        if let (Some(&(_, from_clip)), Some(&(_, to_clip))) = (
            clips_by_id.get(tr.from.as_str()),
            clips_by_id.get(tr.to.as_str()),
        ) {
            if matches!(from_clip.kind, ClipKind::Audio { .. })
                || matches!(to_clip.kind, ClipKind::Audio { .. })
            {
                diags.push(TimelineDiagnostic {
                    code: "FC2305".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2305: transition '{}' cannot apply visual/pixel transition to audio-only clip",
                        tr.id
                    ),
                    target_id: Some(tr.id.clone()),
                });
            }

            let tr_slug = effect_slug(&tr.transition_type);
            if PIXEL_TRANSITION_SLUGS.contains(&tr_slug) {
                for endpoint in [from_clip, to_clip] {
                    if endpoint
                        .effects
                        .iter()
                        .any(|fx| fx.enabled && is_css_only_effect(&fx.effect_type))
                    {
                        diags.push(TimelineDiagnostic {
                            code: "FC2305".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "FC2305: pixel transition '{}' cannot combine with enabled CSS effect on clip '{}'",
                                tr.id, endpoint.id
                            ),
                            target_id: Some(tr.id.clone()),
                        });
                    }
                }
            }
        }

        validate_effect_color_params_fc7159(&tr.id, &tr.transition_type, &tr.params, &mut diags);
    }

    // --- FC3005: > 4 simultaneous overlapping HTML component layers with enabled pixel effects ---
    if html_pixel_clips.len() > 4 {
        let mut events: Vec<(f64, i32)> = Vec::with_capacity(html_pixel_clips.len() * 2);
        for c in &html_pixel_clips {
            events.push((c.start, 1));
            events.push((c.end(), -1));
        }
        events.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        let mut active = 0i32;
        let mut peak = 0i32;
        for (_, delta) in events {
            active += delta;
            peak = peak.max(active);
        }
        if peak > 4 {
            diags.push(TimelineDiagnostic {
                code: "FC3005".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC3005: {peak} simultaneous HTML component layers with pixel effects exceed the 4-layer pixel capture limit"
                ),
                target_id: Some(doc.id.clone()),
            });
        }
    }

    diags
}

/// Runs workspace-aware Protocol v2 diagnostics requiring filesystem context (`project_root`)
/// and optional probed media durations (`asset_durations`):
/// - `FC1009`, `FC1118`, `FC1120`, `FC1121`, `FC1122`, `FC1126`, `FC2039`, `FC2040` on active
///   on-disk timeline HTML (when matching `doc`)
/// - `FC2001`: missing sequence HTML, missing component/sub-composition HTML, or missing media
/// - `FC2003`: clip media overrun against `asset_durations`
/// - `FC2017`: `<meta name="fc-format-version">` inside component HTML
/// - `FC2030`: invalid raw `media` declaration in component `manifest.json`
/// - `FC2034`: undeclared unmuted `<audio>`/`<video>` in web component HTML
/// - `FC2041`: static `@project/...`/`@external/...` missing or non-media reference in component
/// - `FC2302`: invalid custom effect/transition `manifest.json`
/// - `FC2701`–`FC2703`: transcript-backed word anchor validation
/// - `FC3005`: HTML component with pixel effect missing/empty source entry
/// - `FC3020`: `resources.complete: true` component referencing undeclared asset
pub(crate) fn validate_workspace_protocol_rules(
    doc: &TimelineDocument,
    project_root: &Path,
    asset_durations: Option<&HashMap<String, f64>>,
    parsed_manifests: &HashMap<PathBuf, Option<ComponentManifest>>,
    check_disk_raw_html: bool,
) -> Vec<TimelineDiagnostic> {
    let mut diags = Vec::new();
    let source_dir = project_root.join("source");

    // 1. Validate source/flova.html active sequence files exist (FC2001) and collect candidate
    //    timeline files across ALL manifest sequences (plus fallback `timeline.html`) to run raw
    //    HTML rules on whichever on-disk sequence matches `doc`.
    let flova_path = source_dir.join("flova.html");
    let mut candidate_tl_paths: Vec<PathBuf> = Vec::new();
    let mut seen_tl_paths: HashSet<PathBuf> = HashSet::new();
    let mut push_candidate = |p: PathBuf| {
        if seen_tl_paths.insert(p.clone()) {
            candidate_tl_paths.push(p);
        }
    };

    if let Ok(flova_html) = fs::read_to_string(&flova_path)
        && let Ok(manifest) = overrides_and_manifests::parse_project_manifest_html(&flova_html)
    {
        for seq in &manifest.sequences {
            let norm = overrides_and_manifests::normalize_rel_path(&seq.href);
            if overrides_and_manifests::is_safe_relative_path(&norm) {
                let seq_file = source_dir.join(&norm);
                if !seq_file.is_file() {
                    diags.push(TimelineDiagnostic {
                        code: "FC2001".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC2001: timeline sequence '{}' references missing file '{}'",
                            seq.id, seq.href
                        ),
                        target_id: Some(seq.id.clone()),
                    });
                } else {
                    push_candidate(seq_file);
                }
            }
        }
    }
    push_candidate(source_dir.join("timelines/landscape-main.html"));
    push_candidate(source_dir.join("timeline.html"));

    if check_disk_raw_html {
        for candidate_path in &candidate_tl_paths {
            if let Ok(disk_html) = fs::read_to_string(candidate_path)
                && let Ok(disk_doc) = TimelineDocument::from_html(&disk_html)
                && disk_doc == *doc
            {
                diags.extend(validate_raw_timeline_html(&disk_html));
                break;
            }
        }
    }

    // 2. Auto-load `.viva/media-map.json` (when present) for automatic FC2003 duration checks and
    //    registered-asset FC2001 disk existence checks; caller-supplied `asset_durations` take
    //    precedence over media-map durations.
    let media_map_index = load_workspace_media_map_index(project_root);

    // Media duration overrun (FC2003) & missing media (FC2001)
    for track in &doc.tracks {
        for clip in &track.clips {
            match &clip.kind {
                ClipKind::Video {
                    src, media_start, ..
                }
                | ClipKind::Audio { src, media_start } => {
                    let mut emitted_missing_fc2001 = false;
                    let resolved_dur = asset_durations
                        .and_then(|durations| lookup_asset_duration(durations, src))
                        .or_else(|| lookup_asset_duration(&media_map_index.durations, src));

                    if let Some(asset_dur) = resolved_dur {
                        if !asset_dur.is_finite() || asset_dur < 0.0 {
                            diags.push(TimelineDiagnostic {
                                code: "FC2001".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC2001: clip '{}' references missing or unreadable media '{}'",
                                    clip.id, src
                                ),
                                target_id: Some(clip.id.clone()),
                            });
                            emitted_missing_fc2001 = true;
                        } else {
                            let consumed = if let Some(ref curve) = clip.speed_curve {
                                curve.consumed_source_duration(clip.duration)
                            } else {
                                let rate = clip
                                    .playback_rate
                                    .filter(|r| r.is_finite() && *r > EPS)
                                    .unwrap_or(1.0);
                                clip.duration * rate
                            };
                            let required_end = media_start.max(0.0) + consumed;
                            if required_end > asset_dur + 1e-3 {
                                diags.push(TimelineDiagnostic {
                                    code: "FC2003".to_string(),
                                    severity: DiagnosticSeverity::Error,
                                    message: format!(
                                        "FC2003: clip '{}' consumes source [{:.3}..{:.3}s], exceeding media '{}' length ({:.3}s)",
                                        clip.id,
                                        media_start.max(0.0),
                                        required_end,
                                        src,
                                        asset_dur
                                    ),
                                    target_id: Some(clip.id.clone()),
                                });
                            }
                        }
                    }

                    if !emitted_missing_fc2001 {
                        check_clip_media_exists_fc2001(
                            &clip.id,
                            src,
                            false,
                            project_root,
                            &source_dir,
                            &media_map_index,
                            &mut diags,
                        );
                    }
                }
                ClipKind::Image { src } => {
                    check_clip_media_exists_fc2001(
                        &clip.id,
                        src,
                        true,
                        project_root,
                        &source_dir,
                        &media_map_index,
                        &mut diags,
                    );
                }
                ClipKind::Component {
                    composition_src,
                    backend,
                    ..
                } => {
                    validate_workspace_component_clip(
                        clip,
                        composition_src,
                        *backend,
                        project_root,
                        &source_dir,
                        parsed_manifests,
                        &mut diags,
                    );
                }
            }
        }
    }

    // 3. Custom effect / transition manifests under source/effects/ and source/transitions/ (FC2302)
    validate_custom_effect_manifests(&source_dir, &mut diags);

    // 4. Transcript-backed word anchor validation (FC2701, FC2702, FC2703)
    validate_workspace_transcript_anchors(doc, project_root, &mut diags);

    diags
}

fn validate_workspace_component_clip(
    clip: &Clip,
    composition_src: &str,
    backend: ComponentBackend,
    project_root: &Path,
    source_dir: &Path,
    parsed_manifests: &HashMap<PathBuf, Option<ComponentManifest>>,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    if is_builtin_caption_component(composition_src) {
        return;
    }

    let norm = overrides_and_manifests::normalize_rel_path(composition_src);
    let rel_in_source = norm.strip_prefix("source/").unwrap_or(&norm);
    if !overrides_and_manifests::is_safe_relative_path(rel_in_source) {
        return;
    }

    let candidate = source_dir.join(rel_in_source);
    let comp_slug_dir = rel_in_source
        .strip_prefix("components/")
        .and_then(|rest| rest.split('/').next())
        .filter(|slug| !slug.is_empty())
        .map(|slug| source_dir.join("components").join(slug));

    // --- FC2001: missing sub-composition or on-disk component entry file ---
    if backend == ComponentBackend::Timeline {
        let is_subcomp_path =
            rel_in_source.starts_with("components/") || rel_in_source.starts_with("compositions/");
        if is_subcomp_path && !candidate.is_file() {
            let dir_exists = comp_slug_dir.as_ref().is_some_and(|d| d.is_dir())
                || source_dir.join("compositions").is_dir();
            if dir_exists {
                diags.push(TimelineDiagnostic {
                    code: "FC2001".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2001: sub-composition '{}' referenced by clip '{}' does not exist",
                        composition_src, clip.id
                    ),
                    target_id: Some(clip.id.clone()),
                });
            }
        }
        return;
    }

    if !matches!(
        backend,
        ComponentBackend::Web | ComponentBackend::Remotion | ComponentBackend::Hyperframes
    ) {
        return;
    }

    let comp_dir = if let Some(ref d) = comp_slug_dir
        && d.is_dir()
    {
        d.clone()
    } else if candidate.is_file() {
        match candidate.parent() {
            Some(p) => p.to_path_buf(),
            None => return,
        }
    } else {
        return;
    };

    let entry_file = if candidate.is_dir() {
        candidate.join("index.html")
    } else {
        candidate.clone()
    };

    if !entry_file.is_file() {
        diags.push(TimelineDiagnostic {
            code: "FC2001".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!(
                "FC2001: component entry '{}' referenced by clip '{}' does not exist",
                composition_src, clip.id
            ),
            target_id: Some(clip.id.clone()),
        });
        if clip
            .effects
            .iter()
            .any(|fx| fx.enabled && is_pixel_effect(&fx.effect_type))
        {
            diags.push(TimelineDiagnostic {
                code: "FC3005".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC3005: cannot capture HTML layer pixels for clip '{}' because component entry '{}' is missing",
                    clip.id, composition_src
                ),
                target_id: Some(clip.id.clone()),
            });
        }
        return;
    }

    let manifest_path = comp_dir.join("manifest.json");
    let manifest_opt = parsed_manifests
        .get(&manifest_path)
        .and_then(|opt| opt.as_ref());

    // --- FC2030: raw manifest.json `media` field shape validation ---
    if let Ok(raw_manifest) = fs::read_to_string(&manifest_path)
        && let Ok(Value::Object(root_obj)) = serde_json::from_str::<Value>(&raw_manifest)
        && let Some(media_val) = root_obj.get("media")
    {
        validate_raw_manifest_media_fc2030(media_val, backend, &clip.id, diags);
    }

    // Read component entry HTML for FC2017, FC2034, FC3005
    if let Ok(comp_html) = fs::read_to_string(&entry_file) {
        if comp_html.trim().is_empty()
            && clip
                .effects
                .iter()
                .any(|fx| fx.enabled && is_pixel_effect(&fx.effect_type))
        {
            diags.push(TimelineDiagnostic {
                code: "FC3005".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC3005: cannot capture HTML layer pixels for clip '{}' because '{}' is empty",
                    clip.id, composition_src
                ),
                target_id: Some(clip.id.clone()),
            });
        }

        // --- FC2017: component HTML must NOT contain <meta name="fc-format-version"> ---
        if html_contains_meta_name(&comp_html, "fc-format-version") {
            diags.push(TimelineDiagnostic {
                code: "FC2017".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2017: component HTML '{}' must not contain <meta name=\"fc-format-version\"> (reserved for timelines and sub-compositions)",
                    composition_src
                ),
                target_id: Some(clip.id.clone()),
            });
        }

        // --- FC2034: unmuted <audio>/<video> inside web/hyperframes component undeclared in manifest.media ---
        if matches!(
            backend,
            ComponentBackend::Web | ComponentBackend::Hyperframes
        ) {
            check_undeclared_unmuted_media_fc2034(
                &comp_html,
                manifest_opt,
                &clip.id,
                composition_src,
                diags,
            );
        }
    }

    // --- FC2041 & FC3020: scan component source files (excluding generator/) ---
    let mut source_files = Vec::new();
    collect_component_source_files(&comp_dir, &comp_dir, &mut source_files);

    let mut declared_paths: HashSet<String> = HashSet::new();
    let mut resources_complete = false;
    if let Some(m) = manifest_opt {
        resources_complete = m.resources.complete;
        if let Some(ref entry) = m.entry {
            declared_paths.insert(overrides_and_manifests::normalize_rel_path(entry));
        }
        for item in &m.resources.items {
            declared_paths.insert(overrides_and_manifests::normalize_rel_path(&item.path));
        }
        for slot in &m.media {
            if let Some(ref s) = slot.src {
                declared_paths.insert(overrides_and_manifests::normalize_rel_path(s));
            }
        }
    }

    let mut emitted_2041: HashSet<String> = HashSet::new();
    let mut emitted_3020: HashSet<String> = HashSet::new();

    for file_path in source_files {
        let Ok(content) = fs::read_to_string(&file_path) else {
            continue;
        };

        // Extract static @project/... and @external/... literals for FC2041 & FC3020
        for proj_ref in extract_project_literals(&content) {
            let norm_ref = overrides_and_manifests::normalize_rel_path(&proj_ref);
            let ext = Path::new(&norm_ref)
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase());
            let is_non_media = ext
                .as_deref()
                .is_some_and(|e| NON_MEDIA_EXTENSIONS.contains(&e));

            if is_non_media {
                if emitted_2041.insert(norm_ref.clone()) {
                    diags.push(TimelineDiagnostic {
                        code: "FC2041".to_string(),
                        severity: DiagnosticSeverity::Warning,
                        message: format!(
                            "FC2041: component '{}' statically references non-media project path '{proj_ref}' (move data/font assets inside the component folder)",
                            composition_src
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                }
            } else if let Some(rel) = norm_ref.strip_prefix("@project/")
                && overrides_and_manifests::is_safe_relative_path(rel)
                && !project_root.join(rel).is_file()
                && !declared_paths.contains(&norm_ref)
                && emitted_2041.insert(norm_ref.clone())
            {
                diags.push(TimelineDiagnostic {
                    code: "FC2041".to_string(),
                    severity: DiagnosticSeverity::Warning,
                    message: format!(
                        "FC2041: component '{}' statically references missing or unregistered project file '{proj_ref}'",
                        composition_src
                    ),
                    target_id: Some(clip.id.clone()),
                });
            }

            if resources_complete
                && !declared_paths.contains(&norm_ref)
                && emitted_3020.insert(norm_ref.clone())
            {
                diags.push(TimelineDiagnostic {
                    code: "FC3020".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC3020: component '{}' declares resources.complete=true without listing '{proj_ref}' in resources.items or media",
                        composition_src
                    ),
                    target_id: Some(clip.id.clone()),
                });
            }
        }

        // Extract local HTML src/href and CSS url(...) references for FC3020 when resources.complete == true
        if resources_complete {
            for local_ref in extract_local_asset_refs(&content) {
                let norm_ref = overrides_and_manifests::normalize_rel_path(&local_ref);
                if !declared_paths.contains(&norm_ref) && emitted_3020.insert(norm_ref.clone()) {
                    diags.push(TimelineDiagnostic {
                        code: "FC3020".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC3020: component '{}' declares resources.complete=true without listing local asset '{local_ref}' in resources.items or media",
                            composition_src
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Internal rule helpers
// ---------------------------------------------------------------------------

fn check_output_color_meta(html: &str, diags: &mut Vec<TimelineDiagnostic>) {
    let mut count = 0usize;
    let mut idx = 0;
    while let Some(lt_rel) = html[idx..].find('<') {
        let lt = idx + lt_rel;
        let Some(tag_len) = find_tag_close(&html[lt..]) else {
            break;
        };
        let raw_tag = &html[lt..lt + tag_len + 1];
        idx = lt + tag_len + 1;

        let tag_name = raw_tag[1..]
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches(['>', '/'])
            .to_ascii_lowercase();
        if tag_name != "meta" {
            continue;
        }
        let attrs = parse_attrs(raw_tag);
        if attrs
            .get("name")
            .is_some_and(|n| n.eq_ignore_ascii_case("fc-output-color"))
        {
            count += 1;
            let content = attrs
                .get("content")
                .map(String::as_str)
                .unwrap_or("")
                .trim();
            if content != "srgb-to-bt709" {
                diags.push(TimelineDiagnostic {
                    code: "FC1009".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC1009: invalid fc-output-color value '{content}', expected \"srgb-to-bt709\""
                    ),
                    target_id: None,
                });
            }
        }
    }
    if count > 1 {
        diags.push(TimelineDiagnostic {
            code: "FC1009".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!(
                "FC1009: duplicate <meta name=\"fc-output-color\"> declarations ({count} found, at most 1 allowed)"
            ),
            target_id: None,
        });
    }
}

fn check_style_blocks_fc1121(html: &str, diags: &mut Vec<TimelineDiagnostic>) {
    let lower = html.to_ascii_lowercase();
    let mut cursor = 0;
    while let Some(open_rel) = lower[cursor..].find("<style") {
        let open_pos = cursor + open_rel;
        let Some(tag_len) = find_tag_close(&html[open_pos..]) else {
            break;
        };
        let body_start = open_pos + tag_len + 1;
        let Some(close_rel) = lower[body_start..].find("</style>") else {
            break;
        };
        let css_body = &html[body_start..body_start + close_rel];
        cursor = body_start + close_rel + "</style>".len();

        // Strip CSS comments and walk top-level selector { decls } rules (skipping @keyframes bodies).
        let stripped = strip_css_comments(css_body);
        let bytes = stripped.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let sel_start = i;
            while i < bytes.len() && bytes[i] != b'{' {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let selector = stripped[sel_start..i].trim();
            i += 1; // skip '{'
            let body_begin = i;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'{' {
                    depth += 1;
                } else if bytes[i] == b'}' {
                    depth -= 1;
                }
                i += 1;
            }
            let body_end = if depth == 0 { i - 1 } else { i };
            let rule_body = &stripped[body_begin..body_end];

            let sel_lower = selector.to_ascii_lowercase();
            if sel_lower.starts_with("@keyframes") {
                continue;
            }

            let is_disallowed_anim_selector = sel_lower.contains("::before")
                || sel_lower.contains("::after")
                || sel_lower.contains(":before")
                || sel_lower.contains(":after")
                || sel_lower.split(',').any(|part| {
                    let p = part.trim();
                    matches!(p, "html" | "body" | ":root" | "main" | "section")
                        || p.starts_with("main ")
                        || p.starts_with("main.")
                        || p.starts_with("main#")
                        || p.starts_with("section.")
                        || p.starts_with("section#")
                        || p.ends_with(" section")
                        || p.ends_with(" main")
                });

            for (prop, _) in parse_css_declarations(rule_body) {
                if prop == "transition" || prop.starts_with("transition-") {
                    diags.push(TimelineDiagnostic {
                        code: "FC1121".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC1121: CSS '{prop}' in selector '{selector}' is not supported on timeline documents"
                        ),
                        target_id: None,
                    });
                } else if is_disallowed_anim_selector
                    && (prop == "animation" || prop.starts_with("animation-"))
                {
                    diags.push(TimelineDiagnostic {
                        code: "FC1121".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC1121: CSS '{prop}' on root/<section>/pseudo-element selector '{selector}' is not allowed"
                        ),
                        target_id: None,
                    });
                }
            }
        }
    }
}

fn strip_css_comments(css: &str) -> String {
    let mut out = String::with_capacity(css.len());
    let mut rest = css;
    while let Some(start) = rest.find("/*") {
        out.push_str(&rest[..start]);
        if let Some(end) = rest[start + 2..].find("*/") {
            rest = &rest[start + 2 + end + 2..];
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn parse_css_declarations(css: &str) -> Vec<(String, String)> {
    let mut decls = Vec::new();
    for part in css.split(';') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((prop, val)) = trimmed.split_once(':') {
            let p = prop.trim().to_ascii_lowercase();
            let v = val.trim().to_string();
            if !p.is_empty() {
                decls.push((p, v));
            }
        }
    }
    decls
}

fn check_unknown_keys(
    attr_name: &str,
    obj: &serde_json::Map<String, Value>,
    allowed: &[&str],
    target_id: Option<&str>,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            diags.push(TimelineDiagnostic {
                code: "FC1122".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC1122: unknown key '{key}' in structured attribute '{attr_name}'"
                ),
                target_id: target_id.map(str::to_string),
            });
        }
    }
}

fn validate_structured_json_attr(
    attr_name: &str,
    raw: &str,
    allowed_root: &[&str],
    nested_array: Option<(&str, &[&str])>,
    malformed_code: &str,
    target_id: Option<&str>,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    match serde_json::from_str::<Value>(raw) {
        Err(err) => {
            diags.push(TimelineDiagnostic {
                code: malformed_code.to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!("{malformed_code}: invalid JSON in {attr_name}: {err}"),
                target_id: target_id.map(str::to_string),
            });
        }
        Ok(Value::Object(obj)) => {
            check_unknown_keys(attr_name, &obj, allowed_root, target_id, diags);
            if let Some((arr_key, item_allowed)) = nested_array
                && let Some(Value::Array(items)) = obj.get(arr_key)
            {
                let nested_name = format!("{attr_name}.{arr_key}[]");
                for item in items {
                    if let Some(item_obj) = item.as_object() {
                        check_unknown_keys(&nested_name, item_obj, item_allowed, target_id, diags);
                    }
                }
            }
        }
        Ok(_) => {
            diags.push(TimelineDiagnostic {
                code: malformed_code.to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!("{malformed_code}: {attr_name} must be a JSON object"),
                target_id: target_id.map(str::to_string),
            });
        }
    }
}

/// Maps an ADR-095 parameter-owned CSS property name (lowercased) to its owning built-in caption
/// parameter group. Returns `None` for free CSS properties allowed in `style` (e.g. `text-shadow`,
/// `letter-spacing`, `padding`, `border-radius`, `-webkit-text-stroke`).
fn adr095_owning_params(css_prop: &str) -> Option<&'static [&'static str]> {
    match css_prop {
        "position" | "inset" | "top" | "right" | "bottom" | "left" | "translate" | "margin"
        | "align-items" | "align-self" => Some(&["position", "x", "y", "origin"]),
        "width" | "max-width" => Some(&["maxWidth"]),
        "white-space" => Some(&["wrap"]),
        "color" => Some(&["color"]),
        "font-size" | "font" => Some(&["fontSize"]),
        "font-family" => Some(&["fontFamily"]),
        "font-weight" => Some(&["fontWeight"]),
        "background" => Some(&["background"]),
        "animation" => Some(&["animation"]),
        p if p.starts_with("background-") => Some(&["background"]),
        p if p.starts_with("animation-") => Some(&["animation"]),
        _ => None,
    }
}

fn check_adr095_caption_style_object(
    params: &serde_json::Map<String, Value>,
    inline_clip_css: Option<&str>,
    target_id: Option<&str>,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    let mut style_props: Vec<String> = Vec::new();
    if let Some(style_val) = params.get("style") {
        match style_val {
            Value::Object(obj) => {
                for k in obj.keys() {
                    style_props.push(k.trim().to_ascii_lowercase());
                }
            }
            Value::String(css_str) => {
                for (p, _) in parse_css_declarations(css_str) {
                    style_props.push(p);
                }
            }
            _ => {}
        }
    }
    if let Some(css) = inline_clip_css {
        for (p, _) in parse_css_declarations(css) {
            style_props.push(p);
        }
    }

    let mut seen_props = HashSet::new();
    for prop in style_props {
        if !seen_props.insert(prop.clone()) {
            continue;
        }
        if let Some(owners) = adr095_owning_params(&prop) {
            let conflicting_owner = owners
                .iter()
                .copied()
                .find(|owner| params.contains_key(*owner));
            if let Some(owner) = conflicting_owner {
                diags.push(TimelineDiagnostic {
                    code: "FC2037".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2037: ADR-095 inline style property '{prop}' conflicts with declared caption parameter '{owner}'"
                    ),
                    target_id: target_id.map(str::to_string),
                });
            } else {
                diags.push(TimelineDiagnostic {
                    code: "FC2038".to_string(),
                    severity: DiagnosticSeverity::Warning,
                    message: format!(
                        "FC2038: ADR-095 inline style property '{prop}' is owned by caption parameter '{}'; move it to the parameter instead of style",
                        owners[0]
                    ),
                    target_id: target_id.map(str::to_string),
                });
            }
        }
    }
}

fn is_valid_versioned_type(id: &str) -> bool {
    let trimmed = id.trim();
    let Some((base, ver)) = trimmed.rsplit_once('@') else {
        return false;
    };
    if ver.is_empty()
        || !ver.bytes().all(|b| b.is_ascii_digit())
        || ver.parse::<u32>().ok().is_none_or(|v| v == 0)
    {
        return false;
    }
    let Some((ns, slug)) = base.split_once('.') else {
        return false;
    };
    !ns.is_empty()
        && !slug.is_empty()
        && ns
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        && slug
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
}

fn effect_slug(effect_type: &str) -> &str {
    let without_ver = effect_type.split('@').next().unwrap_or(effect_type);
    without_ver
        .split_once('.')
        .map(|(_, s)| s)
        .unwrap_or(without_ver)
}

fn is_audio_effect(effect_type: &str) -> bool {
    let slug = effect_slug(effect_type);
    slug.starts_with("audio-")
        || matches!(
            slug,
            "parametric-eq"
                | "compressor"
                | "reverb"
                | "de-esser"
                | "limiter"
                | "highpass"
                | "lowpass"
                | "high-low-pass"
                | "bandpass"
                | "noise-reduction"
                | "voice-enhance"
                | "stereo-mixer"
                | "stereo-width"
                | "pitch-shift"
                | "delay"
                | "chorus"
                | "flanger"
                | "phaser"
                | "distortion-audio"
                | "bass-treble"
                | "volume-gain"
                | "balance"
                | "loudness-normalize"
                | "gate"
        )
}

fn is_css_only_effect(effect_type: &str) -> bool {
    let slug = effect_slug(effect_type);
    slug.starts_with("css-")
}

fn is_pixel_effect(effect_type: &str) -> bool {
    !is_audio_effect(effect_type) && !is_css_only_effect(effect_type)
}

fn validate_camera_tracker_fc2312(
    clip: &Clip,
    fx: &crate::EffectInstance,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    if !matches!(clip.kind, ClipKind::Video { .. }) {
        diags.push(TimelineDiagnostic {
            code: "FC2312".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!(
                "FC2312: camera tracker '{}' requires a <video> clip (applied to '{}')",
                fx.effect_type, clip.id
            ),
            target_id: Some(clip.id.clone()),
        });
        return;
    }

    if let Some(mode) = fx.params.get("mode").and_then(Value::as_str)
        && !matches!(mode, "points" | "anchor" | "off")
    {
        diags.push(TimelineDiagnostic {
            code: "FC2312".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!(
                "FC2312: camera tracker on clip '{}' has invalid mode '{mode}'",
                clip.id
            ),
            target_id: Some(clip.id.clone()),
        });
    }

    if let Some(size) = fx.params.get("size").and_then(Value::as_f64)
        && (!size.is_finite() || !(10.0..=500.0).contains(&size))
    {
        diags.push(TimelineDiagnostic {
            code: "FC2312".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!(
                "FC2312: camera tracker on clip '{}' has size={size} outside 10..=500",
                clip.id
            ),
            target_id: Some(clip.id.clone()),
        });
    }

    let Some(sol_val) = fx.params.get("solution") else {
        return;
    };
    let parsed_sol: Option<Value> = match sol_val {
        Value::Null => return,
        Value::String(s) if s.trim().is_empty() => return,
        Value::String(s) => match serde_json::from_str::<Value>(s) {
            Ok(v) => Some(v),
            Err(err) => {
                diags.push(TimelineDiagnostic {
                    code: "FC2312".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2312: camera tracker on clip '{}' has malformed params.solution JSON: {err}",
                        clip.id
                    ),
                    target_id: Some(clip.id.clone()),
                });
                None
            }
        },
        Value::Object(_) => Some(sol_val.clone()),
        _ => {
            diags.push(TimelineDiagnostic {
                code: "FC2312".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2312: camera tracker on clip '{}' has invalid params.solution type",
                    clip.id
                ),
                target_id: Some(clip.id.clone()),
            });
            None
        }
    };

    if let Some(Value::Object(sol)) = parsed_sol {
        if sol.get("stale").and_then(Value::as_bool) == Some(true) {
            diags.push(TimelineDiagnostic {
                code: "FC2312".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2312: camera tracker solve on clip '{}' is marked stale; reanalyze or disable tracking",
                    clip.id
                ),
                target_id: Some(clip.id.clone()),
            });
        }
        if let ClipKind::Video {
            src, media_start, ..
        } = &clip.kind
        {
            for asset_key in ["asset", "src", "assetId", "asset_id"] {
                if let Some(sol_asset) = sol.get(asset_key).and_then(Value::as_str)
                    && !sol_asset.trim().is_empty()
                    && !asset_ref_matches(src, sol_asset)
                {
                    diags.push(TimelineDiagnostic {
                        code: "FC2312".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC2312: camera tracker solve on clip '{}' targets '{sol_asset}' which does not match clip source '{src}'",
                            clip.id
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                }
            }
            if let Some(fov) = sol
                .get("horizontalFov")
                .or_else(|| sol.get("fov"))
                .and_then(Value::as_f64)
                && (!fov.is_finite() || fov <= 0.0 || fov >= 180.0)
            {
                diags.push(TimelineDiagnostic {
                    code: "FC2312".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2312: camera tracker solve on clip '{}' has invalid FOV ({fov})",
                        clip.id
                    ),
                    target_id: Some(clip.id.clone()),
                });
            }
            check_solve_source_range(clip, *media_start, &sol, "FC2312", "camera tracker", diags);
        }
    }
}

fn validate_warp_stabilizer_fc2313(
    clip: &Clip,
    fx: &crate::EffectInstance,
    saw_geometric_distortion: bool,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    if !matches!(clip.kind, ClipKind::Video { .. }) {
        diags.push(TimelineDiagnostic {
            code: "FC2313".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!(
                "FC2313: warp stabilizer '{}' requires an original <video> clip (applied to '{}')",
                fx.effect_type, clip.id
            ),
            target_id: Some(clip.id.clone()),
        });
        return;
    }

    if saw_geometric_distortion {
        diags.push(TimelineDiagnostic {
            code: "FC2313".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!(
                "FC2313: warp stabilizer on clip '{}' must be placed before geometric distortion effects",
                clip.id
            ),
            target_id: Some(clip.id.clone()),
        });
    }

    let Some(sol_val) = fx.params.get("solution") else {
        // An omitted or empty solution passes through per Flova Protocol v2.
        return;
    };
    let parsed_sol: Option<Value> = match sol_val {
        Value::Null => return,
        Value::String(s) if s.trim().is_empty() => return,
        Value::String(s) if s.starts_with("$motion") => return,
        Value::String(s) => match serde_json::from_str::<Value>(s) {
            Ok(v) => Some(v),
            Err(err) => {
                diags.push(TimelineDiagnostic {
                    code: "FC2313".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2313: warp stabilizer on clip '{}' has malformed params.solution JSON: {err}",
                        clip.id
                    ),
                    target_id: Some(clip.id.clone()),
                });
                None
            }
        },
        Value::Object(_) => Some(sol_val.clone()),
        _ => {
            diags.push(TimelineDiagnostic {
                code: "FC2313".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2313: warp stabilizer on clip '{}' has invalid params.solution type",
                    clip.id
                ),
                target_id: Some(clip.id.clone()),
            });
            None
        }
    };

    if let Some(Value::Object(sol)) = parsed_sol {
        if sol.get("stale").and_then(Value::as_bool) == Some(true) {
            diags.push(TimelineDiagnostic {
                code: "FC2313".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2313: warp stabilizer solve on clip '{}' is stale; reanalyze clip motion",
                    clip.id
                ),
                target_id: Some(clip.id.clone()),
            });
        }
        if let Some(samples) = sol.get("samples").and_then(Value::as_array)
            && !(4..=3600).contains(&samples.len())
        {
            diags.push(TimelineDiagnostic {
                code: "FC2313".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2313: warp stabilizer solve on clip '{}' has {} motion samples (expected 4..=3600)",
                    clip.id,
                    samples.len()
                ),
                target_id: Some(clip.id.clone()),
            });
        }
        if let ClipKind::Video {
            src, media_start, ..
        } = &clip.kind
        {
            for asset_key in ["asset", "src", "assetId", "asset_id"] {
                if let Some(sol_asset) = sol.get(asset_key).and_then(Value::as_str)
                    && !sol_asset.trim().is_empty()
                    && !asset_ref_matches(src, sol_asset)
                {
                    diags.push(TimelineDiagnostic {
                        code: "FC2313".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC2313: warp stabilizer solve on clip '{}' targets '{sol_asset}' which does not match clip source '{src}'",
                            clip.id
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                }
            }
            check_solve_source_range(clip, *media_start, &sol, "FC2313", "warp stabilizer", diags);
        }
    }
}

fn check_solve_source_range(
    clip: &Clip,
    media_start: f64,
    sol: &serde_json::Map<String, Value>,
    code: &str,
    label: &str,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    let sol_range = sol
        .get("sourceRange")
        .and_then(Value::as_object)
        .and_then(|r| {
            let s = r.get("start").and_then(Value::as_f64)?;
            let e = r.get("end").and_then(Value::as_f64)?;
            Some((s, e))
        })
        .or_else(|| {
            let s = sol.get("mediaStart").and_then(Value::as_f64)?;
            let e = sol.get("mediaEnd").and_then(Value::as_f64)?;
            Some((s, e))
        });

    if let Some((sol_start, sol_end)) = sol_range {
        let consumed = if let Some(ref curve) = clip.speed_curve {
            curve.consumed_source_duration(clip.duration)
        } else {
            clip.duration
                * clip
                    .playback_rate
                    .filter(|r| r.is_finite() && *r > EPS)
                    .unwrap_or(1.0)
        };
        let clip_end = media_start + consumed;
        if media_start < sol_start - 1e-3 || clip_end > sol_end + 1e-3 {
            diags.push(TimelineDiagnostic {
                code: code.to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "{code}: {label} solve range [{sol_start:.3}..{sol_end:.3}s] no longer covers clip '{}' source span [{media_start:.3}..{clip_end:.3}s]",
                    clip.id
                ),
                target_id: Some(clip.id.clone()),
            });
        }
    }
}

fn validate_effect_color_params_fc7159(
    target_id: &str,
    effect_type: &str,
    params: &std::collections::BTreeMap<String, Value>,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    let slug = effect_slug(effect_type);
    if slug == "colorama" && params.get("palette").and_then(Value::as_str) == Some("customCycle") {
        for key in ["colorA", "colorB", "colorC"] {
            match params.get(key).and_then(Value::as_str) {
                Some(color_str) if is_valid_color_literal(color_str) => {}
                Some(bad) => {
                    diags.push(TimelineDiagnostic {
                        code: "FC7159".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC7159: colorama customCycle '{key}' has invalid color value '{bad}' on '{target_id}'"
                        ),
                        target_id: Some(target_id.to_string()),
                    });
                }
                None => {
                    diags.push(TimelineDiagnostic {
                        code: "FC7159".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC7159: colorama customCycle requires '{key}' hex color parameter on '{target_id}'"
                        ),
                        target_id: Some(target_id.to_string()),
                    });
                }
            }
        }
    }

    for (key, val) in params {
        if let Some(s) = val.as_str()
            && s.trim().starts_with('#')
            && !is_valid_hex_color(s.trim())
        {
            diags.push(TimelineDiagnostic {
                code: "FC7159".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC7159: effect/transition '{effect_type}' param '{key}' has malformed hex color '{s}' on '{target_id}'"
                ),
                target_id: Some(target_id.to_string()),
            });
        }
    }
}

fn is_valid_hex_color(s: &str) -> bool {
    let Some(hex) = s.strip_prefix('#') else {
        return false;
    };
    matches!(hex.len(), 3 | 4 | 6 | 8) && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_valid_color_literal(s: &str) -> bool {
    let t = s.trim();
    if is_valid_hex_color(t) {
        return true;
    }
    let lower = t.to_ascii_lowercase();
    (lower.starts_with("rgb(") || lower.starts_with("rgba(")) && lower.ends_with(')')
}

fn validate_clip_word_anchor_semantics_in_memory(
    clip: &Clip,
    media_clips: &[&Clip],
    non_media_clips: &[&Clip],
    diags: &mut Vec<TimelineDiagnostic>,
) {
    let parsed_start = clip
        .anchor_start
        .as_deref()
        .and_then(|raw| WordAnchor::parse(raw).ok());
    let parsed_end = clip
        .anchor_end
        .as_deref()
        .and_then(|raw| WordAnchor::parse(raw).ok());

    if let (Some(a_start), Some(a_end)) = (&parsed_start, &parsed_end)
        && a_start.asset_id == a_end.asset_id
        && a_start.word_id == a_end.word_id
        && a_start.offset_sec > a_end.offset_sec + EPS
    {
        diags.push(TimelineDiagnostic {
            code: "FC2704".to_string(),
            severity: DiagnosticSeverity::Warning,
            message: format!(
                "FC2704: clip '{}' has inverted word anchor offsets on asset:{}#w:{} ({:+.3}s > {:+.3}s)",
                clip.id, a_start.asset_id, a_start.word_id, a_start.offset_sec, a_end.offset_sec
            ),
            target_id: Some(clip.id.clone()),
        });
    }

    for (is_start, anchor_opt) in [(true, &parsed_start), (false, &parsed_end)] {
        let Some(anchor) = anchor_opt else {
            continue;
        };
        if !anchor.offset_sec.is_finite() || anchor.offset_sec.abs() > 3600.0 {
            diags.push(TimelineDiagnostic {
                code: "FC2704".to_string(),
                severity: DiagnosticSeverity::Warning,
                message: format!(
                    "FC2704: clip '{}' has out-of-range word anchor offset ({}s)",
                    clip.id, anchor.offset_sec
                ),
                target_id: Some(clip.id.clone()),
            });
            continue;
        }

        let matching_media: Vec<&&Clip> = media_clips
            .iter()
            .filter(|c| clip_src_matches_asset(c, &anchor.asset_id))
            .collect();

        if matching_media.is_empty() {
            let matches_non_media = non_media_clips
                .iter()
                .any(|c| clip_src_matches_asset(c, &anchor.asset_id));
            if matches_non_media {
                diags.push(TimelineDiagnostic {
                    code: "FC2704".to_string(),
                    severity: DiagnosticSeverity::Warning,
                    message: format!(
                        "FC2704: clip '{}' word anchor '{}' targets a non-media clip (anchors resolve <video>/<audio> clips only)",
                        clip.id, anchor.asset_id
                    ),
                    target_id: Some(clip.id.clone()),
                });
            } else {
                diags.push(TimelineDiagnostic {
                    code: "FC2701".to_string(),
                    severity: DiagnosticSeverity::Warning,
                    message: format!(
                        "FC2701: clip '{}' word anchor references unknown or unreferenced asset '{}' (word '{}')",
                        clip.id, anchor.asset_id, anchor.word_id
                    ),
                    target_id: Some(clip.id.clone()),
                });
            }
            continue;
        }

        let active_media: Vec<&&Clip> = matching_media
            .iter()
            .copied()
            .filter(|c| !c.disabled)
            .collect();
        if active_media.is_empty() {
            diags.push(TimelineDiagnostic {
                code: "FC2702".to_string(),
                severity: DiagnosticSeverity::Warning,
                message: format!(
                    "FC2702: clip '{}' word anchor references asset '{}' whose timeline clips are all disabled/cut",
                    clip.id, anchor.asset_id
                ),
                target_id: Some(clip.id.clone()),
            });
            continue;
        }

        let min_start = active_media
            .iter()
            .map(|c| c.start)
            .fold(f64::INFINITY, f64::min);
        let max_end = active_media
            .iter()
            .map(|c| c.end())
            .fold(f64::NEG_INFINITY, f64::max);
        let clip_t = if is_start { clip.start } else { clip.end() };
        let allowed_lo = (min_start + anchor.offset_sec).max(0.0) - 0.05;
        let allowed_hi = (max_end + anchor.offset_sec).max(0.0) + 0.05;
        if clip_t < allowed_lo || clip_t > allowed_hi {
            diags.push(TimelineDiagnostic {
                code: "FC2703".to_string(),
                severity: DiagnosticSeverity::Warning,
                message: format!(
                    "FC2703: clip '{}' timestamp {:.3}s is out of sync with word anchor asset:{}#w:{} timeline range [{:.3}..{:.3}s]",
                    clip.id, clip_t, anchor.asset_id, anchor.word_id, min_start, max_end
                ),
                target_id: Some(clip.id.clone()),
            });
        }
    }
}

fn validate_workspace_transcript_anchors(
    doc: &TimelineDocument,
    project_root: &Path,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    #[derive(serde::Deserialize)]
    struct TranscriptWordEntry {
        #[serde(alias = "id")]
        word_id: String,
        #[serde(alias = "start")]
        start_sec: f64,
        #[serde(alias = "end")]
        end_sec: f64,
    }

    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum TranscriptFile {
        Wrapped { words: Vec<TranscriptWordEntry> },
        List(Vec<TranscriptWordEntry>),
    }

    type WordSpanMap = HashMap<String, (f64, f64)>;
    type TranscriptCache = HashMap<String, Option<WordSpanMap>>;

    let mut transcript_cache: TranscriptCache = HashMap::new();
    let load_transcript = |asset_id: &str, cache: &mut TranscriptCache| -> Option<WordSpanMap> {
        if let Some(entry) = cache.get(asset_id) {
            return entry.clone();
        }
        let candidates = [
            project_root
                .join(".viva/transcripts")
                .join(format!("{asset_id}.json")),
            project_root
                .join("source/transcripts")
                .join(format!("{asset_id}.json")),
            project_root
                .join("media")
                .join(format!("{asset_id}.transcript.json")),
        ];
        let mut loaded = None;
        for path in candidates {
            if let Ok(raw) = fs::read_to_string(&path)
                && let Ok(parsed) = serde_json::from_str::<TranscriptFile>(&raw)
            {
                let words = match parsed {
                    TranscriptFile::Wrapped { words } => words,
                    TranscriptFile::List(words) => words,
                };
                let map: HashMap<String, (f64, f64)> = words
                    .into_iter()
                    .map(|w| (w.word_id, (w.start_sec, w.end_sec)))
                    .collect();
                loaded = Some(map);
                break;
            }
        }
        cache.insert(asset_id.to_string(), loaded.clone());
        loaded
    };

    for track in &doc.tracks {
        for clip in &track.clips {
            for (is_start, raw_opt) in [
                (true, clip.anchor_start.as_deref()),
                (false, clip.anchor_end.as_deref()),
            ] {
                let Some(raw) = raw_opt else {
                    continue;
                };
                let Ok(anchor) = WordAnchor::parse(raw) else {
                    continue;
                };
                let Some(words_map) = load_transcript(&anchor.asset_id, &mut transcript_cache)
                else {
                    continue;
                };
                let Some(&(w_start, w_end)) = words_map.get(&anchor.word_id) else {
                    diags.push(TimelineDiagnostic {
                        code: "FC2701".to_string(),
                        severity: DiagnosticSeverity::Warning,
                        message: format!(
                            "FC2701: clip '{}' word anchor references missing word '{}' in transcript for '{}'",
                            clip.id, anchor.word_id, anchor.asset_id
                        ),
                        target_id: Some(clip.id.clone()),
                    });
                    continue;
                };

                // Locate an active media clip containing this word in source media coordinates.
                let mut resolved_tl: Option<f64> = None;
                for m_track in &doc.tracks {
                    for m_clip in &m_track.clips {
                        if m_clip.disabled || !clip_src_matches_asset(m_clip, &anchor.asset_id) {
                            continue;
                        }
                        let (ClipKind::Video { media_start, .. }
                        | ClipKind::Audio { media_start, .. }) = &m_clip.kind
                        else {
                            continue;
                        };
                        let consumed = if let Some(ref sc) = m_clip.speed_curve {
                            sc.consumed_source_duration(m_clip.duration)
                        } else {
                            let rate = m_clip
                                .playback_rate
                                .filter(|r| r.is_finite() && *r > EPS)
                                .unwrap_or(1.0);
                            m_clip.duration * rate
                        };
                        let m0 = *media_start;
                        let m1 = m0 + consumed;
                        let target_m = if is_start { w_start } else { w_end };
                        if target_m >= m0 - 1e-3 && target_m <= m1 + 1e-3 {
                            let local_t = if let Some(ref sc) = m_clip.speed_curve {
                                let off = (target_m - m0).max(0.0);
                                if sc.reverse {
                                    sc.local_time_for_source_offset(
                                        (consumed - off).max(0.0),
                                        m_clip.duration,
                                    )
                                } else {
                                    sc.local_time_for_source_offset(off, m_clip.duration)
                                }
                            } else {
                                let rate = m_clip
                                    .playback_rate
                                    .filter(|r| r.is_finite() && *r > EPS)
                                    .unwrap_or(1.0);
                                (target_m - m0).max(0.0) / rate
                            };
                            resolved_tl =
                                Some((m_clip.start + local_t + anchor.offset_sec).max(0.0));
                            break;
                        }
                    }
                    if resolved_tl.is_some() {
                        break;
                    }
                }

                match resolved_tl {
                    None => {
                        diags.push(TimelineDiagnostic {
                            code: "FC2702".to_string(),
                            severity: DiagnosticSeverity::Warning,
                            message: format!(
                                "FC2702: clip '{}' word anchor '{}' ({:.3}..{:.3}s) is no longer present on the timeline",
                                clip.id, raw, w_start, w_end
                            ),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                    Some(expected_t) => {
                        let actual_t = if is_start { clip.start } else { clip.end() };
                        if (actual_t - expected_t).abs() > 0.05 {
                            diags.push(TimelineDiagnostic {
                                code: "FC2703".to_string(),
                                severity: DiagnosticSeverity::Warning,
                                message: format!(
                                    "FC2703: clip '{}' {} ({:.3}s) is out of sync with word anchor '{}' (expected {:.3}s)",
                                    clip.id,
                                    if is_start { "start" } else { "end" },
                                    actual_t,
                                    raw,
                                    expected_t
                                ),
                                target_id: Some(clip.id.clone()),
                            });
                        }
                    }
                }
            }
        }
    }
}

fn validate_raw_manifest_media_fc2030(
    media_val: &Value,
    backend: ComponentBackend,
    clip_id: &str,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    let Some(arr) = media_val.as_array() else {
        diags.push(TimelineDiagnostic {
            code: "FC2030".to_string(),
            severity: DiagnosticSeverity::Error,
            message: format!(
                "FC2030: component manifest 'media' for clip '{clip_id}' must be a JSON array"
            ),
            target_id: Some(clip_id.to_string()),
        });
        return;
    };

    for (idx, item) in arr.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            diags.push(TimelineDiagnostic {
                code: "FC2030".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2030: component manifest media[{idx}] for clip '{clip_id}' must be a JSON object"
                ),
                target_id: Some(clip_id.to_string()),
            });
            continue;
        };

        if let Some(el_val) = obj.get("element") {
            let is_valid_sel = el_val.as_str().is_some_and(|s| !s.trim().is_empty());
            if !is_valid_sel {
                diags.push(TimelineDiagnostic {
                    code: "FC2030".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2030: component manifest media[{idx}] 'element' selector must be a non-empty string"
                    ),
                    target_id: Some(clip_id.to_string()),
                });
            }
            if backend == ComponentBackend::Remotion {
                diags.push(TimelineDiagnostic {
                    code: "FC2033".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2033: Remotion component manifest media[{idx}] must not specify an 'element' selector"
                    ),
                    target_id: Some(clip_id.to_string()),
                });
            }
        }

        for num_field in ["start", "duration", "volume"] {
            if let Some(v) = obj.get(num_field) {
                let ok = v.as_f64().is_some_and(|n| {
                    n.is_finite() && n >= 0.0 && (num_field != "duration" || n > 0.0)
                });
                if !ok {
                    diags.push(TimelineDiagnostic {
                        code: "FC2030".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC2030: component manifest media[{idx}] has invalid '{num_field}' value"
                        ),
                        target_id: Some(clip_id.to_string()),
                    });
                }
            }
        }
    }
}

fn check_undeclared_unmuted_media_fc2034(
    comp_html: &str,
    manifest: Option<&ComponentManifest>,
    clip_id: &str,
    composition_src: &str,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    let mut declared_srcs: HashSet<String> = HashSet::new();
    let mut declared_ids: HashSet<String> = HashSet::new();
    if let Some(m) = manifest {
        for slot in &m.media {
            if !slot.id.trim().is_empty() {
                declared_ids.insert(slot.id.trim().to_string());
            }
            if let Some(ref s) = slot.src {
                declared_srcs.insert(overrides_and_manifests::normalize_rel_path(s));
            }
        }
    }

    let mut idx = 0;
    while let Some(lt_rel) = comp_html[idx..].find('<') {
        let lt = idx + lt_rel;
        let Some(tag_len) = find_tag_close(&comp_html[lt..]) else {
            break;
        };
        let raw_tag = &comp_html[lt..lt + tag_len + 1];
        idx = lt + tag_len + 1;
        if raw_tag.starts_with("</") || raw_tag.starts_with("<!--") {
            continue;
        }
        let tag_name = raw_tag[1..]
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches(['>', '/'])
            .to_ascii_lowercase();
        if !matches!(tag_name.as_str(), "audio" | "video") {
            continue;
        }
        let attrs = parse_attrs(raw_tag);
        if attrs.contains_key("muted") {
            continue;
        }
        let id_declared = attrs
            .get("id")
            .is_some_and(|id| declared_ids.contains(id.trim()));
        let src_declared = attrs.get("src").is_some_and(|src| {
            declared_srcs.contains(&overrides_and_manifests::normalize_rel_path(src))
        });
        if !id_declared && !src_declared {
            diags.push(TimelineDiagnostic {
                code: "FC2034".to_string(),
                severity: DiagnosticSeverity::Warning,
                message: format!(
                    "FC2034: unmuted <{tag_name}> inside web component '{composition_src}' is not declared in manifest.json media and will not export audio"
                ),
                target_id: Some(clip_id.to_string()),
            });
        }
    }
}

fn validate_custom_effect_manifests(source_dir: &Path, diags: &mut Vec<TimelineDiagnostic>) {
    for (folder, expected_kind) in [("effects", "effect"), ("transitions", "transition")] {
        let base_dir = source_dir.join(folder);
        let Ok(entries) = fs::read_dir(&base_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let dir_path = entry.path();
            if !dir_path.is_dir() {
                continue;
            }
            let folder_name = entry.file_name().to_string_lossy().to_string();
            let manifest_path = dir_path.join("manifest.json");
            if !manifest_path.is_file() {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&manifest_path) else {
                diags.push(TimelineDiagnostic {
                    code: "FC2302".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2302: failed to read custom {expected_kind} manifest '{}'",
                        manifest_path.display()
                    ),
                    target_id: Some(folder_name),
                });
                continue;
            };
            let parsed = match serde_json::from_str::<Value>(&raw) {
                Ok(Value::Object(obj)) => obj,
                _ => {
                    diags.push(TimelineDiagnostic {
                        code: "FC2302".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC2302: custom {expected_kind} manifest '{}' must be a valid JSON object",
                            manifest_path.display()
                        ),
                        target_id: Some(folder_name),
                    });
                    continue;
                }
            };

            let kind_ok = parsed
                .get("kind")
                .and_then(Value::as_str)
                .is_some_and(|k| k == expected_kind);
            if !kind_ok {
                diags.push(TimelineDiagnostic {
                    code: "FC2302".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2302: custom {expected_kind} manifest '{folder_name}' must declare kind=\"{expected_kind}\""
                    ),
                    target_id: Some(folder_name.clone()),
                });
            }

            let name_ok = parsed.get("name").and_then(Value::as_str).is_some_and(|n| {
                n == folder_name
                    && !n.is_empty()
                    && n.bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
            });
            if !name_ok {
                diags.push(TimelineDiagnostic {
                    code: "FC2302".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2302: custom {expected_kind} manifest '{folder_name}' must declare lowercase [a-z0-9-] name matching its directory"
                    ),
                    target_id: Some(folder_name.clone()),
                });
            }

            let ver_ok = parsed
                .get("version")
                .and_then(Value::as_u64)
                .is_some_and(|v| v >= 1);
            if !ver_ok {
                diags.push(TimelineDiagnostic {
                    code: "FC2302".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2302: custom {expected_kind} manifest '{folder_name}' must declare integer version >= 1"
                    ),
                    target_id: Some(folder_name.clone()),
                });
            }

            if let Some(needs) = parsed.get("needs").and_then(Value::as_str)
                && !matches!(needs, "css" | "pixels")
            {
                diags.push(TimelineDiagnostic {
                    code: "FC2302".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2302: custom {expected_kind} manifest '{folder_name}' has invalid needs='{needs}' (expected \"css\" or \"pixels\")"
                    ),
                    target_id: Some(folder_name.clone()),
                });
            }

            if let Some(audio) = parsed.get("audio").and_then(Value::as_str)
                && !matches!(audio, "none" | "crossfade")
            {
                diags.push(TimelineDiagnostic {
                    code: "FC2302".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "FC2302: custom {expected_kind} manifest '{folder_name}' has invalid audio='{audio}'"
                    ),
                    target_id: Some(folder_name.clone()),
                });
            }

            if let Some(params_val) = parsed.get("params") {
                if let Some(params_obj) = params_val.as_object() {
                    for (p_name, p_spec) in params_obj {
                        let Some(spec_obj) = p_spec.as_object() else {
                            diags.push(TimelineDiagnostic {
                                code: "FC2302".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC2302: custom {expected_kind} '{folder_name}' param '{p_name}' spec must be an object"
                                ),
                                target_id: Some(folder_name.clone()),
                            });
                            continue;
                        };
                        let p_type = spec_obj.get("type").and_then(Value::as_str).unwrap_or("");
                        if !matches!(p_type, "number" | "string" | "enum" | "boolean" | "color") {
                            diags.push(TimelineDiagnostic {
                                code: "FC2302".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC2302: custom {expected_kind} '{folder_name}' param '{p_name}' has unsupported type '{p_type}'"
                                ),
                                target_id: Some(folder_name.clone()),
                            });
                        }
                        if let (Some(min), Some(max)) = (
                            spec_obj.get("min").and_then(Value::as_f64),
                            spec_obj.get("max").and_then(Value::as_f64),
                        ) && min > max
                        {
                            diags.push(TimelineDiagnostic {
                                code: "FC2302".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC2302: custom {expected_kind} '{folder_name}' param '{p_name}' has min ({min}) > max ({max})"
                                ),
                                target_id: Some(folder_name.clone()),
                            });
                        }
                    }
                } else {
                    diags.push(TimelineDiagnostic {
                        code: "FC2302".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!(
                            "FC2302: custom {expected_kind} '{folder_name}' params must be a JSON object"
                        ),
                        target_id: Some(folder_name.clone()),
                    });
                }
            }
        }
    }
}

fn html_contains_meta_name(html: &str, target_name: &str) -> bool {
    let mut idx = 0;
    while let Some(lt_rel) = html[idx..].find('<') {
        let lt = idx + lt_rel;
        let Some(tag_len) = find_tag_close(&html[lt..]) else {
            break;
        };
        let raw_tag = &html[lt..lt + tag_len + 1];
        idx = lt + tag_len + 1;
        let tag_name = raw_tag[1..]
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches(['>', '/'])
            .to_ascii_lowercase();
        if tag_name == "meta" {
            let attrs = parse_attrs(raw_tag);
            if attrs
                .get("name")
                .is_some_and(|n| n.eq_ignore_ascii_case(target_name))
            {
                return true;
            }
        }
    }
    false
}

fn collect_component_source_files(root: &Path, dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            // Per Flova spec, `<component>/generator/` is excluded from static FC2032/FC2041/FC3020 scanning.
            if path
                .strip_prefix(root)
                .ok()
                .and_then(|rel| rel.components().next())
                .is_some_and(|c| c.as_os_str() == "generator")
            {
                continue;
            }
            collect_component_source_files(root, &path, out);
        } else if let Some(ext) = path.extension().and_then(|s| s.to_str())
            && matches!(
                ext.to_ascii_lowercase().as_str(),
                "html" | "htm" | "js" | "mjs" | "cjs" | "css"
            )
        {
            out.push(path);
        }
    }
}

fn extract_project_literals(content: &str) -> Vec<String> {
    let mut refs = Vec::new();
    for prefix in ["@project/", "@external/"] {
        let mut cursor = 0;
        while let Some(pos_rel) = content[cursor..].find(prefix) {
            let start = cursor + pos_rel;
            let rest = &content[start..];
            let end_rel = rest
                .find(|c: char| {
                    c.is_whitespace() || matches!(c, '"' | '\'' | '`' | ')' | '>' | '<' | ',' | ';')
                })
                .unwrap_or(rest.len());
            let candidate = &rest[..end_rel];
            if !candidate.contains("${") && candidate.len() > prefix.len() {
                refs.push(candidate.to_string());
            }
            cursor = start + end_rel.max(prefix.len());
        }
    }
    refs
}

fn extract_local_asset_refs(content: &str) -> Vec<String> {
    let mut refs = Vec::new();

    // 1. HTML src="..." / href="..." attributes on <img>, <script>, <link>, <source>
    let mut idx = 0;
    while let Some(lt_rel) = content[idx..].find('<') {
        let lt = idx + lt_rel;
        if content[lt..].starts_with("<!--") {
            if let Some(end_c) = content[lt + 4..].find("-->") {
                idx = lt + 4 + end_c + 3;
                continue;
            }
            break;
        }
        let Some(tag_len) = find_tag_close(&content[lt..]) else {
            break;
        };
        let raw_tag = &content[lt..lt + tag_len + 1];
        idx = lt + tag_len + 1;
        if raw_tag.starts_with("</") {
            continue;
        }
        let tag_name = raw_tag[1..]
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches(['>', '/'])
            .to_ascii_lowercase();
        if !matches!(tag_name.as_str(), "img" | "script" | "link" | "source") {
            continue;
        }
        let attrs = parse_attrs(raw_tag);
        for key in ["src", "href"] {
            if let Some(val) = attrs.get(key)
                && is_local_component_asset_ref(val)
            {
                refs.push(val.trim().to_string());
            }
        }
    }

    // 2. CSS url(...)
    let lower = content.to_ascii_lowercase();
    let mut cursor = 0;
    while let Some(u_rel) = lower[cursor..].find("url(") {
        let start = cursor + u_rel + 4;
        let Some(close_rel) = content[start..].find(')') else {
            break;
        };
        let inner = content[start..start + close_rel]
            .trim()
            .trim_matches(['"', '\'']);
        if is_local_component_asset_ref(inner) {
            refs.push(inner.to_string());
        }
        cursor = start + close_rel + 1;
    }

    refs
}

fn is_local_component_asset_ref(raw: &str) -> bool {
    let s = raw.trim();
    if s.is_empty()
        || s.starts_with("http://")
        || s.starts_with("https://")
        || s.starts_with("data:")
        || s.starts_with("blob:")
        || s.starts_with("javascript:")
        || s.starts_with('#')
        || s.starts_with("@project/")
        || s.starts_with("@external/")
    {
        return false;
    }
    overrides_and_manifests::is_safe_relative_path(s)
}

fn normalize_comp_key(comp_src: &str) -> String {
    let norm = overrides_and_manifests::normalize_rel_path(comp_src);
    norm.strip_prefix("source/").unwrap_or(&norm).to_string()
}

#[derive(Default)]
struct WorkspaceMediaMapIndex {
    durations: HashMap<String, f64>,
    registered_paths: HashMap<String, Option<PathBuf>>,
}

fn resolve_external_disk_path(src: &str) -> Option<PathBuf> {
    let ext = src.strip_prefix("@external/")?;
    let clean = ext.trim_start_matches('/');
    if clean.is_empty() {
        return None;
    }
    Some(PathBuf::from(format!("/{clean}")))
}

fn resolve_registered_media_disk_path(project_root: &Path, media_path: &str) -> Option<PathBuf> {
    if let Some(rel) = media_path.strip_prefix("@project/") {
        let norm_rel = overrides_and_manifests::normalize_rel_path(rel.trim_start_matches('/'));
        if overrides_and_manifests::is_safe_relative_path(&norm_rel) {
            return Some(project_root.join(&norm_rel));
        }
        return None;
    }
    if media_path.starts_with("@external/") {
        return resolve_external_disk_path(media_path);
    }
    None
}

fn load_workspace_media_map_index(project_root: &Path) -> WorkspaceMediaMapIndex {
    let mut index = WorkspaceMediaMapIndex::default();
    let map_path = project_root.join(".viva/media-map.json");
    let Ok(raw) = fs::read_to_string(&map_path) else {
        return index;
    };
    let Ok(root) = serde_json::from_str::<Value>(&raw) else {
        return index;
    };
    let Some(assets) = root.get("assets") else {
        return index;
    };

    let mut ingest_entry = |map_key: Option<&str>, entry: &Value| {
        let Some(obj) = entry.as_object() else {
            return;
        };
        let entry_asset_id = obj
            .get("asset_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let map_key_clean = map_key.map(str::trim).filter(|s| !s.is_empty());
        let media_path = obj
            .get("media_path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let duration_sec = obj
            .get("duration_sec")
            .and_then(Value::as_f64)
            .filter(|d| d.is_finite() && *d > 0.0);

        if let Some(dur) = duration_sec {
            if let Some(mp) = media_path {
                index.durations.insert(mp.to_string(), dur);
                if let Some(rel) = mp.strip_prefix("@project/") {
                    let norm_rel =
                        overrides_and_manifests::normalize_rel_path(rel.trim_start_matches('/'));
                    if !norm_rel.is_empty() {
                        index.durations.insert(norm_rel, dur);
                    }
                }
            }
            if let Some(id) = entry_asset_id {
                index.durations.insert(format!("asset:{id}"), dur);
            }
            if let Some(key) = map_key_clean
                && Some(key) != entry_asset_id
            {
                index.durations.insert(format!("asset:{key}"), dur);
            }
        }

        if let Some(mp) = media_path
            && (mp.starts_with("@project/") || mp.starts_with("@external/"))
        {
            let resolved = resolve_registered_media_disk_path(project_root, mp);
            index
                .registered_paths
                .insert(mp.to_string(), resolved.clone());
            if let Some(rel) = mp.strip_prefix("@project/") {
                let norm_rel =
                    overrides_and_manifests::normalize_rel_path(rel.trim_start_matches('/'));
                if !norm_rel.is_empty() {
                    index.registered_paths.insert(norm_rel, resolved.clone());
                }
            }
            if let Some(id) = entry_asset_id {
                index
                    .registered_paths
                    .insert(format!("asset:{id}"), resolved.clone());
            }
            if let Some(key) = map_key_clean
                && Some(key) != entry_asset_id
            {
                index
                    .registered_paths
                    .insert(format!("asset:{key}"), resolved);
            }
        }
    };

    match assets {
        Value::Object(map) => {
            for (k, v) in map {
                ingest_entry(Some(k.as_str()), v);
            }
        }
        Value::Array(arr) => {
            for v in arr {
                ingest_entry(None, v);
            }
        }
        _ => {}
    }

    index
}

fn lookup_registered_disk_path<'a>(
    registered_paths: &'a HashMap<String, Option<PathBuf>>,
    src: &str,
) -> Option<&'a Option<PathBuf>> {
    if let Some(entry) = registered_paths.get(src) {
        return Some(entry);
    }
    if let Some(rel) = src.strip_prefix("@project/") {
        let norm_rel = overrides_and_manifests::normalize_rel_path(rel.trim_start_matches('/'));
        if let Some(entry) = registered_paths.get(&norm_rel) {
            return Some(entry);
        }
    }
    None
}

fn check_clip_media_exists_fc2001(
    clip_id: &str,
    src: &str,
    is_image: bool,
    project_root: &Path,
    source_dir: &Path,
    media_map: &WorkspaceMediaMapIndex,
    diags: &mut Vec<TimelineDiagnostic>,
) {
    let trimmed = src.trim();
    if trimmed.is_empty() || trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return;
    }

    let label = if is_image { "image clip" } else { "clip" };

    // 1. Registered media paths from `.viva/media-map.json` (`@project/<rel>`, `@external/<path>`,
    //    or `asset:<asset_id>`) must exist on disk.
    if (trimmed.starts_with("@project/")
        || trimmed.starts_with("@external/")
        || trimmed.starts_with("asset:"))
        && let Some(resolved_opt) =
            lookup_registered_disk_path(&media_map.registered_paths, trimmed)
    {
        if !resolved_opt.as_ref().is_some_and(|p| p.is_file()) {
            diags.push(TimelineDiagnostic {
                code: "FC2001".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2001: {label} '{clip_id}' references registered media '{src}' whose backing file does not exist on disk"
                ),
                target_id: Some(clip_id.to_string()),
            });
        }
        return;
    }

    // 2. Any `@external/<path>` reference must point to an existing backing file on disk.
    if trimmed.starts_with("@external/") {
        if !resolve_external_disk_path(trimmed).is_some_and(|p| p.is_file()) {
            diags.push(TimelineDiagnostic {
                code: "FC2001".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "FC2001: {label} '{clip_id}' references missing external media file '{src}'"
                ),
                target_id: Some(clip_id.to_string()),
            });
        }
        return;
    }

    // 3. Unregistered synthetic `@project/...` placeholders and `asset:...` URIs are allowed so
    //    fresh `TimelineDocument::default_demo` workspaces remain error-free.
    if trimmed.starts_with("@project/") || trimmed.starts_with("asset:") {
        return;
    }

    // 4. Explicit source-relative / workspace-relative media paths.
    if overrides_and_manifests::is_safe_relative_path(trimmed) {
        let p_src = source_dir.join(trimmed);
        let p_root = project_root.join(trimmed);
        if !p_src.is_file() && !p_root.is_file() {
            let noun = if is_image { "file" } else { "media file" };
            diags.push(TimelineDiagnostic {
                code: "FC2001".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!("FC2001: {label} '{clip_id}' references missing {noun} '{src}'"),
                target_id: Some(clip_id.to_string()),
            });
        }
    }
}

fn lookup_asset_duration(asset_durations: &HashMap<String, f64>, src: &str) -> Option<f64> {
    if let Some(&d) = asset_durations.get(src) {
        return Some(d);
    }
    let norm_src = overrides_and_manifests::normalize_rel_path(src);
    if let Some(&d) = asset_durations.get(&norm_src) {
        return Some(d);
    }
    if !src.starts_with("@project/")
        && !src.starts_with("@external/")
        && !src.starts_with("asset:")
        && let Some(&d) = asset_durations.get(&format!("@project/{norm_src}"))
    {
        return Some(d);
    }
    if let Some(stripped) = norm_src.strip_prefix("@project/")
        && let Some(&d) = asset_durations.get(stripped)
    {
        return Some(d);
    }
    let path = Path::new(norm_src.strip_prefix("@project/").unwrap_or(&norm_src));
    if let Some(fname) = path.file_name().and_then(|s| s.to_str())
        && let Some(&d) = asset_durations.get(fname)
    {
        return Some(d);
    }
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str())
        && let Some(&d) = asset_durations.get(stem)
    {
        return Some(d);
    }
    None
}

fn clip_src_matches_asset(clip: &Clip, asset_id: &str) -> bool {
    let src = match &clip.kind {
        ClipKind::Video { src, .. } | ClipKind::Audio { src, .. } | ClipKind::Image { src } => {
            src.as_str()
        }
        ClipKind::Component {
            composition_src, ..
        } => composition_src.as_str(),
    };
    asset_ref_matches(src, asset_id)
}

fn asset_ref_matches(src: &str, asset_id: &str) -> bool {
    if src == asset_id {
        return true;
    }
    if src.strip_prefix("asset:") == Some(asset_id) {
        return true;
    }
    let norm_src = src.strip_prefix("@project/").unwrap_or(src);
    let norm_asset = asset_id.strip_prefix("@project/").unwrap_or(asset_id);
    if norm_src == norm_asset {
        return true;
    }
    let path = Path::new(norm_src);
    if path.file_name().and_then(|s| s.to_str()) == Some(norm_asset) {
        return true;
    }
    if path.file_stem().and_then(|s| s.to_str()) == Some(norm_asset) {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        EffectInstance, ProjectWorkspace, SpeedCurve, SpeedKey, Track, TransitionItem,
        VolumeEnvelope, VolumePoint,
    };
    use std::collections::BTreeMap;

    fn unique_diag_dir(prefix: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("viva-diag-{prefix}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn base_clip(id: &str, start: f64, duration: f64, kind: ClipKind) -> Clip {
        Clip {
            id: id.into(),
            label: None,
            start,
            duration,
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
        }
    }

    #[test]
    fn test_all_supported_fc_codes_covers_all_51_flova_codes() {
        const FLOVA_51: &[&str] = &[
            "FC1008", "FC1009", "FC1108", "FC1118", "FC1120", "FC1121", "FC1122", "FC1125",
            "FC1126", "FC1127", "FC1202", "FC1302", "FC1601", "FC1602", "FC1701", "FC1801",
            "FC1805", "FC1807", "FC2001", "FC2003", "FC2008", "FC2009", "FC2010", "FC2016",
            "FC2017", "FC2030", "FC2032", "FC2033", "FC2034", "FC2035", "FC2036", "FC2037",
            "FC2038", "FC2039", "FC2040", "FC2041", "FC2301", "FC2302", "FC2304", "FC2305",
            "FC2312", "FC2313", "FC2401", "FC2701", "FC2702", "FC2703", "FC2704", "FC3005",
            "FC3006", "FC3020", "FC7159",
        ];
        assert_eq!(FLOVA_51.len(), 51);
        assert!(ALL_SUPPORTED_FC_CODES.len() >= 55);

        let supported: HashSet<&str> = ALL_SUPPORTED_FC_CODES.iter().copied().collect();
        assert_eq!(
            supported.len(),
            ALL_SUPPORTED_FC_CODES.len(),
            "ALL_SUPPORTED_FC_CODES must not contain duplicates"
        );
        for code in FLOVA_51 {
            assert!(
                supported.contains(code),
                "Missing Flova diagnostic code {code} in ALL_SUPPORTED_FC_CODES"
            );
        }
    }

    #[test]
    fn test_raw_html_diagnostics_fc1009_fc1118_fc1120_fc1121_fc1122_fc1126_fc2039_fc2040() {
        let html = r##"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="fc-format-version" content="2">
  <meta name="fc-fps" content="30">
  <meta name="fc-output-color" content="bogus-space">
  <meta name="fc-output-color" content="srgb-to-bt709">
  <style>
    section { animation: fadeIn 1s linear; }
    .clip { transition: opacity 0.5s ease; }
  </style>
</head>
<body>
  <main id="film" data-composition-id="main" data-width="1920" data-height="1080" data-start="0" data-duration="10" data-fc-mystery="1">
    <section id="captions" data-fc-track-name="Captions" data-fc-caption-style='{"version":2,"extra":true,"styles":{"components/legacy-cap/index.html":{"color":"#fff"}}}'>
      <div id="cap-1" data-composition-src="components/flova-caption/index.html" data-fc-backend="web" data-start="0" data-duration="2" data-fc-volume-envelope='{"version":2,"points":[{"t":0,"gain":1}],"bogus":1}'>
        <img id="nested-img" src="@project/media/a.png" data-start="0" data-duration="1" />
      </div>
    </section>
  </main>
</body>
</html>"##;

        let diags = validate_raw_timeline_html(html);
        let codes: HashSet<&str> = diags.iter().map(|d| d.code.as_str()).collect();
        for expected in [
            "FC1009", "FC1118", "FC1120", "FC1121", "FC1122", "FC1126", "FC1602", "FC2039",
            "FC2040",
        ] {
            assert!(
                codes.contains(expected),
                "Expected {expected} from raw HTML diagnostics, got: {diags:?}"
            );
        }

        // Valid single `<meta name="fc-output-color" content="srgb-to-bt709">` produces 0 FC1009 errors.
        let clean_html = r##"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="fc-format-version" content="2">
  <meta name="fc-fps" content="30">
  <meta name="fc-output-color" content="srgb-to-bt709">
</head>
<body>
  <main id="film" data-composition-id="main" data-width="1920" data-height="1080" data-start="0" data-duration="5">
    <section id="captions" data-fc-caption-style='{"version":1,"styles":{"components/flova-caption/index.html":{"color":"#FFD400"}}}'>
      <div id="cap-1" data-composition-src="components/flova-caption/index.html" data-fc-backend="web" data-start="0" data-duration="2"></div>
    </section>
  </main>
</body>
</html>"##;
        let clean_diags = validate_raw_timeline_html(clean_html);
        assert!(
            clean_diags.is_empty(),
            "Expected valid raw HTML to emit 0 diagnostics, got: {clean_diags:?}"
        );
    }

    #[test]
    fn test_document_diagnostics_adr095_speed_volume_transitions_solvers_anchors_and_colorama() {
        let mut doc = TimelineDocument {
            id: "diag-doc".into(),
            composition_id: "main".into(),
            title: "Diag Suite".into(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 12.0,
            main_magnet_track_id: None,
            transitions: vec![
                // Legacy unversioned transition -> FC1202; self-transition -> FC2305
                TransitionItem {
                    id: "tr-bad-legacy".into(),
                    from: "vid-1".into(),
                    to: "vid-1".into(),
                    transition_type: "dissolve".into(),
                    start: 1.0,
                    duration: 0.5,
                    params: BTreeMap::new(),
                    audio: "invalid-audio".into(),
                },
                // Pixel transition targeting audio clip + CSS effect -> FC2305
                TransitionItem {
                    id: "tr-bad-pixel".into(),
                    from: "vid-1".into(),
                    to: "aud-1".into(),
                    transition_type: "builtin.jaws-transition@1".into(),
                    start: 3.5,
                    duration: 0.5,
                    params: BTreeMap::new(),
                    audio: "none".into(),
                },
            ],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "captions".into(),
                    name: "Captions".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![
                        // ADR-095: `color` in BOTH param and style -> FC2037 (Error);
                        // `font-size` ONLY in style -> FC2038 (Warning);
                        // inverted anchor on same word -> FC2704 (Warning); unknown asset -> FC2701 (Warning)
                        {
                            let mut c = base_clip(
                                "cap-adr095",
                                0.0,
                                2.0,
                                ClipKind::Component {
                                    composition_src: "components/flova-caption/index.html".into(),
                                    backend: ComponentBackend::Web,
                                    playback_start: 0.0,
                                    variables: BTreeMap::from([
                                        ("text".into(), serde_json::json!("Hello")),
                                        ("color".into(), serde_json::json!("#FFFFFF")),
                                        (
                                            "style".into(),
                                            serde_json::json!({
                                                "color": "#FF0000",
                                                "font-size": "48px",
                                                "text-shadow": "0 2px 4px #000"
                                            }),
                                        ),
                                    ]),
                                },
                            );
                            c.anchor_start = Some("asset:missing-src#w:w1@+0.5".into());
                            c.anchor_end = Some("asset:missing-src#w:w1@+0.1".into());
                            c
                        },
                        // Out-of-sync anchor against vid-1 -> FC2703; disabled clip anchor -> FC2702
                        {
                            let mut c = base_clip(
                                "cap-drift",
                                9.0,
                                1.0,
                                ClipKind::Component {
                                    composition_src: "components/viva-caption/index.html".into(),
                                    backend: ComponentBackend::Native,
                                    playback_start: 0.0,
                                    variables: BTreeMap::from([(
                                        "text".into(),
                                        serde_json::json!("Drift"),
                                    )]),
                                },
                            );
                            c.anchor_start = Some("asset:main-shot#w:w2".into());
                            c.anchor_end = Some("asset:cut-shot#w:w3".into());
                            c
                        },
                    ],
                },
                Track {
                    id: "video-1".into(),
                    name: "V1".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![
                        {
                            let mut c = base_clip(
                                "vid-1",
                                0.0,
                                4.0,
                                ClipKind::Video {
                                    src: "@project/media/main-shot.mp4".into(),
                                    media_start: 0.0,
                                    muted: false,
                                },
                            );
                            c.style = Some("transition: opacity 0.2s linear".into()); // FC1121
                            c.volume_envelope = Some(VolumeEnvelope {
                                version: 2, // FC1602
                                points: vec![
                                    VolumePoint { t: 0.0, gain: 5.5 }, // FC1601 gain > 4
                                    VolumePoint { t: 5.0, gain: 1.0 }, // FC1601 t > duration
                                ],
                            });
                            c.speed_curve = Some(SpeedCurve {
                                version: 1,
                                reverse: false,
                                keys: vec![
                                    SpeedKey {
                                        t: 2.0,
                                        rate: 1.5,
                                        ease: "linear".into(),
                                    },
                                    SpeedKey {
                                        t: 1.0,                 // FC1801 non-increasing
                                        rate: 0.0,              // FC1801 non-positive
                                        ease: "elastic".into(), // FC1801 unsupported ease
                                    },
                                ],
                            });
                            c.effects = vec![
                                // Legacy unversioned effect -> FC1302
                                EffectInstance {
                                    id: "fx-legacy".into(),
                                    effect_type: "glow".into(),
                                    enabled: true,
                                    params: BTreeMap::new(),
                                },
                                // CSS effect (triggers FC2305 with pixel transition)
                                EffectInstance {
                                    id: "fx-css".into(),
                                    effect_type: "builtin.css-blur@1".into(),
                                    enabled: true,
                                    params: BTreeMap::new(),
                                },
                                // Geometric distortion BEFORE warp-stabilizer -> FC2313
                                EffectInstance {
                                    id: "fx-twirl".into(),
                                    effect_type: "builtin.twirl@1".into(),
                                    enabled: true,
                                    params: BTreeMap::new(),
                                },
                                // Stale warp-stabilizer solve -> FC2313
                                EffectInstance {
                                    id: "fx-stab".into(),
                                    effect_type: "builtin.warp-stabilizer@1".into(),
                                    enabled: true,
                                    params: BTreeMap::from([(
                                        "solution".into(),
                                        serde_json::json!({
                                            "asset": "@project/media/other-clip.mp4",
                                            "samples": [1, 2]
                                        }),
                                    )]),
                                },
                                // Stale camera-tracker solve -> FC2312
                                EffectInstance {
                                    id: "fx-cam".into(),
                                    effect_type: "builtin.camera-tracker@1".into(),
                                    enabled: true,
                                    params: BTreeMap::from([(
                                        "solution".into(),
                                        serde_json::json!({ "stale": true }),
                                    )]),
                                },
                                // Malformed Colorama customCycle hex color -> FC7159
                                EffectInstance {
                                    id: "fx-colorama".into(),
                                    effect_type: "builtin.colorama@1".into(),
                                    enabled: true,
                                    params: BTreeMap::from([
                                        ("palette".into(), serde_json::json!("customCycle")),
                                        ("colorA".into(), serde_json::json!("#182640")),
                                        ("colorB".into(), serde_json::json!("#ZZZZZZ")),
                                    ]),
                                },
                            ];
                            c
                        },
                        {
                            let mut disabled_vid = base_clip(
                                "vid-disabled",
                                4.5,
                                2.0,
                                ClipKind::Video {
                                    src: "@project/media/cut-shot.mp4".into(),
                                    media_start: 0.0,
                                    muted: true,
                                },
                            );
                            disabled_vid.disabled = true;
                            disabled_vid
                        },
                    ],
                },
                Track {
                    id: "audio-1".into(),
                    name: "A1".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![{
                        let mut a = base_clip(
                            "aud-1",
                            0.0,
                            5.0,
                            ClipKind::Audio {
                                src: "@project/media/bgm.wav".into(),
                                media_start: 0.0,
                            },
                        );
                        // Pixel effect on audio clip -> FC2305
                        a.effects.push(EffectInstance {
                            id: "fx-glow-on-audio".into(),
                            effect_type: "builtin.glow@1".into(),
                            enabled: true,
                            params: BTreeMap::new(),
                        });
                        a
                    }],
                },
            ],
        };

        // Add 5 overlapping Web component clips with pixel effects -> FC3005 (>4 simultaneous layers)
        for i in 0..5 {
            let mut web_clip = base_clip(
                &format!("web-px-{i}"),
                0.0,
                2.0,
                ClipKind::Component {
                    composition_src: format!("components/layer-{i}/index.html"),
                    backend: ComponentBackend::Web,
                    playback_start: 0.0,
                    variables: BTreeMap::new(),
                },
            );
            web_clip.effects.push(EffectInstance {
                id: format!("fx-px-{i}"),
                effect_type: "builtin.glow@1".into(),
                enabled: true,
                params: BTreeMap::new(),
            });
            doc.tracks.push(Track {
                id: format!("overlay-{i}"),
                name: format!("Overlay {i}"),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![web_clip],
            });
        }

        let diags = doc.validate(|_| true);
        let codes: HashSet<&str> = diags.iter().map(|d| d.code.as_str()).collect();
        for expected in [
            "FC1121", "FC1202", "FC1302", "FC1601", "FC1602", "FC1801", "FC2037", "FC2038",
            "FC2305", "FC2312", "FC2313", "FC2701", "FC2702", "FC2703", "FC2704", "FC3005",
            "FC7159",
        ] {
            assert!(
                codes.contains(expected),
                "Expected {expected} in validate() diagnostics, got: {codes:?}"
            );
        }

        // Verify FC2037 is Error and FC2038 is Warning.
        assert!(
            diags
                .iter()
                .any(|d| d.code == "FC2037" && d.severity == DiagnosticSeverity::Error)
        );
        assert!(
            diags
                .iter()
                .any(|d| d.code == "FC2038" && d.severity == DiagnosticSeverity::Warning)
        );
    }

    #[test]
    fn test_workspace_diagnostics_fc2001_fc2003_fc2017_fc2030_fc2034_fc2041_fc2302_fc3020() {
        let dir = unique_diag_dir("ws-all");
        let _ws = ProjectWorkspace::init_or_open(&dir, "Workspace Diag Suite").unwrap();

        // 1. Web component with:
        //    - <meta name="fc-format-version" content="2"> -> FC2017
        //    - undeclared unmuted <audio> -> FC2034
        //    - non-media static @project/data/config.json -> FC2041
        //    - resources.complete=true without listing assets/unlisted.png -> FC3020
        //    - manifest.json invalid media item (negative duration) -> FC2030
        let bad_web_dir = dir.join("source/components/bad-web");
        fs::create_dir_all(&bad_web_dir).unwrap();
        fs::write(
            bad_web_dir.join("index.html"),
            r#"<!DOCTYPE html>
<html>
<head>
  <meta name="fc-format-version" content="2">
</head>
<body>
  <audio id="sfx" src="assets/boom.wav"></audio>
  <img src="assets/unlisted.png" />
  <script>
    const cfg = "@project/data/config.json";
  </script>
</body>
</html>"#,
        )
        .unwrap();
        fs::write(
            bad_web_dir.join("manifest.json"),
            r#"{
                "id": "bad-web",
                "name": "Bad Web",
                "version": 1,
                "backend": "web",
                "entry": "index.html",
                "media": [
                    { "id": "bg", "type": "video", "src": "@project/media/bg.mp4", "duration": -2.0 }
                ],
                "resources": {
                    "complete": true,
                    "items": [
                        { "id": "entry", "path": "index.html", "type": "html" }
                    ]
                }
            }"#,
        )
        .unwrap();

        // 2. Broken custom effect manifest under source/effects/my-fx/manifest.json -> FC2302
        let bad_fx_dir = dir.join("source/effects/my-fx");
        fs::create_dir_all(&bad_fx_dir).unwrap();
        fs::write(
            bad_fx_dir.join("manifest.json"),
            r#"{ "kind": "transition", "name": "WRONG_NAME", "version": 0, "needs": "gpu" }"#,
        )
        .unwrap();

        let mut doc = TimelineDocument::default_demo("WS Rules");
        doc.tracks[0].clips = vec![
            base_clip(
                "bad-web-clip",
                0.0,
                3.0,
                ClipKind::Component {
                    composition_src: "components/bad-web/index.html".into(),
                    backend: ComponentBackend::Web,
                    playback_start: 0.0,
                    variables: BTreeMap::new(),
                },
            ),
            // Missing relative media file inside source/ -> FC2001
            base_clip(
                "missing-img",
                4.0,
                2.0,
                ClipKind::Image {
                    src: "assets/does-not-exist.png".into(),
                },
            ),
        ];

        // Media duration overrun: shot-a has media_start=1.2, duration=5.0 -> requires 6.2s, asset is only 4.0s -> FC2003!
        let mut asset_durations = HashMap::new();
        asset_durations.insert("@project/media/opening-aroll.mp4".to_string(), 4.0);

        let diags =
            doc.validate_in_workspace_with_media_durations(&dir, &asset_durations, |_| true);
        let codes: HashSet<&str> = diags.iter().map(|d| d.code.as_str()).collect();
        for expected in [
            "FC2001", "FC2003", "FC2017", "FC2030", "FC2034", "FC2041", "FC2302", "FC3020",
        ] {
            assert!(
                codes.contains(expected),
                "Expected {expected} in workspace diagnostics, got: {diags:?}"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_workspace_auto_loads_media_map_fc2003_and_fc2001_while_default_demo_clean() {
        let dir = unique_diag_dir("ws-media-map");
        let ws = ProjectWorkspace::init_or_open(&dir, "MediaMap Auto-Load").unwrap();

        // 1. Fresh default_demo workspace without `.viva/media-map.json` must remain 0 errors.
        let demo_doc = ws.load_active_timeline().unwrap();
        let demo_diags = demo_doc.validate_in_workspace(&dir, |_| true);
        assert!(
            demo_diags
                .iter()
                .all(|d| d.severity != DiagnosticSeverity::Error),
            "Fresh default_demo workspace must have 0 errors, got: {demo_diags:?}"
        );

        // 2. Write `.viva/media-map.json` with:
        //    - `real-01`: file exists on disk, duration_sec = 3.0 (clip consumes 4.0s -> FC2003 only)
        //    - `missing-01`: registered @project path whose backing file is missing -> FC2001 only
        fs::create_dir_all(dir.join("media")).unwrap();
        fs::write(dir.join("media/real-shot.mp4"), b"dummy-mp4-bytes").unwrap();
        fs::create_dir_all(dir.join(".viva")).unwrap();
        fs::write(
            dir.join(".viva/media-map.json"),
            r#"{
                "assets": {
                    "real-01": {
                        "asset_id": "real-01",
                        "display_name": "real-shot.mp4",
                        "media_path": "@project/media/real-shot.mp4",
                        "duration_sec": 3.0
                    },
                    "missing-01": {
                        "asset_id": "missing-01",
                        "display_name": "deleted-shot.mp4",
                        "media_path": "@project/media/deleted-shot.mp4",
                        "duration_sec": 10.0
                    }
                },
                "observations": []
            }"#,
        )
        .unwrap();

        let doc = TimelineDocument {
            id: "mm-test".into(),
            composition_id: "main".into(),
            title: "MediaMap Test".into(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 12.0,
            main_magnet_track_id: None,
            transitions: vec![],
            markers: vec![],
            tracks: vec![Track {
                id: "v1".into(),
                name: "V1".into(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: vec![],
                clips: vec![
                    // Exists on disk, but media_start=1.0 + duration=3.0 = 4.0s > 3.0s -> FC2003 only
                    base_clip(
                        "real-overrun",
                        0.0,
                        3.0,
                        ClipKind::Video {
                            src: "@project/media/real-shot.mp4".into(),
                            media_start: 1.0,
                            muted: false,
                        },
                    ),
                    // Registered in media-map.json, within duration, but file missing -> FC2001 only
                    base_clip(
                        "registered-missing",
                        3.0,
                        2.0,
                        ClipKind::Video {
                            src: "@project/media/deleted-shot.mp4".into(),
                            media_start: 0.0,
                            muted: false,
                        },
                    ),
                    // Unregistered @external/ missing file -> FC2001
                    base_clip(
                        "external-missing",
                        5.0,
                        2.0,
                        ClipKind::Audio {
                            src: "@external/nonexistent/viva_test_missing_clip_64.wav".into(),
                            media_start: 0.0,
                        },
                    ),
                    // Unregistered synthetic @project/media/... placeholder -> 0 errors
                    base_clip(
                        "synthetic-placeholder",
                        7.0,
                        2.0,
                        ClipKind::Video {
                            src: "@project/media/unregistered-demo.mp4".into(),
                            media_start: 0.0,
                            muted: false,
                        },
                    ),
                ],
            }],
        };

        // Call `validate_in_workspace` WITHOUT explicit `asset_durations`.
        let diags = doc.validate_in_workspace(&dir, |_| true);
        assert!(
            diags
                .iter()
                .any(|d| d.code == "FC2003" && d.target_id.as_deref() == Some("real-overrun")),
            "Expected auto-loaded FC2003 on real-overrun, got: {diags:?}"
        );
        assert!(
            !diags
                .iter()
                .any(|d| d.code == "FC2001" && d.target_id.as_deref() == Some("real-overrun")),
            "Existing backing file must not trigger FC2001, got: {diags:?}"
        );
        assert!(
            diags
                .iter()
                .any(|d| d.code == "FC2001" && d.target_id.as_deref() == Some("registered-missing")),
            "Missing registered media-map file must trigger FC2001, got: {diags:?}"
        );
        assert!(
            diags
                .iter()
                .any(|d| d.code == "FC2001" && d.target_id.as_deref() == Some("external-missing")),
            "Missing @external/ file must trigger FC2001, got: {diags:?}"
        );
        assert!(
            !diags
                .iter()
                .any(|d| d.target_id.as_deref() == Some("synthetic-placeholder")),
            "Unregistered synthetic @project/media placeholder must not error, got: {diags:?}"
        );

        // Caller-supplied asset_durations take precedence over `.viva/media-map.json`.
        let override_durations = HashMap::from([("media/real-shot.mp4".to_string(), 10.0)]);
        let override_diags =
            doc.validate_in_workspace_with_media_durations(&dir, &override_durations, |_| true);
        assert!(
            !override_diags
                .iter()
                .any(|d| d.code == "FC2003" && d.target_id.as_deref() == Some("real-overrun")),
            "Caller-supplied asset_durations must override media-map.json duration, got: {override_diags:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_workspace_multi_sequence_non_default_raw_html_diagnostics() {
        let dir = unique_diag_dir("ws-multi-seq");
        let _ws = ProjectWorkspace::init_or_open(&dir, "Multi Sequence").unwrap();

        // Register a non-default second sequence in source/flova.html while keeping seq_main default.
        fs::write(
            dir.join("source/flova.html"),
            r#"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="fc-format-version" content="2">
  <title>Multi Sequence</title>
</head>
<body>
  <main data-fc-project="proj_multi">
    <a data-fc-timeline id="seq_main" href="timelines/landscape-main.html" data-fc-default>Main 16:9</a>
    <a data-fc-timeline id="seq_vertical" href="timelines/vertical-alt.html">Vertical 9:16</a>
  </main>
</body>
</html>"#,
        )
        .unwrap();

        let non_default_html = r##"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="fc-format-version" content="2">
  <meta name="fc-fps" content="30">
  <meta name="fc-output-color" content="invalid-color-space">
  <title>Vertical Cut</title>
</head>
<body>
  <main id="vertical-film" data-composition-id="vertical-alt" data-width="1080" data-height="1920" data-start="0" data-duration="5" data-fc-mystery="true" data-fc-markers='{"version":1,"items":[],"extraKey":1}'>
    <section id="v1" data-fc-track-name="V1">
      <video id="vert-1" class="clip" src="@project/media/vert-shot.mp4" data-media-start="0" data-start="0" data-duration="3" playsinline></video>
    </section>
  </main>
</body>
</html>"##;
        fs::write(
            dir.join("source/timelines/vertical-alt.html"),
            non_default_html,
        )
        .unwrap();

        let alt_doc = TimelineDocument::from_html(non_default_html).unwrap();
        let diags = alt_doc.validate_in_workspace(&dir, |_| true);
        let codes: HashSet<&str> = diags.iter().map(|d| d.code.as_str()).collect();
        for expected in ["FC1009", "FC1118", "FC1122"] {
            assert!(
                codes.contains(expected),
                "Expected non-default sequence raw HTML diagnostic {expected}, got: {diags:?}"
            );
        }

        let unique_keys: HashSet<(&str, Option<&str>, &str)> = diags
            .iter()
            .map(|d| (d.code.as_str(), d.target_id.as_deref(), d.message.as_str()))
            .collect();
        assert_eq!(
            unique_keys.len(),
            diags.len(),
            "Non-default sequence diagnostics must not contain duplicates: {diags:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
