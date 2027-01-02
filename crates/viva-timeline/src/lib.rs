//! `viva-timeline` — Timeline-as-HTML Protocol v2 Engine.
//!
//! Represents non-linear video timelines as semantic HTML5 documents (`flova.html` / `viva.html`
//! and `timelines/*.html`) so ACP coding agents and the GPUI workbench share one bidirectional,
//! human- and LLM-readable source of truth with deterministic IDs, compiler-grade lint/validate,
//! main-track magnetic ripple layout, word-level anchoring, and immutable revision snapshots.

use anyhow::{Context, Result, bail};
pub use flate2;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

pub mod design_doc;
pub mod git_pack;
pub mod overrides_and_manifests;
pub mod protocol_diagnostics;
pub mod speech_editing;

pub use design_doc::{
    AGENTS_DOC_FILENAME, DESIGN_DOC_FILENAME, MAX_DESIGN_DOC_CONTEXT_CHARS, ProjectDesignSnapshot,
    default_design_doc_markdown, default_design_doc_markdown_for_locale, ensure_design_doc_exists,
    read_project_design_context, write_design_doc_atomic,
};
pub use git_pack::{
    GitObjectType, GitPackBundle, GitPackImportReport, GitPackObject, GitPackSummary,
    PackManifestEntry, PackManifestIndex, Sha1Hasher, UnpackedProjectBundle, git_object_id,
    pack_project_files, pack_project_files_with_timestamp, read_git_pack, sha1_digest, sha1_hex,
    unpack_project_files, write_git_pack,
};
pub use overrides_and_manifests::{
    CanvasOverrideSet, ComponentManifest, ComponentMediaSlot, ComponentResourceItem,
    ComponentResources, ComponentScene, ComponentVariableSpec, CropInsets, SequenceAction,
    apply_sequence_action, clear_clip_overrides, extract_clip_overrides_raw, manage_sequences,
    parse_and_validate_canvas_overrides, parse_archived_sequences_html,
    parse_canvas_overrides_json, parse_clip_overrides, parse_component_manifest_json,
    parse_project_manifest_html, set_clip_overrides, validate_canvas_overrides,
    validate_component_manifest, validate_component_manifest_in_dir,
    validate_component_variable_values, validate_no_timeline_references,
    write_project_manifest_html, write_project_manifest_html_with_archived,
};
pub use protocol_diagnostics::{
    ALL_SUPPORTED_FC_CODES, is_builtin_caption_component, validate_raw_timeline_html,
};
pub use speech_editing::{
    RetakeCandidate, RetakeGroup, SpeechCutSpan, SpeechEditReport, TakeTranscript, TranscriptWord,
    apply_speech_word_deletions, apply_voice_ducking_to_track, compute_voice_ducking_spans,
    detect_retake_groups, slice_clip_curves_for_subspan,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComponentBackend {
    /// Route-C Track 1: Pure Apple Metal / CoreGraphics / CoreText native GPU motion graphics
    Native,
    /// Nested composition timeline (`compositions/*.html`)
    Timeline,
    /// Route-C Track 2: macOS system `WKWebView` deterministic offscreen HTML/CSS/Canvas component
    Web,
    /// Pre-bundled Remotion component rendered via deterministic offscreen WebKit clock
    Remotion,
    /// Compatibility HyperFrames HTML component
    Hyperframes,
}

impl ComponentBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Timeline => "timeline",
            Self::Web => "web",
            Self::Remotion => "remotion",
            Self::Hyperframes => "hyperframes",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "native" => Some(Self::Native),
            "timeline" => Some(Self::Timeline),
            "web" => Some(Self::Web),
            "remotion" => Some(Self::Remotion),
            "hyperframes" => Some(Self::Hyperframes),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum ClipKind {
    Video {
        src: String,
        media_start: f64,
        muted: bool,
    },
    Image {
        src: String,
    },
    Audio {
        src: String,
        media_start: f64,
    },
    Component {
        composition_src: String,
        backend: ComponentBackend,
        playback_start: f64,
        variables: BTreeMap<String, serde_json::Value>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EffectInstance {
    pub id: String,
    #[serde(rename = "type")]
    pub effect_type: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EffectChain {
    pub version: u32,
    pub nodes: Vec<EffectInstance>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeedKey {
    pub t: f64,
    pub rate: f64,
    #[serde(default = "default_linear")]
    pub ease: String,
}

fn default_linear() -> String {
    "linear".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeedCurve {
    pub version: u32,
    #[serde(default)]
    pub reverse: bool,
    #[serde(default)]
    pub keys: Vec<SpeedKey>,
}

impl SpeedCurve {
    /// Integrates the piecewise speed curve over `[0, clip_duration]` to compute required source
    /// media span, matching `viva-render`'s exact analytic easing antiderivatives.
    pub fn consumed_source_duration(&self, clip_duration: f64) -> f64 {
        let tau = if clip_duration.is_finite() {
            clip_duration.max(0.0)
        } else {
            0.0
        };
        if tau <= 0.0 {
            return 0.0;
        }
        if self.keys.is_empty() {
            return tau;
        }

        let sorted_storage;
        let keys = if self.keys.windows(2).all(|w| w[0].t <= w[1].t) {
            self.keys.as_slice()
        } else {
            let mut cloned = self.keys.clone();
            cloned.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
            sorted_storage = cloned;
            sorted_storage.as_slice()
        };

        let mut total = 0.0;
        let first = &keys[0];
        if first.t > 0.0 {
            total += tau.min(first.t) * first.rate.max(0.0);
        }
        for pair in keys.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            if a.t >= tau {
                break;
            }
            let span = b.t - a.t;
            if span <= 1e-9 {
                continue;
            }
            let end_t = b.t.min(tau);
            let dt = (end_t - a.t).max(0.0);
            let ra = a.rate.max(0.0);
            let rb = b.rate.max(0.0);
            let u = (dt / span).clamp(0.0, 1.0);

            match a.ease.as_str() {
                "hold" => {
                    total += dt * ra;
                }
                "ease-in" => {
                    total += span * (ra * u + (rb - ra) * (u * u * u / 3.0));
                }
                "ease-out" => {
                    total += span * (ra * u + (rb - ra) * (u * u - u * u * u / 3.0));
                }
                "ease-in-out" | "smooth" => {
                    total += span * (ra * u + (rb - ra) * (u * u * u - 0.5 * u * u * u * u));
                }
                _ => {
                    let r_end = ra + (rb - ra) * u;
                    total += dt * 0.5 * (ra + r_end);
                }
            }
        }
        if let Some(last) = keys.last()
            && tau > last.t
        {
            total += (tau - last.t) * last.rate.max(0.0);
        }
        total
    }

    /// Evaluates the instantaneous playback rate at clip-local `local_t`.
    pub fn rate_at(&self, local_t: f64) -> f64 {
        if self.keys.is_empty() || !local_t.is_finite() {
            return 1.0;
        }
        let sorted_storage;
        let keys = if self.keys.windows(2).all(|w| w[0].t <= w[1].t) {
            self.keys.as_slice()
        } else {
            let mut cloned = self.keys.clone();
            cloned.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
            sorted_storage = cloned;
            sorted_storage.as_slice()
        };

        if local_t <= keys[0].t {
            return keys[0].rate.max(0.0);
        }
        if let Some(last) = keys.last()
            && local_t >= last.t
        {
            return last.rate.max(0.0);
        }
        for pair in keys.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            if local_t >= a.t && local_t <= b.t {
                return Self::eval_segment_rate(a, b, local_t);
            }
        }
        1.0
    }

    /// Evaluates the exact analytic instantaneous rate `d/dtau` of [`Self::consumed_source_duration`]
    /// at clip-local time `tau` for `"linear"`, `"hold"`, `"ease-in"`, `"ease-out"`, and
    /// `"ease-in-out"` / `"smooth"` easing segments.
    ///
    /// Uses right-continuous evaluation at keyframe boundaries so discontinuous `"hold"` steps
    /// match the right-hand derivative of [`Self::consumed_source_duration`].
    pub fn instantaneous_rate_at(&self, tau: f64) -> f64 {
        if self.keys.is_empty() || !tau.is_finite() {
            return 1.0;
        }
        let sorted_storage;
        let keys = if self.keys.windows(2).all(|w| w[0].t <= w[1].t) {
            self.keys.as_slice()
        } else {
            let mut cloned = self.keys.clone();
            cloned.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
            sorted_storage = cloned;
            sorted_storage.as_slice()
        };

        if tau < keys[0].t {
            return keys[0].rate.max(0.0);
        }
        if let Some(last) = keys.last()
            && tau >= last.t
        {
            return last.rate.max(0.0);
        }
        for pair in keys.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            if b.t - a.t <= 1e-9 {
                continue;
            }
            if tau >= a.t && tau < b.t {
                return Self::eval_segment_rate(a, b, tau);
            }
        }
        keys.last().map_or(1.0, |k| k.rate.max(0.0))
    }

    /// Computes the exact analytic integral of segment `(a, b)` over `[t0, t1]` (`a.t <= t0 <= t1 <= b.t`),
    /// matching [`Self::consumed_source_duration`] without subtractive cancellation from earlier segments.
    pub(crate) fn segment_integral(a: &SpeedKey, b: &SpeedKey, t0: f64, t1: f64) -> f64 {
        let span = b.t - a.t;
        if span <= 1e-9 || t1 <= t0 {
            return 0.0;
        }
        let ra = a.rate.max(0.0);
        let rb = b.rate.max(0.0);
        let u0 = ((t0 - a.t) / span).clamp(0.0, 1.0);
        let u1 = ((t1 - a.t) / span).clamp(u0, 1.0);
        let antideriv = |u: f64| -> f64 {
            match a.ease.as_str() {
                "hold" => span * ra * u,
                "ease-in" => span * (ra * u + (rb - ra) * (u * u * u / 3.0)),
                "ease-out" => span * (ra * u + (rb - ra) * (u * u - u * u * u / 3.0)),
                "ease-in-out" | "smooth" => {
                    span * (ra * u + (rb - ra) * (u * u * u - 0.5 * u * u * u * u))
                }
                _ => span * (ra * u + 0.5 * (rb - ra) * u * u),
            }
        };
        (antideriv(u1) - antideriv(u0)).max(0.0)
    }

    pub(crate) fn eval_segment_rate(a: &SpeedKey, b: &SpeedKey, t: f64) -> f64 {
        let span = b.t - a.t;
        let ra = a.rate.max(0.0);
        let rb = b.rate.max(0.0);
        if span <= 1e-9 {
            return rb;
        }
        let u = ((t - a.t) / span).clamp(0.0, 1.0);
        match a.ease.as_str() {
            "hold" => ra,
            "ease-in" => ra + (rb - ra) * (u * u),
            "ease-out" => ra + (rb - ra) * (2.0 * u - u * u),
            "ease-in-out" | "smooth" => ra + (rb - ra) * (3.0 * u * u - 2.0 * u * u * u),
            _ => ra + (rb - ra) * u,
        }
    }

    /// Inverts [`Self::consumed_source_duration`] to find the clip-local time in `[0, clip_duration]`
    /// corresponding to `source_offset` elapsed source media seconds.
    pub fn local_time_for_source_offset(&self, source_offset: f64, clip_duration: f64) -> f64 {
        if !clip_duration.is_finite()
            || clip_duration <= 0.0
            || !source_offset.is_finite()
            || source_offset <= 0.0
        {
            return 0.0;
        }
        let total = self.consumed_source_duration(clip_duration);
        if total <= 1e-12 {
            return 0.0;
        }
        if source_offset >= total {
            return clip_duration;
        }
        let mut lo = 0.0_f64;
        let mut hi = clip_duration;
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if self.consumed_source_duration(mid) < source_offset {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VolumePoint {
    pub t: f64,
    pub gain: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VolumeEnvelope {
    pub version: u32,
    pub points: Vec<VolumePoint>,
}

impl VolumeEnvelope {
    /// Evaluates this piecewise-linear volume envelope at clip-local `local_t`.
    pub fn gain_at(&self, local_t: f64) -> f64 {
        if self.points.is_empty() || !local_t.is_finite() {
            return 1.0;
        }
        let sorted_storage;
        let pts = if self.points.windows(2).all(|w| w[0].t <= w[1].t) {
            self.points.as_slice()
        } else {
            let mut cloned = self.points.clone();
            cloned.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap_or(std::cmp::Ordering::Equal));
            sorted_storage = cloned;
            sorted_storage.as_slice()
        };

        if local_t <= pts[0].t {
            return pts[0].gain.max(0.0);
        }
        if let Some(last) = pts.last()
            && local_t >= last.t
        {
            return last.gain.max(0.0);
        }
        for pair in pts.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            if local_t >= a.t && local_t <= b.t {
                let span = b.t - a.t;
                if span <= 1e-9 {
                    return b.gain.max(0.0);
                }
                let frac = ((local_t - a.t) / span).clamp(0.0, 1.0);
                return (a.gain + (b.gain - a.gain) * frac).max(0.0);
            }
        }
        1.0
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionItem {
    pub id: String,
    pub from: String,
    pub to: String,
    #[serde(rename = "type")]
    pub transition_type: String,
    pub start: f64,
    pub duration: f64,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
    #[serde(default = "default_audio_none")]
    pub audio: String,
}

fn default_audio_none() -> String {
    "none".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarkerItem {
    pub id: String,
    pub t: f64,
    pub label: String,
    #[serde(default = "default_marker_kind")]
    pub kind: String,
}

fn default_marker_kind() -> String {
    "marker".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordAnchor {
    pub asset_id: String,
    pub word_id: String,
    pub offset_sec: f64,
}

impl WordAnchor {
    /// Parses `asset:<assetId>#w:<wordId>` or `asset:<assetId>#w:<wordId>@+0.2`
    pub fn parse(raw: &str) -> Result<Self> {
        let rest = raw
            .strip_prefix("asset:")
            .ok_or_else(|| anyhow::anyhow!("FC1701: invalid word anchor prefix '{raw}'"))?;
        let (asset_id, w_part) = rest
            .split_once("#w:")
            .ok_or_else(|| anyhow::anyhow!("FC1701: missing #w: in '{raw}'"))?;
        let (word_id, offset_sec) = if let Some((w, off)) = w_part.split_once('@') {
            (
                w.to_string(),
                off.parse::<f64>()
                    .map_err(|_| anyhow::anyhow!("FC1701: bad anchor offset '{off}'"))?,
            )
        } else {
            (w_part.to_string(), 0.0)
        };
        if asset_id.is_empty() || word_id.is_empty() {
            bail!("FC1701: empty assetId or wordId in '{raw}'");
        }
        Ok(Self {
            asset_id: asset_id.to_string(),
            word_id,
            offset_sec,
        })
    }

    pub fn format(&self) -> String {
        if self.offset_sec.abs() < 1e-6 {
            format!("asset:{}#w:{}", self.asset_id, self.word_id)
        } else if self.offset_sec > 0.0 {
            format!(
                "asset:{}#w:{}@{:+.3}",
                self.asset_id, self.word_id, self.offset_sec
            )
        } else {
            format!(
                "asset:{}#w:{}@{:.3}",
                self.asset_id, self.word_id, self.offset_sec
            )
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub id: String,
    pub label: Option<String>,
    pub start: f64,
    pub duration: f64,
    pub playback_rate: Option<f64>,
    pub volume: Option<f64>,
    pub fade_in: Option<f64>,
    pub fade_out: Option<f64>,
    pub disabled: bool,
    pub link_group: Option<String>,
    pub anchor_start: Option<String>,
    pub anchor_end: Option<String>,
    pub speed_curve: Option<SpeedCurve>,
    pub volume_envelope: Option<VolumeEnvelope>,
    pub effects: Vec<EffectInstance>,
    pub style: Option<String>,
    pub kind: ClipKind,
}

impl Clip {
    pub fn end(&self) -> f64 {
        self.start + self.duration
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceDuckSpan {
    pub start: f64,
    pub end: f64,
    pub gain: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub id: String,
    pub name: String,
    pub hidden: bool,
    pub muted: bool,
    pub locked: bool,
    pub duck_spans: Vec<VoiceDuckSpan>,
    pub clips: Vec<Clip>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimelineDocument {
    pub id: String,
    pub composition_id: String,
    pub title: String,
    pub format_version: u32,
    pub fps: u32,
    pub width: u32,
    pub height: u32,
    pub duration: f64,
    pub main_magnet_track_id: Option<String>,
    pub transitions: Vec<TransitionItem>,
    pub markers: Vec<MarkerItem>,
    pub tracks: Vec<Track>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiagnosticSeverity {
    Error,
    Warning,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineDiagnostic {
    pub code: String,
    pub severity: DiagnosticSeverity,
    pub message: String,
    pub target_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceEntry {
    pub id: String,
    pub name: String,
    pub href: String,
    pub is_default: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectManifest {
    pub project_id: String,
    pub title: String,
    pub format_version: u32,
    pub sequences: Vec<SequenceEntry>,
}

impl TimelineDocument {
    /// Creates a clean, empty Protocol v2 timeline document with zero demo clips, transitions,
    /// or synthetic markers, ready for real user projects.
    pub fn empty_default(title: &str) -> Self {
        Self {
            id: "film".to_string(),
            composition_id: "main".to_string(),
            title: title.to_string(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 0.0,
            main_magnet_track_id: Some("video-1".to_string()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "video-1".to_string(),
                    name: "主画面轨 V1".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![],
                },
                Track {
                    id: "audio-1".to_string(),
                    name: "音频轨 A1".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![],
                },
            ],
        }
    }

    pub fn default_demo(title: &str) -> Self {
        Self {
            id: "film".to_string(),
            composition_id: "main".to_string(),
            title: title.to_string(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 15.0,
            main_magnet_track_id: Some("video-1".to_string()),
            transitions: vec![TransitionItem {
                id: "tr-opening".to_string(),
                from: "shot-a".to_string(),
                to: "shot-b".to_string(),
                transition_type: "builtin.dissolve@1".to_string(),
                start: 4.5,
                duration: 1.0,
                params: BTreeMap::from([(
                    "easing".to_string(),
                    serde_json::Value::String("smooth".to_string()),
                )]),
                audio: "none".to_string(),
            }],
            markers: vec![
                MarkerItem {
                    id: "mk-intro".to_string(),
                    t: 0.0,
                    label: "开场 Hook".to_string(),
                    kind: "chapter".to_string(),
                },
                MarkerItem {
                    id: "mk-feature".to_string(),
                    t: 5.0,
                    label: "核心亮点展示".to_string(),
                    kind: "chapter".to_string(),
                },
            ],
            tracks: vec![
                Track {
                    id: "titles".to_string(),
                    name: "花字与包装 (Route-C)".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "title-hero".to_string(),
                        label: Some("Viva 主标题卡".to_string()),
                        start: 0.4,
                        duration: 4.2,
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
                        effects: vec![EffectInstance {
                            id: "fx-glow".to_string(),
                            effect_type: "builtin.glow@1".to_string(),
                            enabled: true,
                            params: BTreeMap::from([("intensity".into(), serde_json::json!(1.25))]),
                        }],
                        style: None,
                        kind: ClipKind::Component {
                            composition_src: "components/viva-hero-title/index.html".to_string(),
                            backend: ComponentBackend::Native,
                            playback_start: 0.0,
                            variables: BTreeMap::from([
                                (
                                    "title".into(),
                                    serde_json::json!("VIVA · 纯原生 AI 剪辑工作台"),
                                ),
                                (
                                    "subtitle".into(),
                                    serde_json::json!(
                                        "Rust + GPUI 0.3 + Apple CoreAI · 零 Electron"
                                    ),
                                ),
                                ("accent".into(), serde_json::json!("#38BDF8")),
                            ]),
                        },
                    }],
                },
                Track {
                    id: "captions".to_string(),
                    name: "智能字幕 (CoreAI)".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![
                        Clip {
                            id: "cap-1".to_string(),
                            label: Some("第一句口播字幕".to_string()),
                            start: 0.5,
                            duration: 4.0,
                            playback_rate: None,
                            volume: None,
                            fade_in: None,
                            fade_out: None,
                            disabled: false,
                            link_group: None,
                            anchor_start: Some("asset:aroll-01#w:w1".to_string()),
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
                                    "text".into(),
                                    serde_json::json!(
                                        "彻底告别 Electron，用 Rust 与 GPUI 释放 Metal 120Hz 性能"
                                    ),
                                )]),
                            },
                        },
                        Clip {
                            id: "cap-2".to_string(),
                            label: Some("第二句口播字幕".to_string()),
                            start: 5.2,
                            duration: 5.8,
                            playback_rate: None,
                            volume: None,
                            fade_in: None,
                            fade_out: None,
                            disabled: false,
                            link_group: None,
                            anchor_start: Some("asset:aroll-01#w:w18".to_string()),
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
                                    "text".into(),
                                    serde_json::json!(
                                        "内置 328 个 AE 级特效与 46 个 Apple 原生 CoreAI 模型"
                                    ),
                                )]),
                            },
                        },
                    ],
                },
                Track {
                    id: "video-1".to_string(),
                    name: "主画面轨 V1 (磁吸)".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![
                        Clip {
                            id: "shot-a".to_string(),
                            label: Some("A-Roll 开场镜头".to_string()),
                            start: 0.0,
                            duration: 5.0,
                            playback_rate: Some(1.0),
                            volume: Some(1.0),
                            fade_in: None,
                            fade_out: None,
                            disabled: false,
                            link_group: Some("pair-a1000001".to_string()),
                            anchor_start: None,
                            anchor_end: None,
                            speed_curve: None,
                            volume_envelope: None,
                            effects: vec![
                                EffectInstance {
                                    id: "fx-lut".to_string(),
                                    effect_type: "builtin.apply-color-lut@1".to_string(),
                                    enabled: true,
                                    params: BTreeMap::from([(
                                        "preset".into(),
                                        serde_json::json!("sdr-apple2"),
                                    )]),
                                },
                                EffectInstance {
                                    id: "fx-lumetri".to_string(),
                                    effect_type: "builtin.lumetri-basic@1".to_string(),
                                    enabled: true,
                                    params: BTreeMap::from([
                                        ("exposure".into(), serde_json::json!(0.15)),
                                        ("contrast".into(), serde_json::json!(12.0)),
                                        ("vibrance".into(), serde_json::json!(18.0)),
                                    ]),
                                },
                            ],
                            style: None,
                            kind: ClipKind::Video {
                                src: "@project/media/opening-aroll.mp4".to_string(),
                                media_start: 1.2,
                                muted: false,
                            },
                        },
                        Clip {
                            id: "shot-b".to_string(),
                            label: Some("产品特写镜头".to_string()),
                            start: 5.0,
                            duration: 6.5,
                            playback_rate: Some(1.0),
                            volume: Some(1.0),
                            fade_in: None,
                            fade_out: None,
                            disabled: false,
                            link_group: None,
                            anchor_start: None,
                            anchor_end: None,
                            speed_curve: None,
                            volume_envelope: None,
                            effects: vec![EffectInstance {
                                id: "fx-zoom".to_string(),
                                effect_type: "builtin.zoom@1".to_string(),
                                enabled: true,
                                params: BTreeMap::from([
                                    ("from".into(), serde_json::json!(1.0)),
                                    ("to".into(), serde_json::json!(1.12)),
                                ]),
                            }],
                            style: None,
                            kind: ClipKind::Video {
                                src: "@project/media/product-closeup.mp4".to_string(),
                                media_start: 0.0,
                                muted: true,
                            },
                        },
                        Clip {
                            id: "shot-c".to_string(),
                            label: Some("收尾定版画面".to_string()),
                            start: 11.5,
                            duration: 3.5,
                            playback_rate: Some(1.0),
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
                            kind: ClipKind::Video {
                                src: "@project/media/outro-card.mp4".to_string(),
                                media_start: 0.0,
                                muted: true,
                            },
                        },
                    ],
                },
                Track {
                    id: "bgm-1".to_string(),
                    name: "背景音乐 BGM (自动闪避)".to_string(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![VoiceDuckSpan {
                        start: 0.3,
                        end: 11.2,
                        gain: 0.28,
                    }],
                    clips: vec![Clip {
                        id: "bgm-main".to_string(),
                        label: Some("Cyberpunk Punk Instrumental".to_string()),
                        start: 0.0,
                        duration: 15.0,
                        playback_rate: Some(1.0),
                        volume: Some(0.45),
                        fade_in: Some(0.6),
                        fade_out: Some(1.5),
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![EffectInstance {
                            id: "fx-eq".to_string(),
                            effect_type: "builtin.parametric-eq@1".to_string(),
                            enabled: true,
                            params: BTreeMap::from([(
                                "presence_cut_db".into(),
                                serde_json::json!(-3.5),
                            )]),
                        }],
                        style: None,
                        kind: ClipKind::Audio {
                            src: "@project/media/bgm-drive.wav".to_string(),
                            media_start: 0.0,
                        },
                    }],
                },
            ],
        }
    }

    pub fn recompute_duration(&mut self) {
        let max_end = self
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .map(|c| c.end())
            .fold(0.0_f64, f64::max);
        self.duration = max_end.max(1.0);
    }

    /// Applies Main-Track Magnet ripple compaction on `main_magnet_track_id`.
    pub fn apply_main_track_magnet(&mut self) {
        let Some(ref main_id) = self.main_magnet_track_id.clone() else {
            return;
        };
        let Some(track_idx) = self.tracks.iter().position(|t| &t.id == main_id) else {
            return;
        };
        if self.tracks[track_idx].locked {
            return;
        }
        self.tracks[track_idx].clips.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut cursor = 0.0;
        let mut link_deltas: HashMap<String, f64> = HashMap::new();
        for clip in &mut self.tracks[track_idx].clips {
            let delta = cursor - clip.start;
            if delta.abs() > 1e-6
                && let Some(ref lg) = clip.link_group
            {
                link_deltas.insert(lg.clone(), delta);
            }
            clip.start = cursor;
            cursor += clip.duration;
        }

        if !link_deltas.is_empty() {
            for (i, track) in self.tracks.iter_mut().enumerate() {
                if i == track_idx || track.locked {
                    continue;
                }
                for clip in &mut track.clips {
                    if let Some(ref lg) = clip.link_group
                        && let Some(&delta) = link_deltas.get(lg)
                    {
                        clip.start = (clip.start + delta).max(0.0);
                    }
                }
            }
        }
        self.recompute_duration();
    }

    /// Reconciles both `data-fc-anchor` (`anchor_start`) and `data-fc-anchor-end` (`anchor_end`)
    /// word-anchored clips against updated word timestamps `(asset_id, word_id) -> timestamp_sec`.
    ///
    /// Prefer [`Self::reconcile_word_anchor_spans`] when both word start and end timestamps are
    /// available so `anchor_end` aligns accurately to the word's end coordinate.
    pub fn reconcile_word_anchors(&mut self, word_times: &HashMap<(String, String), f64>) -> usize {
        let mut updated = 0;
        for track in &mut self.tracks {
            if track.locked {
                continue;
            }
            for clip in &mut track.clips {
                let mut clip_changed = false;

                if let Some(ref raw) = clip.anchor_start
                    && let Ok(anchor) = WordAnchor::parse(raw)
                    && let Some(&word_t) = word_times.get(&(anchor.asset_id, anchor.word_id))
                {
                    let target = (word_t + anchor.offset_sec).max(0.0);
                    if (clip.start - target).abs() > 1e-4 {
                        clip.start = target;
                        clip_changed = true;
                    }
                }

                if let Some(ref raw_end) = clip.anchor_end
                    && let Ok(anchor) = WordAnchor::parse(raw_end)
                    && let Some(&word_t) = word_times.get(&(anchor.asset_id, anchor.word_id))
                {
                    let resolved_end = (word_t + anchor.offset_sec).max(0.0);
                    if resolved_end > clip.start {
                        let target_dur = (resolved_end - clip.start).max(0.04);
                        if (clip.duration - target_dur).abs() > 1e-4 {
                            clip.duration = target_dur;
                            clip_changed = true;
                        }
                    }
                }

                if clip_changed {
                    if clip.end() > self.duration {
                        self.duration = clip.end();
                    }
                    updated += 1;
                }
            }
        }
        updated
    }

    /// Reconciles `data-fc-anchor` (`anchor_start`) and `data-fc-anchor-end` (`anchor_end`)
    /// word-anchored clips against `(asset_id, word_id) -> (word_start_sec, word_end_sec)` spans
    /// in timeline coordinates:
    /// - `anchor_start` resolves relative to `word_start_sec + anchor.offset_sec`;
    /// - `anchor_end` resolves relative to `word_end_sec + anchor.offset_sec`, updating
    ///   `clip.duration = (resolved_end - clip.start).max(0.04)`.
    pub fn reconcile_word_anchor_spans(
        &mut self,
        word_spans: &HashMap<(String, String), (f64, f64)>,
    ) -> usize {
        let mut updated = 0;
        for track in &mut self.tracks {
            if track.locked {
                continue;
            }
            for clip in &mut track.clips {
                let mut clip_changed = false;

                if let Some(ref raw) = clip.anchor_start
                    && let Ok(anchor) = WordAnchor::parse(raw)
                    && let Some(&(word_start_sec, _word_end_sec)) =
                        word_spans.get(&(anchor.asset_id, anchor.word_id))
                {
                    let target = (word_start_sec + anchor.offset_sec).max(0.0);
                    if (clip.start - target).abs() > 1e-4 {
                        clip.start = target;
                        clip_changed = true;
                    }
                }

                if let Some(ref raw_end) = clip.anchor_end
                    && let Ok(anchor) = WordAnchor::parse(raw_end)
                    && let Some(&(_word_start_sec, word_end_sec)) =
                        word_spans.get(&(anchor.asset_id, anchor.word_id))
                {
                    let resolved_end = (word_end_sec + anchor.offset_sec).max(0.0);
                    let target_dur = (resolved_end - clip.start).max(0.04);
                    if (clip.duration - target_dur).abs() > 1e-4 {
                        clip.duration = target_dur;
                        clip_changed = true;
                    }
                }

                if clip_changed {
                    if clip.end() > self.duration {
                        self.duration = clip.end();
                    }
                    updated += 1;
                }
            }
        }
        updated
    }

    /// Runs compiler-grade static `lint` and `validate` checks (`FC1xxx` / `FC2xxx` / `FC3xxx` / `FC7xxx`).
    pub fn validate<F>(&self, effect_exists: F) -> Vec<TimelineDiagnostic>
    where
        F: FnMut(&str) -> bool,
    {
        self.validate_core(None, &[], effect_exists)
    }

    /// Runs all static checks from [`Self::validate`] PLUS workspace-aware validation against
    /// `project_root`:
    /// - loads `source/flova.html` (when present) to enforce `FC2016` against all declared active
    ///   and archived sequences;
    /// - inspects every `ClipKind::Component`'s `source/<composition_src>` parent `manifest.json`
    ///   (emitting `FC2008` when a non-builtin `Web | Remotion | Hyperframes` component directory
    ///   exists on disk without `manifest.json`), and validates `FC2008`–`FC2010`, `FC2017`,
    ///   `FC2030`, `FC2032`–`FC2041`, `FC2302`, `FC2701`–`FC2704`, `FC3005`, `FC3020`.
    pub fn validate_in_workspace<F: Fn(&str) -> bool>(
        &self,
        project_root: &Path,
        effect_exists: F,
    ) -> Vec<TimelineDiagnostic> {
        self.validate_in_workspace_inner(project_root, None, &effect_exists, true)
    }

    /// Runs all workspace checks from [`Self::validate_in_workspace`] PLUS source media overrun
    /// validation (`FC2003`) against caller-supplied `asset_durations` (in seconds).
    pub fn validate_in_workspace_with_media_durations<F: Fn(&str) -> bool>(
        &self,
        project_root: &Path,
        asset_durations: &HashMap<String, f64>,
        effect_exists: F,
    ) -> Vec<TimelineDiagnostic> {
        self.validate_in_workspace_inner(project_root, Some(asset_durations), &effect_exists, true)
    }

    /// Validates raw Timeline-as-HTML markup directly against `project_root` (including unsaved
    /// HTML edits): runs [`validate_raw_timeline_html`], parses [`Self::from_html`], runs
    /// workspace-aware validation, and merges/deduplicates diagnostics preserving order.
    pub fn validate_html_in_workspace<F: Fn(&str) -> bool>(
        raw_html: &str,
        project_root: &Path,
        asset_durations: Option<&HashMap<String, f64>>,
        effect_exists: F,
    ) -> Result<(TimelineDocument, Vec<TimelineDiagnostic>)> {
        let raw_diags = protocol_diagnostics::validate_raw_timeline_html(raw_html);
        let doc = Self::from_html(raw_html)?;
        let ws_diags =
            doc.validate_in_workspace_inner(project_root, asset_durations, &effect_exists, false);

        let mut merged = Vec::with_capacity(raw_diags.len() + ws_diags.len());
        let mut seen = HashSet::new();
        for diag in raw_diags.into_iter().chain(ws_diags) {
            let key = (
                diag.code.clone(),
                diag.target_id.clone(),
                diag.message.clone(),
            );
            if seen.insert(key) {
                merged.push(diag);
            }
        }
        Ok((doc, merged))
    }

    fn validate_in_workspace_inner<F: Fn(&str) -> bool>(
        &self,
        project_root: &Path,
        asset_durations: Option<&HashMap<String, f64>>,
        effect_exists: &F,
        check_disk_raw_html: bool,
    ) -> Vec<TimelineDiagnostic> {
        let flova_html = fs::read_to_string(project_root.join("source/flova.html")).ok();
        let project_manifest = flova_html
            .as_deref()
            .and_then(|html| overrides_and_manifests::parse_project_manifest_html(html).ok());
        let archived_sequences = flova_html
            .as_deref()
            .and_then(|html| overrides_and_manifests::parse_archived_sequences_html(html).ok())
            .unwrap_or_default();

        let mut diags = self.validate_core(
            project_manifest.as_ref(),
            &archived_sequences,
            effect_exists,
        );

        // Cache parsed manifests per on-disk manifest path so manifest-level diagnostics are
        // emitted once while variable-value validation runs for every component clip instance.
        let mut parsed_manifests: HashMap<PathBuf, Option<ComponentManifest>> = HashMap::new();

        for track in &self.tracks {
            for clip in &track.clips {
                let ClipKind::Component {
                    composition_src,
                    backend,
                    variables,
                    ..
                } = &clip.kind
                else {
                    continue;
                };

                match resolve_component_manifest_status(project_root, composition_src) {
                    ComponentManifestStatus::NotOnDisk => continue,
                    ComponentManifestStatus::MissingManifest { comp_dir } => {
                        if !protocol_diagnostics::is_builtin_caption_component(composition_src)
                            && matches!(
                                backend,
                                ComponentBackend::Web
                                    | ComponentBackend::Remotion
                                    | ComponentBackend::Hyperframes
                            )
                        {
                            diags.push(TimelineDiagnostic {
                                code: "FC2008".to_string(),
                                severity: DiagnosticSeverity::Error,
                                message: format!(
                                    "FC2008: component '{}' is missing required manifest.json in '{}'",
                                    composition_src,
                                    comp_dir.display()
                                ),
                                target_id: Some(clip.id.clone()),
                            });
                        }
                        continue;
                    }
                    ComponentManifestStatus::Found {
                        comp_dir,
                        manifest_path,
                    } => {
                        let cached_manifest = parsed_manifests
                            .entry(manifest_path.clone())
                            .or_insert_with(|| match fs::read_to_string(&manifest_path) {
                                Err(err) => {
                                    diags.push(TimelineDiagnostic {
                                        code: "FC2008".to_string(),
                                        severity: DiagnosticSeverity::Error,
                                        message: format!(
                                            "FC2008: failed to read component manifest '{}': {err}",
                                            manifest_path.display()
                                        ),
                                        target_id: Some(clip.id.clone()),
                                    });
                                    None
                                }
                                Ok(raw) => {
                                    match overrides_and_manifests::parse_component_manifest_json(
                                        &raw,
                                    ) {
                                        Err(err) => {
                                            diags.push(TimelineDiagnostic {
                                                code: "FC2008".to_string(),
                                                severity: DiagnosticSeverity::Error,
                                                message: err.to_string(),
                                                target_id: Some(clip.id.clone()),
                                            });
                                            None
                                        }
                                        Ok(manifest) => {
                                            let mut m_diags = overrides_and_manifests::validate_component_manifest_in_dir(
                                                &manifest,
                                                &comp_dir,
                                            );
                                            for d in &mut m_diags {
                                                if d.target_id.is_none() {
                                                    d.target_id = Some(clip.id.clone());
                                                }
                                            }
                                            diags.extend(m_diags);
                                            Some(manifest)
                                        }
                                    }
                                }
                            });

                        if let Some(manifest) = cached_manifest {
                            diags.extend(
                                overrides_and_manifests::validate_component_variable_values(
                                    manifest,
                                    variables,
                                    Some(&clip.id),
                                ),
                            );
                        }
                    }
                }
            }
        }

        diags.extend(protocol_diagnostics::validate_workspace_protocol_rules(
            self,
            project_root,
            asset_durations,
            &parsed_manifests,
            check_disk_raw_html,
        ));

        diags
    }

    fn validate_core<F>(
        &self,
        project_manifest: Option<&ProjectManifest>,
        archived_sequences: &[SequenceEntry],
        mut effect_exists: F,
    ) -> Vec<TimelineDiagnostic>
    where
        F: FnMut(&str) -> bool,
    {
        let mut diags = Vec::new();
        if self.format_version != 2 {
            diags.push(TimelineDiagnostic {
                code: "FC1125".to_string(),
                severity: DiagnosticSeverity::Error,
                message: format!(
                    "Unsupported fc-format-version {}, expected 2",
                    self.format_version
                ),
                target_id: Some(self.id.clone()),
            });
        }

        let mut clip_ids = HashMap::new();
        for track in &self.tracks {
            let mut sorted: Vec<&Clip> = track.clips.iter().collect();
            sorted.sort_by(|a, b| {
                a.start
                    .partial_cmp(&b.start)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            for (idx, clip) in sorted.iter().enumerate() {
                if clip_ids.insert(clip.id.clone(), track.id.clone()).is_some() {
                    diags.push(TimelineDiagnostic {
                        code: "FC1102".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!("Duplicate clip id '{}'", clip.id),
                        target_id: Some(clip.id.clone()),
                    });
                }
                if clip.duration <= 0.0 || !clip.duration.is_finite() {
                    diags.push(TimelineDiagnostic {
                        code: "FC1105".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: format!("Clip '{}' duration must be positive", clip.id),
                        target_id: Some(clip.id.clone()),
                    });
                }
                if idx > 0 {
                    let prev = sorted[idx - 1];
                    if prev.end() > clip.start + 1e-4 {
                        diags.push(TimelineDiagnostic {
                            code: "FC1108".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "Clips '{}' ({:.2}..{:.2}s) and '{}' ({:.2}..{:.2}s) overlap on track '{}'",
                                prev.id,
                                prev.start,
                                prev.end(),
                                clip.id,
                                clip.start,
                                clip.end(),
                                track.id
                            ),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                }
                if clip.speed_curve.is_some() {
                    if clip.playback_rate.is_some() {
                        diags.push(TimelineDiagnostic {
                            code: "FC1805".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "Clip '{}' combines data-fc-speed with data-playback-rate",
                                clip.id
                            ),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                    if clip.fade_in.is_some() || clip.fade_out.is_some() {
                        diags.push(TimelineDiagnostic {
                            code: "FC1807".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "Clip '{}' combines speed curve/reverse with audio fades",
                                clip.id
                            ),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                }
                if let Some(ref anchor) = clip.anchor_start
                    && let Err(e) = WordAnchor::parse(anchor)
                {
                    diags.push(TimelineDiagnostic {
                        code: "FC1701".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: e.to_string(),
                        target_id: Some(clip.id.clone()),
                    });
                }
                if let Some(ref anchor_end) = clip.anchor_end
                    && let Err(e) = WordAnchor::parse(anchor_end)
                {
                    diags.push(TimelineDiagnostic {
                        code: "FC1701".to_string(),
                        severity: DiagnosticSeverity::Error,
                        message: e.to_string(),
                        target_id: Some(clip.id.clone()),
                    });
                }
                if let Some(raw_overrides) =
                    overrides_and_manifests::extract_clip_overrides_raw(clip)
                {
                    let (_, ov_diags) =
                        overrides_and_manifests::parse_and_validate_canvas_overrides(
                            &raw_overrides,
                            Some(&clip.id),
                        );
                    diags.extend(ov_diags);
                }
                for fx in &clip.effects {
                    if !effect_exists(&fx.effect_type) {
                        diags.push(TimelineDiagnostic {
                            code: "FC2301".to_string(),
                            severity: DiagnosticSeverity::Error,
                            message: format!(
                                "Unregistered effect '{}' on clip '{}'",
                                fx.effect_type, clip.id
                            ),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                }
            }

            if Some(&track.id) == self.main_magnet_track_id.as_ref() {
                let mut expected = 0.0;
                for clip in &sorted {
                    if (clip.start - expected).abs() > 1e-3 {
                        diags.push(TimelineDiagnostic {
                            code: "FC1127".to_string(),
                            severity: DiagnosticSeverity::Warning,
                            message: format!(
                                "Main magnetic track '{}' has gap before clip '{}' ({:.2}s vs {:.2}s)",
                                track.id, clip.id, clip.start, expected
                            ),
                            target_id: Some(clip.id.clone()),
                        });
                    }
                    expected = clip.end();
                }
            }
        }

        for tr in &self.transitions {
            if !effect_exists(&tr.transition_type) {
                diags.push(TimelineDiagnostic {
                    code: "FC2301".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!("Unregistered transition '{}'", tr.transition_type),
                    target_id: Some(tr.id.clone()),
                });
            }
            if !clip_ids.contains_key(&tr.from) || !clip_ids.contains_key(&tr.to) {
                diags.push(TimelineDiagnostic {
                    code: "FC2304".to_string(),
                    severity: DiagnosticSeverity::Error,
                    message: format!(
                        "Transition '{}' references missing clip '{}' or '{}'",
                        tr.id, tr.from, tr.to
                    ),
                    target_id: Some(tr.id.clone()),
                });
            }
        }
        diags.extend(
            overrides_and_manifests::validate_no_timeline_references_with_archived(
                self,
                project_manifest,
                archived_sequences,
            ),
        );
        diags.extend(protocol_diagnostics::validate_document_protocol_rules(
            self,
            &mut effect_exists,
        ));
        diags
    }

    /// Serializes this timeline into canonical Protocol v2 HTML5 (`timelines/<name>.html`),
    /// always writing full closing tags (`</video>`, `</audio>`, `</div>`) per FC1008/FC1120.
    pub fn to_html(&self) -> String {
        let mut ir_doc = self.clone();
        for track in &mut ir_doc.tracks {
            for clip in &mut track.clips {
                if let Some(style) = clip.style.as_deref() {
                    clip.style = overrides_and_manifests::strip_all_overrides_from_style(style);
                }
            }
        }

        let mut out = String::with_capacity(4096);
        out.push_str("<!DOCTYPE html>\n<html>\n<head>\n  <meta charset=\"utf-8\">\n");
        out.push_str(&format!(
            "  <meta name=\"fc-format-version\" content=\"{}\">\n",
            self.format_version
        ));
        out.push_str(&format!(
            "  <meta name=\"fc-fps\" content=\"{}\">\n",
            self.fps
        ));
        out.push_str(&format!("  <title>{}</title>\n", escape_html(&self.title)));
        out.push_str(&format!(
            "  <script type=\"application/json\" id=\"viva-ir\">{}</script>\n",
            serde_json::to_string(&ir_doc)
                .unwrap_or_default()
                .replace("</script>", "<\\/script>")
        ));
        out.push_str("</head>\n<body>\n");

        out.push_str(&format!(
            "  <main id=\"{}\" data-composition-id=\"{}\" data-width=\"{}\" data-height=\"{}\" data-start=\"0\" data-duration=\"{:.3}\"",
            escape_attr(&self.id),
            escape_attr(&self.composition_id),
            self.width,
            self.height,
            self.duration
        ));
        if let Some(ref magnet) = self.main_magnet_track_id {
            out.push_str(&format!(
                " data-flova-main-magnet=\"{}\"",
                escape_attr(magnet)
            ));
        }
        if !self.transitions.is_empty() {
            let json = serde_json::json!({ "version": 1, "items": self.transitions });
            out.push_str(&format!(
                " data-fc-transitions='{}'",
                escape_single_quoted(&json.to_string())
            ));
        }
        if !self.markers.is_empty() {
            let json = serde_json::json!({ "version": 1, "items": self.markers });
            out.push_str(&format!(
                " data-fc-markers='{}'",
                escape_single_quoted(&json.to_string())
            ));
        }
        out.push_str(">\n");

        for track in &self.tracks {
            out.push_str(&format!(
                "    <section id=\"{}\" data-fc-track-name=\"{}\"",
                escape_attr(&track.id),
                escape_attr(&track.name)
            ));
            if track.hidden {
                out.push_str(" data-fc-hidden");
            }
            if track.muted {
                out.push_str(" data-fc-muted");
            }
            if track.locked {
                out.push_str(" data-fc-locked");
            }
            if !track.duck_spans.is_empty() {
                let duck = serde_json::json!({ "version": 1, "spans": track.duck_spans });
                out.push_str(&format!(
                    " data-fc-duck='{}'",
                    escape_single_quoted(&duck.to_string())
                ));
            }
            out.push_str(">\n");

            for clip in &track.clips {
                let common = format_common_clip_attrs(clip);
                match &clip.kind {
                    ClipKind::Video {
                        src,
                        media_start,
                        muted,
                    } => {
                        let mute_attr = if *muted { " muted" } else { "" };
                        out.push_str(&format!(
                            "      <video id=\"{}\" class=\"clip\" src=\"{}\" data-media-start=\"{:.3}\"{}{} playsinline></video>\n",
                            escape_attr(&clip.id),
                            escape_attr(src),
                            media_start,
                            common,
                            mute_attr
                        ));
                    }
                    ClipKind::Image { src } => {
                        out.push_str(&format!(
                            "      <img id=\"{}\" class=\"clip\" src=\"{}\"{}>\n",
                            escape_attr(&clip.id),
                            escape_attr(src),
                            common
                        ));
                    }
                    ClipKind::Audio { src, media_start } => {
                        out.push_str(&format!(
                            "      <audio id=\"{}\" class=\"clip\" src=\"{}\" data-media-start=\"{:.3}\"{}></audio>\n",
                            escape_attr(&clip.id),
                            escape_attr(src),
                            media_start,
                            common
                        ));
                    }
                    ClipKind::Component {
                        composition_src,
                        backend,
                        playback_start,
                        variables,
                    } => {
                        let vars_json =
                            serde_json::to_string(variables).unwrap_or_else(|_| "{}".into());
                        out.push_str(&format!(
                            "      <div id=\"{}\" class=\"clip\" data-composition-src=\"{}\" data-fc-backend=\"{}\" data-playback-start=\"{:.3}\" data-variable-values='{}'{}></div>\n",
                            escape_attr(&clip.id),
                            escape_attr(composition_src),
                            backend.as_str(),
                            playback_start,
                            escape_single_quoted(&vars_json),
                            common
                        ));
                    }
                }
            }
            out.push_str("    </section>\n");
        }
        out.push_str("  </main>\n</body>\n</html>\n");
        out
    }

    /// Parses a Protocol v2 HTML5 timeline file, supporting both Viva's canonical embedded IR and
    /// hand-edited / Agent-edited HTML `<main><section><video|audio|img|div>` elements.
    pub fn from_html(html: &str) -> Result<Self> {
        // Check for self-closed non-void tags per FC1008 / FC1120 first
        check_self_closed_non_void_tags_fc1008(html)?;

        // Parse DOM directly so external Agent HTML edits always take authority over cached IR
        if let Some(parsed) = parse_dom_timeline(html)? {
            return Ok(parsed);
        }

        if let Some(ir_start) = html.find("<script type=\"application/json\" id=\"viva-ir\">") {
            let after =
                &html[ir_start + "<script type=\"application/json\" id=\"viva-ir\">".len()..];
            if let Some(ir_end) = after.find("</script>") {
                let json = after[..ir_end].replace("<\\/script>", "</script>");
                return Ok(serde_json::from_str(&json)?);
            }
        }
        bail!("FC1001: Could not locate <main data-composition-id=...> in timeline HTML")
    }

    /// Computes a deterministic SHA-256 `bundleHash` for sealing preview & export.
    pub fn seal_bundle_hash(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.to_html().as_bytes());
        format!("bnd_{}", hex::encode(hasher.finalize()))
    }
}

fn is_tag_name_delimiter(byte: Option<u8>) -> bool {
    matches!(byte, Some(b'/' | b'>' | b' ' | b'\t' | b'\n' | b'\r'))
}

fn check_self_closed_non_void_tags_fc1008(html: &str) -> Result<()> {
    let lower = html.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut idx = 0;

    while let Some(lt_rel) = lower[idx..].find('<') {
        let lt = idx + lt_rel;
        if lower[lt..].starts_with("<!--") {
            if let Some(end_c) = lower[lt + 4..].find("-->") {
                idx = lt + 4 + end_c + 3;
                continue;
            }
            break;
        }

        let Some(tag_len) = find_tag_close(&html[lt..]) else {
            break;
        };
        let open_tag = &html[lt..lt + tag_len + 1];
        idx = lt + tag_len + 1;

        if lower[lt..].starts_with("<script")
            && is_tag_name_delimiter(bytes.get(lt + "<script".len()).copied())
        {
            if !open_tag.ends_with("/>") {
                if let Some(end_s) = lower[idx..].find("</script>") {
                    idx += end_s + "</script>".len();
                } else {
                    break;
                }
            }
            continue;
        }

        if lower[lt..].starts_with("<style")
            && is_tag_name_delimiter(bytes.get(lt + "<style".len()).copied())
        {
            if !open_tag.ends_with("/>") {
                if let Some(end_s) = lower[idx..].find("</style>") {
                    idx += end_s + "</style>".len();
                } else {
                    break;
                }
            }
            continue;
        }

        for prefix in ["<video", "<audio", "<div"] {
            if lower[lt..].starts_with(prefix)
                && is_tag_name_delimiter(bytes.get(lt + prefix.len()).copied())
                && open_tag.ends_with("/>")
            {
                bail!("FC1008: Self-closed non-void tag in timeline HTML: {open_tag}");
            }
        }
    }
    Ok(())
}

fn format_common_clip_attrs(clip: &Clip) -> String {
    let mut s = format!(
        " data-start=\"{:.3}\" data-duration=\"{:.3}\"",
        clip.start, clip.duration
    );
    if let Some(ref lbl) = clip.label {
        s.push_str(&format!(" data-fc-label=\"{}\"", escape_attr(lbl)));
    }
    if let Some(rate) = clip.playback_rate {
        s.push_str(&format!(" data-playback-rate=\"{:.3}\"", rate));
    }
    if let Some(vol) = clip.volume {
        s.push_str(&format!(" data-volume=\"{:.3}\"", vol));
    }
    if let Some(fi) = clip.fade_in {
        s.push_str(&format!(" data-fade-in=\"{:.3}\"", fi));
    }
    if let Some(fo) = clip.fade_out {
        s.push_str(&format!(" data-fade-out=\"{:.3}\"", fo));
    }
    if clip.disabled {
        s.push_str(" data-fc-disabled");
    }
    if let Some(ref lg) = clip.link_group {
        s.push_str(&format!(" data-flova-link=\"{}\"", escape_attr(lg)));
    }
    if let Some(ref anc) = clip.anchor_start {
        s.push_str(&format!(" data-fc-anchor=\"{}\"", escape_attr(anc)));
    }
    if let Some(ref anc_end) = clip.anchor_end {
        s.push_str(&format!(" data-fc-anchor-end=\"{}\"", escape_attr(anc_end)));
    }
    if let Some(ref sc) = clip.speed_curve
        && let Ok(j) = serde_json::to_string(sc)
    {
        s.push_str(&format!(" data-fc-speed='{}'", escape_single_quoted(&j)));
    }
    if let Some(ref env) = clip.volume_envelope
        && let Ok(j) = serde_json::to_string(env)
    {
        s.push_str(&format!(
            " data-fc-volume-envelope='{}'",
            escape_single_quoted(&j)
        ));
    }
    if !clip.effects.is_empty() {
        let j = serde_json::json!({ "version": 1, "nodes": clip.effects });
        s.push_str(&format!(
            " data-fc-effects='{}'",
            escape_single_quoted(&j.to_string())
        ));
    }
    if let Some(ref st) = clip.style {
        let (clean_css, raw_overrides) = overrides_and_manifests::strip_overrides_from_style(st);
        if let Some(css) = clean_css {
            s.push_str(&format!(" style=\"{}\"", escape_attr(&css)));
        }
        if let Some(ov) = raw_overrides {
            s.push_str(&format!(
                " data-fc-overrides='{}'",
                escape_single_quoted(&ov)
            ));
        }
    }
    s
}

fn parse_dom_timeline(html: &str) -> Result<Option<TimelineDocument>> {
    let Some(main_pos) = html.find("<main ") else {
        return Ok(None);
    };
    let Some(main_tag_end) = find_tag_close(&html[main_pos..]) else {
        return Ok(None);
    };
    let main_open = &html[main_pos..main_pos + main_tag_end + 1];
    let main_attrs = parse_attrs(main_open);
    let Some(comp_id) = main_attrs.get("data-composition-id").cloned() else {
        return Ok(None);
    };

    let title = extract_between(html, "<title>", "</title>")
        .map(unescape_html)
        .unwrap_or_else(|| "Untitled Timeline".to_string());
    let fps = extract_meta_content(html, "fc-fps")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(30);
    let format_version = extract_meta_content(html, "fc-format-version")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(2);

    let transitions = main_attrs
        .get("data-fc-transitions")
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
        .and_then(|v| v.get("items").cloned())
        .and_then(|items| serde_json::from_value::<Vec<TransitionItem>>(items).ok())
        .unwrap_or_default();

    let markers = main_attrs
        .get("data-fc-markers")
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
        .and_then(|v| v.get("items").cloned())
        .and_then(|items| serde_json::from_value::<Vec<MarkerItem>>(items).ok())
        .unwrap_or_default();

    let main_body_start = main_pos + main_tag_end + 1;
    let main_body_end = html[main_body_start..]
        .find("</main>")
        .map(|i| main_body_start + i)
        .unwrap_or(html.len());
    let body = &html[main_body_start..main_body_end];

    let mut tracks = Vec::new();
    let mut cursor = 0;
    while let Some(sec_rel) = body[cursor..].find("<section ") {
        let sec_pos = cursor + sec_rel;
        let Some(sec_open_len) = find_tag_close(&body[sec_pos..]) else {
            break;
        };
        let sec_open = &body[sec_pos..sec_pos + sec_open_len + 1];
        let sec_attrs = parse_attrs(sec_open);
        let sec_body_start = sec_pos + sec_open_len + 1;
        let Some(sec_close_rel) = body[sec_body_start..].find("</section>") else {
            break;
        };
        let sec_body = &body[sec_body_start..sec_body_start + sec_close_rel];
        cursor = sec_body_start + sec_close_rel + "</section>".len();

        let id = sec_attrs
            .get("id")
            .cloned()
            .unwrap_or_else(|| format!("track-{}", tracks.len() + 1));
        let name = sec_attrs
            .get("data-fc-track-name")
            .cloned()
            .unwrap_or_else(|| id.clone());
        let duck_spans = sec_attrs
            .get("data-fc-duck")
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
            .and_then(|v| v.get("spans").cloned())
            .and_then(|s| serde_json::from_value::<Vec<VoiceDuckSpan>>(s).ok())
            .unwrap_or_default();

        let clips = parse_section_clips(sec_body)?;
        tracks.push(Track {
            id,
            name,
            hidden: sec_attrs.contains_key("data-fc-hidden"),
            muted: sec_attrs.contains_key("data-fc-muted"),
            locked: sec_attrs.contains_key("data-fc-locked"),
            duck_spans,
            clips,
        });
    }

    Ok(Some(TimelineDocument {
        id: main_attrs
            .get("id")
            .cloned()
            .unwrap_or_else(|| "film".into()),
        composition_id: comp_id,
        title,
        format_version,
        fps,
        width: main_attrs
            .get("data-width")
            .and_then(|v| v.parse().ok())
            .unwrap_or(1920),
        height: main_attrs
            .get("data-height")
            .and_then(|v| v.parse().ok())
            .unwrap_or(1080),
        duration: main_attrs
            .get("data-duration")
            .and_then(|v| v.parse().ok())
            .unwrap_or(10.0),
        main_magnet_track_id: main_attrs.get("data-flova-main-magnet").cloned(),
        transitions,
        markers,
        tracks,
    }))
}

fn parse_section_clips(sec_body: &str) -> Result<Vec<Clip>> {
    let mut clips = Vec::new();
    let mut idx = 0;
    while let Some(lt_rel) = sec_body[idx..].find('<') {
        let lt = idx + lt_rel;
        if sec_body[lt..].starts_with("</") || sec_body[lt..].starts_with("<!--") {
            if let Some(gt) = sec_body[lt..].find('>') {
                idx = lt + gt + 1;
                continue;
            }
            break;
        }
        let Some(tag_len) = find_tag_close(&sec_body[lt..]) else {
            break;
        };
        let open_tag = &sec_body[lt..lt + tag_len + 1];
        idx = lt + tag_len + 1;

        let tag_name = open_tag[1..]
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches('>');
        if !matches!(tag_name, "video" | "audio" | "img" | "div") {
            continue;
        }
        let attrs = parse_attrs(open_tag);
        let id = attrs
            .get("id")
            .cloned()
            .unwrap_or_else(|| format!("clip-{}", clips.len() + 1));
        let start = attrs
            .get("data-start")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        let duration = attrs
            .get("data-duration")
            .and_then(|v| v.parse().ok())
            .unwrap_or(3.0);
        let effects = attrs
            .get("data-fc-effects")
            .and_then(|raw| serde_json::from_str::<EffectChain>(raw).ok())
            .map(|c| c.nodes)
            .unwrap_or_default();
        let speed_curve = attrs
            .get("data-fc-speed")
            .and_then(|raw| serde_json::from_str::<SpeedCurve>(raw).ok());
        let volume_envelope = attrs
            .get("data-fc-volume-envelope")
            .and_then(|raw| serde_json::from_str::<VolumeEnvelope>(raw).ok());

        let kind = match tag_name {
            "video" => ClipKind::Video {
                src: attrs.get("src").cloned().unwrap_or_default(),
                media_start: attrs
                    .get("data-media-start")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0.0),
                muted: attrs.contains_key("muted"),
            },
            "img" => ClipKind::Image {
                src: attrs.get("src").cloned().unwrap_or_default(),
            },
            "audio" => ClipKind::Audio {
                src: attrs.get("src").cloned().unwrap_or_default(),
                media_start: attrs
                    .get("data-media-start")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0.0),
            },
            "div" => {
                let backend = attrs
                    .get("data-fc-backend")
                    .and_then(|b| ComponentBackend::parse(b))
                    .unwrap_or(ComponentBackend::Native);
                let variables = attrs
                    .get("data-variable-values")
                    .and_then(|raw| serde_json::from_str(raw).ok())
                    .unwrap_or_default();
                ClipKind::Component {
                    composition_src: attrs
                        .get("data-composition-src")
                        .cloned()
                        .unwrap_or_default(),
                    backend,
                    playback_start: attrs
                        .get("data-playback-start")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0.0),
                    variables,
                }
            }
            _ => unreachable!(),
        };

        clips.push(Clip {
            id,
            label: attrs.get("data-fc-label").cloned(),
            start,
            duration,
            playback_rate: attrs.get("data-playback-rate").and_then(|v| v.parse().ok()),
            volume: attrs.get("data-volume").and_then(|v| v.parse().ok()),
            fade_in: attrs.get("data-fade-in").and_then(|v| v.parse().ok()),
            fade_out: attrs.get("data-fade-out").and_then(|v| v.parse().ok()),
            disabled: attrs.contains_key("data-fc-disabled"),
            link_group: attrs.get("data-flova-link").cloned(),
            anchor_start: attrs.get("data-fc-anchor").cloned(),
            anchor_end: attrs.get("data-fc-anchor-end").cloned(),
            speed_curve,
            volume_envelope,
            effects,
            style: overrides_and_manifests::merge_style_and_overrides(
                attrs.get("style").cloned(),
                attrs.get("data-fc-overrides").cloned(),
            ),
            kind,
        });
    }
    Ok(clips)
}

/// Content-addressed immutable snapshot store (Git-pack style revision history under `.viva/revisions/`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevisionRecord {
    pub revision_id: String,
    pub message: String,
    pub timestamp_unix: u64,
    pub bundle_hash: String,
    pub timeline_html: String,
}

pub struct ProjectWorkspace {
    pub root: PathBuf,
}

impl ProjectWorkspace {
    pub fn init_or_open(root: impl AsRef<Path>, title: &str) -> Result<Self> {
        Self::init_or_open_with_seed(root, title, true)
    }

    /// Initializes a clean zero-clip workspace when `source/timelines/landscape-main.html` does
    /// not yet exist, or opens an existing workspace on disk without altering its timeline.
    pub fn init_empty_or_open(root: impl AsRef<Path>, title: &str) -> Result<Self> {
        Self::init_or_open_with_seed(root, title, false)
    }

    fn init_or_open_with_seed(
        root: impl AsRef<Path>,
        title: &str,
        seed_demo: bool,
    ) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let source_dir = root.join("source");
        let timelines_dir = source_dir.join("timelines");
        let components_dir = source_dir.join("components");
        let outputs_dir = root.join("outputs");
        let revisions_dir = root.join(".viva").join("revisions");
        for d in [
            &timelines_dir,
            &components_dir,
            &outputs_dir,
            &revisions_dir,
        ] {
            fs::create_dir_all(d)?;
        }

        let entry_file = source_dir.join("flova.html");
        let default_tl = timelines_dir.join("landscape-main.html");
        if !default_tl.exists() {
            let doc = if seed_demo {
                TimelineDocument::default_demo(title)
            } else {
                TimelineDocument::empty_default(title)
            };
            fs::write(&default_tl, doc.to_html())?;
        }
        if !entry_file.exists() {
            let entry_html = format!(
                "<!DOCTYPE html>\n<html>\n<head>\n  <meta charset=\"utf-8\">\n  <meta name=\"fc-format-version\" content=\"2\">\n  <title>{}</title>\n</head>\n<body>\n  <main data-fc-project=\"proj_viva_main\">\n    <a data-fc-timeline id=\"seq_main\" href=\"timelines/landscape-main.html\" data-fc-default>横屏主成片 16:9</a>\n  </main>\n</body>\n</html>\n",
                escape_html(title)
            );
            fs::write(&entry_file, entry_html)?;
        }

        let ws = Self { root };
        if ws.list_revisions()?.is_empty() {
            let doc = ws.load_active_timeline()?;
            let _ = ws.save_revision(&doc, "Initial project snapshot")?;
        }
        Ok(ws)
    }

    pub fn active_timeline_path(&self) -> PathBuf {
        if let Ok(manifest) = self.load_manifest()
            && let Some(seq) = manifest
                .sequences
                .iter()
                .find(|s| s.is_default)
                .or_else(|| manifest.sequences.first())
        {
            return self.root.join("source").join(&seq.href);
        }
        self.root.join("source/timelines/landscape-main.html")
    }

    pub fn load_manifest(&self) -> Result<ProjectManifest> {
        let manifest_path = self.root.join("source/flova.html");
        let html = fs::read_to_string(&manifest_path)
            .with_context(|| format!("Failed to read {}", manifest_path.display()))?;
        overrides_and_manifests::parse_project_manifest_html(&html)
    }

    pub fn save_manifest(&self, manifest: &ProjectManifest) -> Result<()> {
        let manifest_path = self.root.join("source/flova.html");
        let archived = fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|raw| overrides_and_manifests::parse_archived_sequences_html(&raw).ok())
            .unwrap_or_default();
        let html =
            overrides_and_manifests::write_project_manifest_html_with_archived(manifest, &archived);
        fs::write(&manifest_path, html)?;
        Ok(())
    }

    pub fn manage_sequences(&self, action: SequenceAction) -> Result<ProjectManifest> {
        overrides_and_manifests::manage_sequences(self, action)
    }

    fn collect_workspace_pack_files(&self) -> Result<BTreeMap<String, Vec<u8>>> {
        let mut files = BTreeMap::new();
        git_pack::collect_dir_files_recursive(&self.root, &self.root.join("source"), &mut files)?;
        for doc_name in [DESIGN_DOC_FILENAME, AGENTS_DOC_FILENAME] {
            let doc_path = self.root.join(doc_name);
            if doc_path.is_file() {
                files.insert(doc_name.to_string(), fs::read(&doc_path)?);
            }
        }
        for doc_dir in ["docs", "skills"] {
            let dir_path = self.root.join(doc_dir);
            if dir_path.is_dir() {
                git_pack::collect_dir_files_recursive(&self.root, &dir_path, &mut files)?;
            }
        }
        Ok(files)
    }

    /// Exports `source/` (plus optional project editing docs like `DESIGN.md`, `AGENTS.md`,
    /// `docs/`, and `skills/` when present) as an immutable Git `PACK` v2 binary bundle with
    /// FIPS 180-4 SHA-1 pack checksum trailer.
    pub fn export_git_pack(&self, message: &str) -> Result<Vec<u8>> {
        let files = self.collect_workspace_pack_files()?;
        git_pack::pack_project_files(&files, message)
    }

    /// Exports `source/` (plus optional project editing docs when present) into a `.pack` file on
    /// disk and returns its cryptographic summary in a single pass without redundant zlib
    /// decompression.
    pub fn export_git_pack_file(
        &self,
        out_path: impl AsRef<Path>,
        message: &str,
    ) -> Result<GitPackSummary> {
        let files = self.collect_workspace_pack_files()?;
        let (pack_bytes, summary) = git_pack::pack_project_files_with_summary(&files, message, 0)?;
        if let Some(parent) = out_path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_path.as_ref(), &pack_bytes)?;
        Ok(summary)
    }

    /// Verifies and imports an immutable Git `PACK` v2 bundle into this workspace in a single
    /// decompression pass.
    pub fn import_git_pack(&self, pack_bytes: &[u8]) -> Result<GitPackImportReport> {
        let unpacked = git_pack::unpack_project_files(pack_bytes)?;
        let mut restored_files = Vec::with_capacity(unpacked.files.len());

        for (rel_path, content) in &unpacked.files {
            git_pack::validate_pack_rel_path(rel_path)?;
            let target = self.root.join(rel_path);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&target, content)?;
            restored_files.push(rel_path.clone());
        }

        Ok(GitPackImportReport {
            pack_checksum_sha1: unpacked.pack_checksum_sha1,
            message: unpacked.manifest.message,
            restored_files,
            object_count: unpacked.object_count,
        })
    }

    /// Reads, cryptographically verifies, and imports a `.pack` file from disk.
    pub fn import_git_pack_file(&self, pack_path: impl AsRef<Path>) -> Result<GitPackImportReport> {
        let bytes = fs::read(pack_path.as_ref())
            .with_context(|| format!("Failed to read Git PACK {}", pack_path.as_ref().display()))?;
        self.import_git_pack(&bytes)
    }

    pub fn load_active_timeline(&self) -> Result<TimelineDocument> {
        let p = self.active_timeline_path();
        let html = fs::read_to_string(&p)
            .with_context(|| format!("Failed to read timeline {}", p.display()))?;
        TimelineDocument::from_html(&html)
    }

    /// Loads the active timeline and runs workspace-aware validation (`validate_in_workspace`),
    /// enforcing static `FC1xxx`/`FC2xxx` rules plus on-disk component `manifest.json` checks
    /// (`FC2008`–`FC2010`, `FC2032`–`FC2036`) and `source/flova.html` `FC2016` sequence checks.
    pub fn validate_active_timeline<F: Fn(&str) -> bool>(
        &self,
        effect_exists: F,
    ) -> Result<Vec<TimelineDiagnostic>> {
        let doc = self.load_active_timeline()?;
        Ok(doc.validate_in_workspace(&self.root, effect_exists))
    }

    pub fn write_active_timeline(
        &self,
        doc: &TimelineDocument,
        commit_msg: &str,
    ) -> Result<RevisionRecord> {
        let html = doc.to_html();
        fs::write(self.active_timeline_path(), &html)?;
        self.save_revision(doc, commit_msg)
    }

    pub fn save_revision(&self, doc: &TimelineDocument, message: &str) -> Result<RevisionRecord> {
        let html = doc.to_html();
        let bundle_hash = doc.seal_bundle_hash();
        tracing::debug!(
            project_root = %self.root.display(),
            bundle_hash = %bundle_hash,
            message = %message,
            "Persisting timeline revision snapshot"
        );
        let rev_dir = self.root.join(".viva/revisions");
        fs::create_dir_all(&rev_dir)?;

        let mut max_existing_seq = 0u64;
        let mut max_existing_ms = 0u128;
        for entry in fs::read_dir(&rev_dir)?.filter_map(|e| e.ok()) {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            if let Some(fname) = path.file_name().and_then(|s| s.to_str()) {
                let meta = parse_revision_filename(fname);
                max_existing_ms = max_existing_ms.max(meta.timestamp_ms);
                if let Some(seq) = meta.seq {
                    max_existing_seq = max_existing_seq.max(seq);
                }
            }
        }

        let next_seq = max_existing_seq.saturating_add(1);
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let unix_ms = now_ms.max(max_existing_ms);
        let timestamp_unix = (unix_ms / 1000) as u64;

        let mut h = Sha256::new();
        h.update(bundle_hash.as_bytes());
        h.update(unix_ms.to_le_bytes());
        h.update(next_seq.to_le_bytes());
        h.update(message.as_bytes());
        let rev_id = format!("rev_{}", &hex::encode(h.finalize())[..12]);
        let rec = RevisionRecord {
            revision_id: rev_id.clone(),
            message: message.to_string(),
            timestamp_unix,
            bundle_hash,
            timeline_html: html,
        };
        fs::write(
            rev_dir.join(format!("{unix_ms:015}_{next_seq:06}_{rev_id}.json")),
            serde_json::to_vec_pretty(&rec)?,
        )?;
        Ok(rec)
    }

    pub fn list_revisions(&self) -> Result<Vec<RevisionRecord>> {
        Ok(self
            .list_revision_entries()?
            .into_iter()
            .map(|(_, rec)| rec)
            .collect())
    }

    /// Deletes all revision snapshots strictly newer than `keep_through_revision_id`, returning
    /// the number of removed revision files (used to discard redo history when a new edit occurs
    /// after undoing).
    pub fn truncate_revisions_after(&self, keep_through_revision_id: &str) -> Result<usize> {
        let entries = self.list_revision_entries()?;
        let keep_idx = entries
            .iter()
            .rposition(|(_, rec)| rec.revision_id == keep_through_revision_id)
            .ok_or_else(|| anyhow::anyhow!("Revision '{keep_through_revision_id}' not found"))?;

        let mut removed = 0usize;
        for (path, _) in &entries[keep_idx + 1..] {
            fs::remove_file(path)
                .with_context(|| format!("Failed to remove revision {}", path.display()))?;
            removed += 1;
        }
        Ok(removed)
    }

    pub fn restore_revision(&self, revision_id: &str) -> Result<TimelineDocument> {
        let revs = self.list_revisions()?;
        let rec = revs
            .into_iter()
            .find(|r| r.revision_id == revision_id)
            .ok_or_else(|| anyhow::anyhow!("Revision '{revision_id}' not found"))?;
        let doc = TimelineDocument::from_html(&rec.timeline_html)?;
        fs::write(self.active_timeline_path(), &rec.timeline_html)?;
        Ok(doc)
    }

    fn list_revision_entries(&self) -> Result<Vec<(PathBuf, RevisionRecord)>> {
        let rev_dir = self.root.join(".viva/revisions");
        if !rev_dir.exists() {
            return Ok(vec![]);
        }
        let mut paths: Vec<PathBuf> = fs::read_dir(rev_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        paths.sort_by(|a, b| {
            let fa = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
            let fb = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
            let ka = parse_revision_filename(fa);
            let kb = parse_revision_filename(fb);
            ka.timestamp_ms
                .cmp(&kb.timestamp_ms)
                .then_with(|| ka.seq.unwrap_or(0).cmp(&kb.seq.unwrap_or(0)))
                .then_with(|| ka.file_name.cmp(kb.file_name))
        });
        let mut out = Vec::with_capacity(paths.len());
        for p in paths {
            if let Ok(bytes) = fs::read(&p)
                && let Ok(rec) = serde_json::from_slice::<RevisionRecord>(&bytes)
            {
                out.push((p, rec));
            }
        }
        Ok(out)
    }
}

struct RevisionFileMeta<'a> {
    timestamp_ms: u128,
    seq: Option<u64>,
    file_name: &'a str,
}

fn parse_revision_filename(file_name: &str) -> RevisionFileMeta<'_> {
    let stem = file_name.strip_suffix(".json").unwrap_or(file_name);
    if let Some((first, rest)) = stem.split_once('_')
        && !first.is_empty()
        && first.bytes().all(|b| b.is_ascii_digit())
        && let Ok(ts) = first.parse::<u128>()
    {
        if let Some((second, third)) = rest.split_once('_')
            && !second.is_empty()
            && !third.is_empty()
            && second.bytes().all(|b| b.is_ascii_digit())
            && let Ok(seq) = second.parse::<u64>()
        {
            return RevisionFileMeta {
                timestamp_ms: ts,
                seq: Some(seq),
                file_name,
            };
        }
        // Backward-compatible legacy `{unix_sec:012}_{rev_id}.json` naming.
        return RevisionFileMeta {
            timestamp_ms: ts.saturating_mul(1000),
            seq: None,
            file_name,
        };
    }
    RevisionFileMeta {
        timestamp_ms: 0,
        seq: None,
        file_name,
    }
}

enum ComponentManifestStatus {
    Found {
        comp_dir: PathBuf,
        manifest_path: PathBuf,
    },
    MissingManifest {
        comp_dir: PathBuf,
    },
    NotOnDisk,
}

fn resolve_component_manifest_status(
    project_root: &Path,
    composition_src: &str,
) -> ComponentManifestStatus {
    let norm = overrides_and_manifests::normalize_rel_path(composition_src);
    let rel_in_source = norm.strip_prefix("source/").unwrap_or(&norm);
    if !overrides_and_manifests::is_safe_relative_path(rel_in_source) {
        return ComponentManifestStatus::NotOnDisk;
    }
    let source_dir = project_root.join("source");
    let components_root = source_dir.join("components");
    let candidate = source_dir.join(rel_in_source);

    let start_dir = if candidate.is_dir() {
        Some(candidate.clone())
    } else {
        candidate.parent().map(Path::to_path_buf)
    };

    if let Some(ref start) = start_dir {
        let mut cur = start.as_path();
        while cur != source_dir.as_path() && cur.starts_with(&source_dir) {
            if cur == components_root.as_path() {
                break;
            }
            let manifest_path = cur.join("manifest.json");
            if manifest_path.is_file() {
                return ComponentManifestStatus::Found {
                    comp_dir: cur.to_path_buf(),
                    manifest_path,
                };
            }
            let Some(parent) = cur.parent() else {
                break;
            };
            cur = parent;
        }
    }

    if let Some(rest) = rel_in_source.strip_prefix("components/")
        && let Some(slug) = rest.split('/').next()
        && !slug.is_empty()
    {
        let slug_dir = components_root.join(slug);
        if slug_dir.is_dir() || candidate.is_file() {
            return ComponentManifestStatus::MissingManifest { comp_dir: slug_dir };
        }
    }

    ComponentManifestStatus::NotOnDisk
}

pub(crate) fn find_tag_close(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut quote: Option<u8> = None;
    for (i, &b) in bytes.iter().enumerate() {
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(i);
        }
    }
    None
}

pub(crate) fn parse_attrs(open_tag: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let inner = open_tag
        .trim_start_matches('<')
        .trim_end_matches('>')
        .trim_end_matches('/');
    let mut rest = inner;
    if let Some(ws) = rest.find(char::is_whitespace) {
        rest = &rest[ws..];
    } else {
        return map;
    }

    let bytes = rest.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let name_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        let name = rest[name_start..i].to_string();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let q = bytes[i];
                i += 1;
                let val_start = i;
                while i < bytes.len() && bytes[i] != q {
                    i += 1;
                }
                let val = unescape_html(&rest[val_start..i]);
                map.insert(name, val);
                if i < bytes.len() {
                    i += 1;
                }
            } else {
                let val_start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                map.insert(name, unescape_html(&rest[val_start..i]));
            }
        } else if !name.is_empty() {
            map.insert(name, String::new());
        }
    }
    map
}

pub(crate) fn extract_between<'a>(s: &'a str, open: &str, close: &str) -> Option<&'a str> {
    let start = s.find(open)? + open.len();
    let end = s[start..].find(close)? + start;
    Some(&s[start..end])
}

pub(crate) fn extract_meta_content(html: &str, meta_name: &str) -> Option<String> {
    let needle = format!("name=\"{meta_name}\"");
    let pos = html.find(&needle)?;
    let line_start = html[..pos].rfind('<')?;
    let len = find_tag_close(&html[line_start..])?;
    let attrs = parse_attrs(&html[line_start..line_start + len + 1]);
    attrs.get("content").cloned()
}

pub(crate) fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

pub(crate) fn escape_attr(s: &str) -> String {
    escape_html(s).replace('"', "&quot;")
}

pub(crate) fn escape_single_quoted(s: &str) -> String {
    s.replace('&', "&amp;").replace('\'', "&#39;")
}

pub(crate) fn unescape_html(s: &str) -> String {
    s.replace("&#39;", "'")
        .replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_timeline_html_roundtrip_and_magnet() {
        let mut doc = TimelineDocument::default_demo("Viva Test");
        let html = doc.to_html();
        let parsed = TimelineDocument::from_html(&html).expect("HTML parse failed");
        assert_eq!(parsed.tracks.len(), 4);
        assert_eq!(parsed.tracks[2].clips.len(), 3);
        assert_eq!(parsed.transitions.len(), 1);

        // Create a gap on main magnetic track and verify ripple compaction + paired move
        doc.tracks[2].clips[1].start = 8.0;
        doc.apply_main_track_magnet();
        assert!((doc.tracks[2].clips[1].start - 5.0).abs() < 1e-6);
        assert!((doc.tracks[2].clips[2].start - 11.5).abs() < 1e-6);

        let diags = doc.validate(|_| true);
        assert!(
            diags
                .iter()
                .all(|d| d.severity != DiagnosticSeverity::Error)
        );
    }

    #[test]
    fn test_rejects_self_closed_video_tag() {
        let bad = "<main data-composition-id=\"main\"><section id=\"v\"><video id=\"a\" src=\"x.mp4\" /></section></main>";
        let err = TimelineDocument::from_html(bad).unwrap_err().to_string();
        assert!(err.contains("FC1008"));
    }

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("viva-lib-{prefix}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_monotonic_revisions_sub_ms_ordering_legacy_compat_and_truncate() {
        let dir = unique_temp_dir("revs");
        let ws = ProjectWorkspace::init_or_open(&dir, "Rev Ordering Test").unwrap();

        // Remove the auto-created initial snapshot so we can test both legacy + exact 1..=20 ordering.
        let rev_dir = dir.join(".viva/revisions");
        for entry in fs::read_dir(&rev_dir).unwrap().flatten() {
            let _ = fs::remove_file(entry.path());
        }

        // Seed a legacy `{sec:012}_{rev_id}.json` revision from the past.
        let doc = ws.load_active_timeline().unwrap();
        let legacy = RevisionRecord {
            revision_id: "rev_legacy000001".into(),
            message: "Legacy snapshot 0".into(),
            timestamp_unix: 1_700_000_000,
            bundle_hash: doc.seal_bundle_hash(),
            timeline_html: doc.to_html(),
        };
        fs::write(
            rev_dir.join("001700000000_rev_legacy000001.json"),
            serde_json::to_vec_pretty(&legacy).unwrap(),
        )
        .unwrap();

        // Save 20 revisions in a tight sub-millisecond loop.
        let mut saved_ids = Vec::with_capacity(20);
        for i in 1..=20usize {
            let mut d = doc.clone();
            d.title = format!("Step {i}");
            let rec = ws.save_revision(&d, &format!("Edit #{i}")).unwrap();
            saved_ids.push(rec.revision_id);
        }

        let listed = ws.list_revisions().unwrap();
        assert_eq!(listed.len(), 21);
        assert_eq!(listed[0].revision_id, "rev_legacy000001");
        for i in 1..=20usize {
            assert_eq!(
                listed[i].message,
                format!("Edit #{i}"),
                "Revision at index {i} out of order"
            );
            assert_eq!(listed[i].revision_id, saved_ids[i - 1]);
        }

        // Truncate redo history after Edit #10 -> removes Edit #11..=#20 (10 files).
        let keep_id = &saved_ids[9];
        let removed = ws.truncate_revisions_after(keep_id).unwrap();
        assert_eq!(removed, 10);

        let after_trunc = ws.list_revisions().unwrap();
        assert_eq!(after_trunc.len(), 11);
        assert_eq!(after_trunc.last().unwrap().revision_id, *keep_id);
        assert_eq!(after_trunc.last().unwrap().message, "Edit #10");

        // Truncating after the latest revision is a no-op (0 removed); unknown ID errors.
        assert_eq!(ws.truncate_revisions_after(keep_id).unwrap(), 0);
        assert!(ws.truncate_revisions_after("rev_doesnotexist").is_err());

        // Saving a new revision after truncating sorts strictly after Edit #10.
        let mut branched = doc.clone();
        branched.title = "Branched Edit".into();
        let after_branch = ws
            .save_revision(&branched, "New branch after undo")
            .unwrap();
        let final_revs = ws.list_revisions().unwrap();
        assert_eq!(final_revs.len(), 12);
        assert_eq!(
            final_revs.last().unwrap().revision_id,
            after_branch.revision_id
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_validate_in_workspace_component_manifests_and_timeline_backend_fc2016() {
        let dir = unique_temp_dir("ws-validate");
        let ws = ProjectWorkspace::init_or_open(&dir, "Workspace Validation").unwrap();

        // 1. Valid reusable ComponentBackend::Timeline sub-composition under `components/sub/index.html`
        let sub_dir = dir.join("source/components/sub");
        fs::create_dir_all(&sub_dir).unwrap();
        fs::write(sub_dir.join("index.html"), "<!DOCTYPE html><div>sub</div>").unwrap();
        fs::write(
            sub_dir.join("manifest.json"),
            r#"{
                "id": "sub-comp",
                "name": "Reusable Sub-Composition",
                "version": 1,
                "backend": "timeline",
                "entry": "index.html",
                "duration": 4.0,
                "variables": {
                    "headline": { "type": "string", "required": true }
                },
                "resources": {
                    "complete": true,
                    "items": [
                        { "id": "res-index", "path": "index.html", "type": "html" }
                    ]
                }
            }"#,
        )
        .unwrap();

        // 2. Broken component manifest on disk triggering FC2008 (empty id) and FC2035 (remote resource path + bad sha256)
        let bad_dir = dir.join("source/components/broken");
        fs::create_dir_all(&bad_dir).unwrap();
        fs::write(
            bad_dir.join("manifest.json"),
            r#"{
                "id": "",
                "name": "Broken Comp",
                "version": 1,
                "backend": "web",
                "entry": "index.html",
                "resources": {
                    "complete": true,
                    "items": [
                        {
                            "id": "bad-remote",
                            "path": "https://example.com/font.woff2",
                            "type": "font",
                            "sha256": "invalid-digest"
                        }
                    ]
                }
            }"#,
        )
        .unwrap();

        let make_comp_clip =
            |id: &str,
             start: f64,
             src: &str,
             backend: ComponentBackend,
             vars: BTreeMap<String, serde_json::Value>| Clip {
                id: id.into(),
                label: None,
                start,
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
                    composition_src: src.into(),
                    backend,
                    playback_start: 0.0,
                    variables: vars,
                },
            };

        // Case A: valid ComponentBackend::Timeline under `components/sub/index.html` -> ZERO errors!
        let mut doc = TimelineDocument::default_demo("WS Validate");
        doc.tracks[0].clips = vec![make_comp_clip(
            "sub-ok",
            0.0,
            "components/sub/index.html",
            ComponentBackend::Timeline,
            BTreeMap::from([("headline".into(), serde_json::json!("Hello Sub"))]),
        )];
        fs::write(ws.active_timeline_path(), doc.to_html()).unwrap();
        let clean_diags = ws.validate_active_timeline(|_| true).unwrap();
        assert!(
            clean_diags
                .iter()
                .all(|d| d.severity != DiagnosticSeverity::Error),
            "Expected ComponentBackend::Timeline under components/sub/index.html to be valid, got: {clean_diags:?}"
        );

        // Case B: add broken manifest component + timeline reference `timelines/other.html`
        doc.tracks[0].clips.push(make_comp_clip(
            "broken-comp",
            3.0,
            "components/broken/index.html",
            ComponentBackend::Web,
            BTreeMap::new(),
        ));
        doc.tracks[0].clips.push(make_comp_clip(
            "bad-tl-ref",
            6.0,
            "timelines/other.html",
            ComponentBackend::Timeline,
            BTreeMap::new(),
        ));
        let diags = doc.validate_in_workspace(&dir, |_| true);
        let codes: std::collections::HashSet<&str> =
            diags.iter().map(|d| d.code.as_str()).collect();
        assert!(codes.contains("FC2008"), "Expected FC2008 in {diags:?}");
        assert!(codes.contains("FC2035"), "Expected FC2035 in {diags:?}");
        assert!(codes.contains("FC2016"), "Expected FC2016 in {diags:?}");

        // Case C: referencing `flova.html` also triggers FC2016
        doc.tracks[0].clips = vec![make_comp_clip(
            "bad-flova-ref",
            0.0,
            "flova.html",
            ComponentBackend::Web,
            BTreeMap::new(),
        )];
        let flova_diags = doc.validate_in_workspace(&dir, |_| true);
        assert!(
            flova_diags.iter().any(|d| d.code == "FC2016"),
            "Expected FC2016 for flova.html ref, got: {flova_diags:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_reconcile_word_anchors_updates_both_start_and_end_and_clean_viva_ir() {
        let mut doc = TimelineDocument::default_demo("Anchors and Clean IR");

        // Configure cap-1 with BOTH anchor_start (with +0.1 offset) and anchor_end.
        doc.tracks[1].clips[0].anchor_start = Some("asset:aroll-01#w:w1@+0.1".into());
        doc.tracks[1].clips[0].anchor_end = Some("asset:aroll-01#w:w5".into());
        // Configure cap-2 with only anchor_end resolving very close after start -> clamps to 0.04s.
        doc.tracks[1].clips[1].start = 5.0;
        doc.tracks[1].clips[1].duration = 3.0;
        doc.tracks[1].clips[1].anchor_start = None;
        doc.tracks[1].clips[1].anchor_end = Some("asset:aroll-01#w:w9".into());

        let mut word_times = HashMap::new();
        word_times.insert(("aroll-01".into(), "w1".into()), 1.2);
        word_times.insert(("aroll-01".into(), "w5".into()), 3.8);
        word_times.insert(("aroll-01".into(), "w9".into()), 5.01);

        let updated = doc.reconcile_word_anchors(&word_times);
        assert_eq!(updated, 2);
        // cap-1: start = 1.2 + 0.1 = 1.3, end = 3.8 -> duration = 2.5
        assert!((doc.tracks[1].clips[0].start - 1.3).abs() < 1e-6);
        assert!((doc.tracks[1].clips[0].duration - 2.5).abs() < 1e-6);
        // cap-2: start = 5.0, resolved_end = 5.01 -> clamped duration = 0.04
        assert!((doc.tracks[1].clips[1].start - 5.0).abs() < 1e-6);
        assert!((doc.tracks[1].clips[1].duration - 0.04).abs() < 1e-6);

        // Attach CSS style + CanvasOverrideSet and verify `<script id="viva-ir">` contains zero `--fc-overrides:`
        // while `from_html(doc.to_html())` round-trips `parse_clip_overrides` identically!
        let ov = CanvasOverrideSet {
            version: 1,
            x: Some(42.0),
            y: Some(18.0),
            scale_x: Some(-1.0),
            opacity: Some(0.75),
            ..Default::default()
        };
        doc.tracks[2].clips[0].style = Some("z-index: 2; border-radius: 8px".into());
        set_clip_overrides(&mut doc.tracks[2].clips[0], &ov).unwrap();

        // Also test a clip that has ONLY overrides (no regular CSS).
        doc.tracks[2].clips[1].style = None;
        set_clip_overrides(&mut doc.tracks[2].clips[1], &ov).unwrap();

        let html = doc.to_html();
        let ir_json = extract_between(
            &html,
            "<script type=\"application/json\" id=\"viva-ir\">",
            "</script>",
        )
        .expect("missing viva-ir script tag");
        assert!(
            !ir_json.contains("--fc-overrides:"),
            "viva-ir must not leak internal --fc-overrides pseudo-CSS: {ir_json}"
        );
        assert!(
            !ir_json.contains("data-fc-overrides:"),
            "viva-ir must not leak internal data-fc-overrides pseudo-CSS: {ir_json}"
        );
        let ir_doc: TimelineDocument = serde_json::from_str(ir_json).expect("valid viva-ir JSON");
        assert_eq!(
            ir_doc.tracks[2].clips[0].style.as_deref(),
            Some("z-index: 2; border-radius: 8px")
        );
        assert_eq!(ir_doc.tracks[2].clips[1].style, None);

        // Full HTML round-trip preserves BOTH clean CSS and CanvasOverrideSet via `data-fc-overrides`.
        let reparsed = TimelineDocument::from_html(&html).expect("from_html failed");
        assert_eq!(
            parse_clip_overrides(&reparsed.tracks[2].clips[0]).unwrap(),
            Some(ov.clone())
        );
        assert_eq!(
            parse_clip_overrides(&reparsed.tracks[2].clips[1]).unwrap(),
            Some(ov)
        );
        assert_eq!(
            overrides_and_manifests::strip_overrides_from_style(
                reparsed.tracks[2].clips[0].style.as_deref().unwrap()
            )
            .0
            .as_deref(),
            Some("z-index: 2; border-radius: 8px")
        );
    }

    #[test]
    fn test_reconcile_word_anchor_spans_aligns_end_to_word_end() {
        let mut doc = TimelineDocument::default_demo("Word Anchor Spans");

        // cap-1 spans from w1 (+0.1s) to the END of w5 (+0.05s).
        doc.tracks[1].clips[0].anchor_start = Some("asset:aroll-01#w:w1@+0.1".into());
        doc.tracks[1].clips[0].anchor_end = Some("asset:aroll-01#w:w5@+0.05".into());

        // cap-2 starts and ends on the SAME word w9 -> duration equals w9's length (0.65s)!
        doc.tracks[1].clips[1].start = 0.0;
        doc.tracks[1].clips[1].duration = 1.0;
        doc.tracks[1].clips[1].anchor_start = Some("asset:aroll-01#w:w9".into());
        doc.tracks[1].clips[1].anchor_end = Some("asset:aroll-01#w:w9".into());

        let mut word_spans = HashMap::new();
        word_spans.insert(("aroll-01".into(), "w1".into()), (1.0, 1.55));
        word_spans.insert(("aroll-01".into(), "w5".into()), (3.20, 4.10));
        word_spans.insert(("aroll-01".into(), "w9".into()), (5.00, 5.65));

        let updated = doc.reconcile_word_anchor_spans(&word_spans);
        assert_eq!(updated, 2);

        // cap-1: start = 1.0 + 0.1 = 1.10; end = 4.10 + 0.05 = 4.15 -> duration = 3.05 (NOT 3.20 - 1.10)
        assert!((doc.tracks[1].clips[0].start - 1.10).abs() < 1e-6);
        assert!((doc.tracks[1].clips[0].end() - 4.15).abs() < 1e-6);
        assert!((doc.tracks[1].clips[0].duration - 3.05).abs() < 1e-6);

        // cap-2: start = 5.00; end = 5.65 -> duration = 0.65
        assert!((doc.tracks[1].clips[1].start - 5.00).abs() < 1e-6);
        assert!((doc.tracks[1].clips[1].duration - 0.65).abs() < 1e-6);

        // Tiny span clamps to 0.04s minimum duration.
        word_spans.insert(("aroll-01".into(), "w9".into()), (5.00, 5.01));
        doc.reconcile_word_anchor_spans(&word_spans);
        assert!((doc.tracks[1].clips[1].duration - 0.04).abs() < 1e-6);
    }

    #[test]
    fn test_compositions_timeline_subcomp_archived_fc2016_and_missing_manifest_fc2008() {
        let dir = unique_temp_dir("subcomp-manifest");
        let ws = ProjectWorkspace::init_or_open(&dir, "Subcomp & Manifest").unwrap();

        // 1. Create a valid sub-composition under `source/compositions/intro-card.html`.
        let comps_dir = dir.join("source/compositions");
        fs::create_dir_all(&comps_dir).unwrap();
        let sub_doc = TimelineDocument::default_demo("Intro Subcomp");
        fs::write(comps_dir.join("intro-card.html"), sub_doc.to_html()).unwrap();

        // 2. Create an on-disk web component directory WITHOUT manifest.json.
        let no_manifest_dir = dir.join("source/components/missing-manifest-widget");
        fs::create_dir_all(&no_manifest_dir).unwrap();
        fs::write(
            no_manifest_dir.join("index.html"),
            "<!DOCTYPE html><html><body><div>No Manifest</div></body></html>",
        )
        .unwrap();

        // 3. Create an archived sequence under `source/flova.html`.
        let mut manifest = ws.load_manifest().unwrap();
        let archived = vec![SequenceEntry {
            id: "seq_old".into(),
            name: "Archived Cut".into(),
            href: "compositions/archived-cut.html".into(),
            is_default: false,
        }];
        fs::write(
            dir.join("source/flova.html"),
            write_project_manifest_html_with_archived(&manifest, &archived),
        )
        .unwrap();
        manifest.sequences.shrink_to_fit();

        let make_comp = |id: &str, start: f64, src: &str, backend: ComponentBackend| Clip {
            id: id.into(),
            label: None,
            start,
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
                composition_src: src.into(),
                backend,
                playback_start: 0.0,
                variables: BTreeMap::new(),
            },
        };

        // Case A: `compositions/intro-card.html` with `ComponentBackend::Timeline` + builtin
        // `components/flova-caption/index.html` without manifest.json -> ZERO errors!
        let mut doc = TimelineDocument::default_demo("Compositions OK");
        doc.tracks[0].clips = vec![
            make_comp(
                "sub-compositions",
                0.0,
                "compositions/intro-card.html",
                ComponentBackend::Timeline,
            ),
            make_comp(
                "builtin-cap",
                2.5,
                "components/flova-caption/index.html",
                ComponentBackend::Web,
            ),
        ];
        let clean = doc.validate_in_workspace(&dir, |_| true);
        assert!(
            clean
                .iter()
                .all(|d| d.severity != DiagnosticSeverity::Error),
            "Expected compositions/ Timeline subcomp + builtin caption to have 0 errors, got: {clean:?}"
        );

        // Case B: Non-builtin Web component whose directory exists on disk without manifest.json -> FC2008!
        doc.tracks[0].clips.push(make_comp(
            "no-manifest-web",
            5.0,
            "components/missing-manifest-widget/index.html",
            ComponentBackend::Web,
        ));
        let diags_b = doc.validate_in_workspace(&dir, |_| true);
        assert!(
            diags_b
                .iter()
                .any(|d| d.code == "FC2008" && d.target_id.as_deref() == Some("no-manifest-web")),
            "Expected explicit FC2008 for missing manifest.json, got: {diags_b:?}"
        );

        // Case C: Referencing an archived sequence href from source/flova.html -> FC2016!
        doc.tracks[0].clips = vec![make_comp(
            "archived-ref",
            0.0,
            "compositions/archived-cut.html",
            ComponentBackend::Timeline,
        )];
        let diags_c = doc.validate_in_workspace(&dir, |_| true);
        assert!(
            diags_c.iter().any(|d| d.code == "FC2016"),
            "Expected FC2016 when referencing archived sequence href, got: {diags_c:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_fc1008_self_closed_non_void_tags_and_boundary_cases() {
        for bad_tag in [
            "<div/>",
            "<DIV/>",
            "<video/>",
            "<VIDEO/>",
            "<audio/>",
            "<Audio\t/>",
            "<video\nid=\"v1\" src=\"a.mp4\"/>",
            "<div\r\nid=\"d1\" data-composition-src=\"components/card/index.html\"/>",
        ] {
            let html = format!(
                "<main data-composition-id=\"main\"><section id=\"t1\">{bad_tag}</section></main>"
            );
            let err = TimelineDocument::from_html(&html)
                .expect_err(&format!("Expected FC1008 for {bad_tag}"))
                .to_string();
            assert!(
                err.contains("FC1008"),
                "Expected FC1008 for {bad_tag}, got: {err}"
            );
        }

        // Valid tags and tags sharing a prefix (`<divider>`, `<audio-track>`) must NOT fail FC1008.
        let valid_html = r#"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="fc-format-version" content="2">
  <meta name="fc-fps" content="30">
  <script type="application/json" id="viva-ir">{"note":"<div/> inside script json"}</script>
</head>
<body>
  <main id="film" data-composition-id="main" data-width="1920" data-height="1080" data-start="0" data-duration="4">
    <section id="t1">
      <divider></divider>
      <divider/>
      <audio-track></audio-track>
      <audio-track/>
      <div id="c1" data-composition-src="components/flova-caption/index.html" data-fc-backend="web" data-start="0" data-duration="2" data-variable-values='{"text":"literal <div/> in attr"}'></div>
      <div></div>
    </section>
  </main>
</body>
</html>"#;
        let parsed = TimelineDocument::from_html(valid_html)
            .expect("Valid HTML with <divider>, <audio-track>, and <div></div> must parse");
        assert_eq!(parsed.tracks.len(), 1);
        assert_eq!(parsed.tracks[0].clips.len(), 2);
    }

    #[test]
    fn test_validate_html_in_workspace_unsaved_and_deduplicated() {
        let dir = unique_temp_dir("validate-html-ws");
        let ws = ProjectWorkspace::init_or_open(&dir, "Raw HTML Workspace").unwrap();

        let unsaved_html = r##"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="fc-format-version" content="2">
  <meta name="fc-fps" content="30">
  <meta name="fc-output-color" content="bogus-space">
  <title>Unsaved Draft</title>
</head>
<body>
  <main id="draft" data-composition-id="draft" data-width="1920" data-height="1080" data-start="0" data-duration="5" data-fc-unknown-ext="1">
    <section id="v1" data-fc-track-name="V1">
      <video id="clip-1" class="clip" src="@project/media/unsaved.mp4" data-media-start="0" data-start="0" data-duration="3" data-fc-effects='{"version":1,"nodes":[],"bogusKey":true}' data-fc-volume-envelope='{"version":2,"points":[{"t":0,"gain":1}]}' playsinline></video>
    </section>
  </main>
</body>
</html>"##;

        let (doc, diags) =
            TimelineDocument::validate_html_in_workspace(unsaved_html, &dir, None, |_| true)
                .expect("validate_html_in_workspace should parse valid DOM");
        assert_eq!(doc.id, "draft");

        let codes: HashSet<&str> = diags.iter().map(|d| d.code.as_str()).collect();
        for expected in ["FC1009", "FC1118", "FC1122", "FC1602"] {
            assert!(
                codes.contains(expected),
                "Expected {expected} from validate_html_in_workspace, got: {diags:?}"
            );
        }

        let unique_keys: HashSet<(&str, Option<&str>, &str)> = diags
            .iter()
            .map(|d| (d.code.as_str(), d.target_id.as_deref(), d.message.as_str()))
            .collect();
        assert_eq!(
            unique_keys.len(),
            diags.len(),
            "validate_html_in_workspace must deduplicate diagnostics: {diags:?}"
        );

        // Even when identical raw HTML is also saved on disk, there must be zero duplicates.
        fs::write(ws.active_timeline_path(), unsaved_html).unwrap();
        let (_, saved_diags) =
            TimelineDocument::validate_html_in_workspace(unsaved_html, &dir, None, |_| true)
                .unwrap();
        let saved_unique: HashSet<(&str, Option<&str>, &str)> = saved_diags
            .iter()
            .map(|d| (d.code.as_str(), d.target_id.as_deref(), d.message.as_str()))
            .collect();
        assert_eq!(saved_unique.len(), saved_diags.len());

        // Fixing the unsaved HTML clears FC1009 even while stale disk HTML still has the bad meta.
        let fixed_html = unsaved_html
            .replace("bogus-space", "srgb-to-bt709")
            .replace(" data-fc-unknown-ext=\"1\"", "")
            .replace(",\"bogusKey\":true", "")
            .replace("{\"version\":2,", "{\"version\":1,");
        let (_, fixed_diags) =
            TimelineDocument::validate_html_in_workspace(&fixed_html, &dir, None, |_| true)
                .unwrap();
        assert!(
            fixed_diags
                .iter()
                .all(|d| d.severity != DiagnosticSeverity::Error),
            "Expected fixed unsaved HTML to have 0 errors even when disk is stale, got: {fixed_diags:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_init_empty_or_open_creates_clean_zero_clip_workspace_and_preserves_existing() {
        let dir = std::env::temp_dir().join(format!(
            "viva-empty-ws-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let ws = ProjectWorkspace::init_empty_or_open(&dir, "My Blank Cut").unwrap();
        let doc = ws.load_active_timeline().unwrap();
        assert_eq!(doc.title, "My Blank Cut");
        assert!(doc.tracks.iter().all(|t| t.clips.is_empty()));
        assert!(doc.transitions.is_empty());
        assert!(doc.markers.is_empty());
        assert_eq!(doc.duration, 0.0);
        let diags = doc.validate(|_| true);
        assert!(
            diags
                .iter()
                .all(|d| d.severity != DiagnosticSeverity::Error),
            "empty_default must validate with zero errors, got {diags:?}"
        );

        // Mutating and reopening must preserve user edits untouched
        let mut edited = doc;
        edited.title = "User Edited Title".to_string();
        fs::write(ws.active_timeline_path(), edited.to_html()).unwrap();
        ws.save_revision(&edited, "user edit").unwrap();

        let reopened = ProjectWorkspace::init_empty_or_open(&dir, "Ignored Fallback").unwrap();
        let reloaded = reopened.load_active_timeline().unwrap();
        assert_eq!(reloaded.title, "User Edited Title");

        let _ = fs::remove_dir_all(&dir);
    }
}
