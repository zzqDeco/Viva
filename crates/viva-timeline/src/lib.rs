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
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

pub mod git_pack;
pub mod overrides_and_manifests;
pub mod speech_editing;

pub use git_pack::{
    GitObjectType, GitPackBundle, GitPackImportReport, GitPackObject, GitPackSummary,
    PackManifestEntry, PackManifestIndex, Sha1Hasher, UnpackedProjectBundle, git_object_id,
    pack_project_files, read_git_pack, sha1_digest, sha1_hex, unpack_project_files, write_git_pack,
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
pub use speech_editing::{
    RetakeCandidate, RetakeGroup, SpeechCutSpan, SpeechEditReport, TakeTranscript, TranscriptWord,
    apply_speech_word_deletions, apply_voice_ducking_to_track, compute_voice_ducking_spans,
    detect_retake_groups,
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
    /// Integrates the piecewise speed curve over `[0, clip_duration]` to compute required source media span.
    pub fn consumed_source_duration(&self, clip_duration: f64) -> f64 {
        if self.keys.is_empty() {
            return clip_duration;
        }
        let mut total = 0.0;
        let first = &self.keys[0];
        if first.t > 0.0 {
            total += first.t.min(clip_duration) * first.rate;
        }
        for pair in self.keys.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            if a.t >= clip_duration {
                break;
            }
            let end_t = b.t.min(clip_duration);
            let dt = (end_t - a.t).max(0.0);
            if a.ease == "hold" {
                total += dt * a.rate;
            } else {
                total += dt * 0.5 * (a.rate + b.rate);
            }
        }
        if let Some(last) = self.keys.last()
            && clip_duration > last.t
        {
            total += (clip_duration - last.t) * last.rate;
        }
        total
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

    /// Reconciles `data-fc-anchor` word-anchored clips against updated word timestamps `(asset_id, word_id) -> start_sec`.
    pub fn reconcile_word_anchors(&mut self, word_times: &HashMap<(String, String), f64>) -> usize {
        let mut moved = 0;
        for track in &mut self.tracks {
            if track.locked {
                continue;
            }
            for clip in &mut track.clips {
                if let Some(ref raw) = clip.anchor_start
                    && let Ok(anchor) = WordAnchor::parse(raw)
                    && let Some(&word_t) = word_times.get(&(anchor.asset_id, anchor.word_id))
                {
                    let target = (word_t + anchor.offset_sec).max(0.0);
                    if (clip.start - target).abs() > 1e-4 {
                        clip.start = target;
                        moved += 1;
                    }
                }
            }
        }
        moved
    }

    /// Runs compiler-grade static `lint` and `validate` checks (`FC1xxx` / `FC2xxx`).
    pub fn validate<F>(&self, mut effect_exists: F) -> Vec<TimelineDiagnostic>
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
        diags.extend(overrides_and_manifests::validate_no_timeline_references(
            self, None,
        ));
        diags
    }

    /// Serializes this timeline into canonical Protocol v2 HTML5 (`timelines/<name>.html`),
    /// always writing full closing tags (`</video>`, `</audio>`, `</div>`) per FC1008/FC1120.
    pub fn to_html(&self) -> String {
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
            serde_json::to_string(self)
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
        for tag in ["<video ", "<audio ", "<div "] {
            let mut search_from = 0;
            while let Some(pos) = html[search_from..].find(tag) {
                let start = search_from + pos;
                if let Some(end_angle) = html[start..].find('>') {
                    let open_tag = &html[start..start + end_angle + 1];
                    if open_tag.ends_with("/>") {
                        bail!("FC1008: Self-closed non-void tag in timeline HTML: {open_tag}");
                    }
                    search_from = start + end_angle + 1;
                } else {
                    break;
                }
            }
        }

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
            let doc = TimelineDocument::default_demo(title);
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

    /// Exports `source/` files as an immutable Git `PACK` v2 binary bundle with FIPS 180-4 SHA-1
    /// pack checksum trailer.
    pub fn export_git_pack(&self, message: &str) -> Result<Vec<u8>> {
        let mut files = BTreeMap::new();
        git_pack::collect_dir_files_recursive(&self.root, &self.root.join("source"), &mut files)?;
        git_pack::pack_project_files(&files, message)
    }

    /// Exports `source/` into a `.pack` file on disk and returns its cryptographic summary.
    pub fn export_git_pack_file(
        &self,
        out_path: impl AsRef<Path>,
        message: &str,
    ) -> Result<GitPackSummary> {
        let pack_bytes = self.export_git_pack(message)?;
        let bundle = git_pack::read_git_pack(&pack_bytes)?;
        let unpacked = git_pack::unpack_project_files(&pack_bytes)?;
        if let Some(parent) = out_path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_path.as_ref(), &pack_bytes)?;
        Ok(GitPackSummary {
            pack_checksum_sha1: bundle.checksum_hex(),
            object_count: bundle.objects.len(),
            file_count: unpacked.files.len(),
            pack_bytes: pack_bytes.len(),
        })
    }

    /// Verifies and imports an immutable Git `PACK` v2 bundle into this workspace.
    pub fn import_git_pack(&self, pack_bytes: &[u8]) -> Result<GitPackImportReport> {
        let bundle = git_pack::read_git_pack(pack_bytes)?;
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
            object_count: bundle.objects.len(),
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
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let mut h = Sha256::new();
        h.update(bundle_hash.as_bytes());
        h.update(now.to_le_bytes());
        h.update(message.as_bytes());
        let rev_id = format!("rev_{}", &hex::encode(h.finalize())[..12]);
        let rec = RevisionRecord {
            revision_id: rev_id.clone(),
            message: message.to_string(),
            timestamp_unix: now,
            bundle_hash,
            timeline_html: html,
        };
        let rev_dir = self.root.join(".viva/revisions");
        fs::create_dir_all(&rev_dir)?;
        fs::write(
            rev_dir.join(format!("{now:012}_{rev_id}.json")),
            serde_json::to_vec_pretty(&rec)?,
        )?;
        Ok(rec)
    }

    pub fn list_revisions(&self) -> Result<Vec<RevisionRecord>> {
        let rev_dir = self.root.join(".viva/revisions");
        if !rev_dir.exists() {
            return Ok(vec![]);
        }
        let mut paths: Vec<PathBuf> = fs::read_dir(rev_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        paths.sort();
        let mut out = Vec::with_capacity(paths.len());
        for p in paths {
            if let Ok(bytes) = fs::read(&p)
                && let Ok(rec) = serde_json::from_slice::<RevisionRecord>(&bytes)
            {
                out.push(rec);
            }
        }
        Ok(out)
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
}
