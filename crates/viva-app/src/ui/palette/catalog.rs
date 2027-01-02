//! Headless searchable catalog powering both the ⌘K Command Palette and the chat composer's
//! `@` mentions and `/` slash commands.
//!
//! Contains zero GPUI/window dependencies so it can be unit-tested headlessly.

use super::fuzzy::fuzzy_match_entry;
use rust_i18n::t;
use viva_coreai::{
    CoreAiCapability, CoreAiModelSpec, MediaMap, PRIMARY_NATIVE_OPERATOR_IDS, WordTimestamp,
    global_model_catalog,
};
use viva_effects::luts::CameraLogPreset;
use viva_effects::{EffectCategory, EffectManifest, global_catalog};
use viva_timeline::{ClipKind, TimelineDocument};

/// High-level entry category inside the searchable catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CatalogKind {
    /// Native app action wired to `actions!` in `lib.rs`.
    Action,
    /// Built-in video/audio effect (`builtin.*@1`).
    Effect,
    /// Built-in transition or clip wipe (`builtin.*-transition@1`, etc.).
    Transition,
    /// Built-in Camera Log / SDR / Linear LUT preset (`CameraLogPreset`).
    LutPreset,
    /// Apple native on-device CoreAI perception/audio/vision operator.
    AiCapability,
    /// Composer `/` slash command.
    SlashCommand,
    /// Project timeline clip supplied at query time.
    Clip,
    /// Project media asset supplied at query time.
    Asset,
    /// Project timeline marker supplied at query time.
    Marker,
    /// Spoken transcript line or word phrase from the media library.
    Transcript,
    /// Synthetic `@time` reference parsed from the user's query (e.g. `1:23` or `12.5s`).
    Time,
}

impl CatalogKind {
    /// Base ranking priority bonus (higher ranks earlier on ties / empty queries).
    pub const fn priority_bonus(self) -> i32 {
        match self {
            Self::SlashCommand => 220,
            Self::Action => 200,
            Self::Clip => 180,
            Self::Asset => 170,
            Self::Marker => 165,
            Self::Transcript => 160,
            Self::Time => 250,
            Self::AiCapability => 150,
            Self::LutPreset => 130,
            Self::Effect => 120,
            Self::Transition => 115,
        }
    }
}

/// Trigger namespace used by the chat composer's `@` / `/` completion popup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CatalogTrigger {
    /// `/` slash commands (e.g. `/remove-pauses`, `/add-captions`, `/export`).
    Slash,
    /// `@clip` mentions.
    MentionClip,
    /// `@asset` mentions.
    MentionAsset,
    /// `@effect` mentions (effects + transitions).
    MentionEffect,
    /// `@time` mentions (markers + transcript lines + parsed timecodes).
    MentionTime,
    /// Unqualified `@` mention (clips, assets, markers, transcript, effects, transitions, time).
    AnyMention,
}

/// Semantic icon key mapped to Lucide `IconName` in the GPUI view layer (no emoji icons).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CatalogIcon {
    Command,
    Play,
    Undo,
    Redo,
    Scissors,
    Trash,
    Grid,
    Download,
    Upload,
    Flag,
    ZoomIn,
    ZoomOut,
    Search,
    Sparkles,
    Wand,
    Sliders,
    Palette,
    Film,
    FileVideo,
    FileAudio,
    FileText,
    Image,
    Type,
    Clock,
    Cpu,
    Mic,
    AudioLines,
    ScanText,
    UserRound,
    Layers,
    ArrowLeftRight,
    MessageSquare,
    Terminal,
    Power,
}

/// Stable identifier for app actions declared via `actions!` in `lib.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AppActionId {
    OpenCommandPalette,
    OpenSettings,
    OpenAgentManager,
    OpenDesignBlueprint,
    NewProjectInFolder,
    OpenProjectFolder,
    UndoEdit,
    RedoEdit,
    TogglePlay,
    SplitClip,
    DeleteClip,
    AutoCloseGaps,
    ReviewTimelineQa,
    ToggleSafeZones,
    ExportMp4,
    ImportMedia,
    AddMarker,
    ZoomInTimeline,
    ZoomOutTimeline,
    FocusEffectSearch,
    ToggleRightDock,
    FocusInspectorTab,
    FocusAssistantTab,
    ToggleFullScreen,
    ZoomWindow,
    QuitApp,
}

impl AppActionId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenCommandPalette => "open_command_palette",
            Self::OpenSettings => "open_settings",
            Self::OpenAgentManager => "open_agent_manager",
            Self::OpenDesignBlueprint => "open_design_blueprint",
            Self::NewProjectInFolder => "new_project_in_folder",
            Self::OpenProjectFolder => "open_project_folder",
            Self::UndoEdit => "undo_edit",
            Self::RedoEdit => "redo_edit",
            Self::TogglePlay => "toggle_play",
            Self::SplitClip => "split_clip",
            Self::DeleteClip => "delete_clip",
            Self::AutoCloseGaps => "auto_close_gaps",
            Self::ReviewTimelineQa => "review_timeline_qa",
            Self::ToggleSafeZones => "toggle_safe_zones",
            Self::ExportMp4 => "export_mp4",
            Self::ImportMedia => "import_media",
            Self::AddMarker => "add_marker",
            Self::ZoomInTimeline => "zoom_in_timeline",
            Self::ZoomOutTimeline => "zoom_out_timeline",
            Self::FocusEffectSearch => "focus_effect_search",
            Self::ToggleRightDock => "toggle_right_dock",
            Self::FocusInspectorTab => "focus_inspector_tab",
            Self::FocusAssistantTab => "focus_assistant_tab",
            Self::ToggleFullScreen => "toggle_full_screen",
            Self::ZoomWindow => "zoom_window",
            Self::QuitApp => "quit_app",
        }
    }
}

/// Stable identifier for composer `/` slash commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlashCommandId {
    RemovePauses,
    AddCaptions,
    Export,
    CleanAudio,
    DetectBeats,
    AutoColor,
    SplitAtPlayhead,
    AddMarker,
    ImportMedia,
    Undo,
    Redo,
    OcrText,
    CutoutSubject,
    UpscaleClip,
    SeparateSpeakers,
    DraftVoiceover,
    SummarizeTimeline,
    SyncDesignBlueprint,
}

impl SlashCommandId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RemovePauses => "remove-pauses",
            Self::AddCaptions => "add-captions",
            Self::Export => "export",
            Self::CleanAudio => "clean-audio",
            Self::DetectBeats => "detect-beats",
            Self::AutoColor => "auto-color",
            Self::SplitAtPlayhead => "split",
            Self::AddMarker => "marker",
            Self::ImportMedia => "import",
            Self::Undo => "undo",
            Self::Redo => "redo",
            Self::OcrText => "ocr",
            Self::CutoutSubject => "cutout",
            Self::UpscaleClip => "upscale",
            Self::SeparateSpeakers => "speakers",
            Self::DraftVoiceover => "voiceover",
            Self::SummarizeTimeline => "summarize",
            Self::SyncDesignBlueprint => "design",
        }
    }
}

/// Typed payload carried by a catalog entry for execution or composer insertion.
#[derive(Debug, Clone, PartialEq)]
pub enum CatalogPayload {
    Action(AppActionId),
    Effect {
        effect_id: String,
    },
    Transition {
        effect_id: String,
    },
    LutPreset(String),
    AiCapability {
        operator_id: String,
    },
    SlashCommand(SlashCommandId),
    Clip {
        clip_id: String,
        start_sec: f64,
    },
    Asset {
        asset_id: String,
        media_path: String,
    },
    Marker {
        marker_id: String,
        time_sec: f64,
    },
    Transcript {
        transcript_id: String,
        asset_id: String,
        time_sec: f64,
    },
    Time {
        time_sec: f64,
    },
}

/// Single searchable item in the Viva catalog.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogEntry {
    pub id: String,
    pub kind: CatalogKind,
    pub title: String,
    pub subtitle: Option<String>,
    pub keywords: Vec<String>,
    pub icon: CatalogIcon,
    pub shortcut: Option<String>,
    /// Short token inserted directly into the chat composer (e.g. `@clip:c1`, `/remove-pauses`).
    pub insert_text: String,
    /// Optional fuller prompt template used by "Send to Assistant" or slash dispatch.
    pub prompt_template: Option<String>,
    pub payload: CatalogPayload,
}

impl CatalogEntry {
    /// Returns the composer trigger category corresponding to this entry.
    pub const fn trigger(&self) -> CatalogTrigger {
        match self.kind {
            CatalogKind::SlashCommand => CatalogTrigger::Slash,
            CatalogKind::Clip => CatalogTrigger::MentionClip,
            CatalogKind::Asset => CatalogTrigger::MentionAsset,
            CatalogKind::Effect | CatalogKind::Transition | CatalogKind::LutPreset => {
                CatalogTrigger::MentionEffect
            }
            CatalogKind::Marker | CatalogKind::Transcript | CatalogKind::Time => {
                CatalogTrigger::MentionTime
            }
            CatalogKind::Action | CatalogKind::AiCapability => CatalogTrigger::AnyMention,
        }
    }

    /// Returns the static action identifier when this entry maps to an app action or slash command.
    pub const fn action_id(&self) -> Option<&'static str> {
        match &self.payload {
            CatalogPayload::Action(id) => Some(id.as_str()),
            CatalogPayload::SlashCommand(id) => Some(id.as_str()),
            _ => None,
        }
    }
}

/// Search match wrapping a [`CatalogEntry`] with ranking score and title highlight indices.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredCatalogEntry {
    pub entry: CatalogEntry,
    pub score: i32,
    /// 0-based Unicode char indices matched inside `entry.title`.
    pub matched_indices: Vec<usize>,
}

/// Lightweight project-scoped clip descriptor supplied at query time.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectClipRef {
    pub id: String,
    pub label: String,
    pub track_id: String,
    pub track_name: String,
    pub start_sec: f64,
    pub duration_sec: f64,
    pub kind_label: String,
}

/// Lightweight project-scoped media asset descriptor supplied at query time.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectAssetRef {
    pub id: String,
    pub name: String,
    pub path: String,
    pub duration_sec: f64,
    pub is_audio_only: bool,
    pub is_image: bool,
}

/// Lightweight project-scoped timeline marker descriptor supplied at query time.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectMarkerRef {
    pub id: String,
    pub label: String,
    pub time_sec: f64,
    pub kind: String,
}

/// Lightweight project-scoped spoken transcript line or word phrase supplied at query time.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectTranscriptRef {
    pub id: String,
    pub asset_id: String,
    pub asset_name: String,
    pub text: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub speaker: Option<String>,
}

/// Project-specific entities injected into catalog queries at runtime.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProjectContext {
    pub clips: Vec<ProjectClipRef>,
    pub assets: Vec<ProjectAssetRef>,
    pub markers: Vec<ProjectMarkerRef>,
    pub transcripts: Vec<ProjectTranscriptRef>,
}

impl ProjectContext {
    /// Extracts clips, assets, markers, and spoken transcript lines from the live timeline
    /// document and media library.
    pub fn from_doc_and_media(doc: &TimelineDocument, media_map: &MediaMap) -> Self {
        let mut clips = Vec::new();
        for track in &doc.tracks {
            for clip in &track.clips {
                let (fallback_label, kind_label) = match &clip.kind {
                    ClipKind::Video { src, .. } => {
                        (file_stem_fallback(src, &clip.id), "video".to_string())
                    }
                    ClipKind::Audio { src, .. } => {
                        (file_stem_fallback(src, &clip.id), "audio".to_string())
                    }
                    ClipKind::Image { src, .. } => {
                        (file_stem_fallback(src, &clip.id), "image".to_string())
                    }
                    ClipKind::Component {
                        composition_src, ..
                    } => (
                        file_stem_fallback(composition_src, &clip.id),
                        "overlay".to_string(),
                    ),
                };
                let label = clip
                    .label
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(fallback_label);
                clips.push(ProjectClipRef {
                    id: clip.id.clone(),
                    label,
                    track_id: track.id.clone(),
                    track_name: track.name.clone(),
                    start_sec: clip.start,
                    duration_sec: clip.duration,
                    kind_label,
                });
            }
        }

        let mut assets = Vec::new();
        for entry in media_map.assets.values() {
            let lower = entry.media_path.to_ascii_lowercase();
            let is_audio_only = lower.ends_with(".wav")
                || lower.ends_with(".mp3")
                || lower.ends_with(".m4a")
                || lower.ends_with(".flac")
                || lower.ends_with(".aac");
            let is_image = lower.ends_with(".png")
                || lower.ends_with(".jpg")
                || lower.ends_with(".jpeg")
                || lower.ends_with(".webp")
                || lower.ends_with(".heic");
            assets.push(ProjectAssetRef {
                id: entry.asset_id.clone(),
                name: if entry.display_name.trim().is_empty() {
                    file_stem_fallback(&entry.media_path, &entry.asset_id)
                } else {
                    entry.display_name.clone()
                },
                path: entry.media_path.clone(),
                duration_sec: entry.duration_sec,
                is_audio_only,
                is_image,
            });
        }

        let markers = doc
            .markers
            .iter()
            .map(|m| ProjectMarkerRef {
                id: m.id.clone(),
                label: if m.label.trim().is_empty() {
                    format_time_short(m.t)
                } else {
                    m.label.clone()
                },
                time_sec: m.t,
                kind: m.kind.clone(),
            })
            .collect();

        let transcripts = extract_transcript_refs(media_map);

        Self {
            clips,
            assets,
            markers,
            transcripts,
        }
    }
}

fn is_transcript_analysis_key(key: &str) -> bool {
    let lower = key.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "speech.transcript"
            | "speech.alignment"
            | "speech.dialogue"
            | "speech.captions"
            | "speech.subtitles"
    ) || lower.contains("transcript")
        || lower.contains("dialogue")
        || lower.contains("caption")
        || lower.contains("subtitle")
}

fn normalize_compact_text(raw: &str) -> String {
    raw.chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn extract_transcript_refs(media_map: &MediaMap) -> Vec<ProjectTranscriptRef> {
    let mut out = Vec::new();
    let mut covered: Vec<(String, f64, f64, String)> = Vec::new();

    for obs in &media_map.observations {
        if !is_transcript_analysis_key(&obs.analysis_key) {
            continue;
        }
        let text = obs.text.trim();
        if text.is_empty() {
            continue;
        }
        let asset_name = media_map
            .assets
            .get(&obs.asset_id)
            .map(|a| {
                if a.display_name.trim().is_empty() {
                    file_stem_fallback(&a.media_path, &a.asset_id)
                } else {
                    a.display_name.clone()
                }
            })
            .unwrap_or_else(|| obs.asset_id.clone());
        let start_sec = obs.start_sec.max(0.0);
        let end_sec = obs.end_sec.max(start_sec);
        covered.push((
            obs.asset_id.clone(),
            start_sec,
            end_sec,
            normalize_compact_text(text),
        ));
        out.push(ProjectTranscriptRef {
            id: obs.id.clone(),
            asset_id: obs.asset_id.clone(),
            asset_name,
            text: text.to_string(),
            start_sec,
            end_sec,
            speaker: obs.speaker.clone().filter(|s| !s.trim().is_empty()),
        });
    }

    for asset in media_map.assets.values() {
        if asset.words.is_empty() {
            continue;
        }
        let asset_name = if asset.display_name.trim().is_empty() {
            file_stem_fallback(&asset.media_path, &asset.asset_id)
        } else {
            asset.display_name.clone()
        };
        let uncovered_words: Vec<&WordTimestamp> = asset
            .words
            .iter()
            .filter(|w| {
                let compact = normalize_compact_text(&w.text);
                if compact.is_empty() {
                    return false;
                }
                let mid = 0.5 * (w.start_sec + w.end_sec);
                !covered.iter().any(|(aid, s, e, norm_obs)| {
                    aid == &asset.asset_id
                        && mid >= *s - 0.05
                        && mid <= *e + 0.05
                        && norm_obs.contains(&compact)
                })
            })
            .collect();

        append_grouped_word_phrases(&mut out, &asset.asset_id, &asset_name, &uncovered_words);
    }

    out.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
    out
}

const TRANSCRIPT_PHRASE_PAUSE_SEC: f64 = 0.8;
const TRANSCRIPT_PHRASE_MAX_WORDS: usize = 10;
const TRANSCRIPT_PHRASE_MAX_CHARS: usize = 64;

fn is_sentence_terminator(text: &str) -> bool {
    text.trim_end()
        .chars()
        .last()
        .is_some_and(|ch| matches!(ch, '.' | '!' | '?' | ';' | '。' | '！' | '？' | '；' | '…'))
}

fn needs_space_between(prev: &str, next: &str) -> bool {
    let Some(last_prev) = prev.chars().last() else {
        return false;
    };
    let Some(first_next) = next.chars().next() else {
        return false;
    };
    last_prev.is_ascii_alphanumeric() && first_next.is_ascii_alphanumeric()
}

fn append_grouped_word_phrases(
    out: &mut Vec<ProjectTranscriptRef>,
    asset_id: &str,
    asset_name: &str,
    words: &[&WordTimestamp],
) {
    if words.is_empty() {
        return;
    }
    let mut phrase_idx: usize = 0;
    let mut buf = String::new();
    let mut word_count: usize = 0;
    let mut start_sec: f64 = 0.0;
    let mut end_sec: f64 = 0.0;

    let flush = |out: &mut Vec<ProjectTranscriptRef>,
                 phrase_idx: &mut usize,
                 buf: &mut String,
                 word_count: &mut usize,
                 start_sec: f64,
                 end_sec: f64| {
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            out.push(ProjectTranscriptRef {
                id: format!("words:{asset_id}:{phrase_idx}"),
                asset_id: asset_id.to_string(),
                asset_name: asset_name.to_string(),
                text: trimmed.to_string(),
                start_sec: start_sec.max(0.0),
                end_sec: end_sec.max(start_sec.max(0.0)),
                speaker: None,
            });
            *phrase_idx += 1;
        }
        buf.clear();
        *word_count = 0;
    };

    for &w in words {
        let token = w.text.trim();
        if token.is_empty() {
            continue;
        }
        let should_break = word_count > 0
            && (w.start_sec - end_sec > TRANSCRIPT_PHRASE_PAUSE_SEC
                || word_count >= TRANSCRIPT_PHRASE_MAX_WORDS
                || buf.chars().count() + token.chars().count() > TRANSCRIPT_PHRASE_MAX_CHARS
                || is_sentence_terminator(&buf));

        if should_break {
            flush(
                out,
                &mut phrase_idx,
                &mut buf,
                &mut word_count,
                start_sec,
                end_sec,
            );
        }
        if word_count == 0 {
            start_sec = w.start_sec;
        } else if needs_space_between(&buf, token) {
            buf.push(' ');
        }
        buf.push_str(token);
        end_sec = w.end_sec.max(w.start_sec);
        word_count += 1;
    }

    flush(
        out,
        &mut phrase_idx,
        &mut buf,
        &mut word_count,
        start_sec,
        end_sec,
    );
}

/// Optional category filter applied inside the ⌘K Command Palette UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PaletteFilter {
    #[default]
    All,
    Actions,
    Effects,
    Ai,
    Project,
    Commands,
}

impl PaletteFilter {
    pub const ALL: [Self; 6] = [
        Self::All,
        Self::Actions,
        Self::Effects,
        Self::Ai,
        Self::Project,
        Self::Commands,
    ];

    pub const fn matches(self, kind: CatalogKind) -> bool {
        match self {
            Self::All => true,
            Self::Actions => matches!(kind, CatalogKind::Action),
            Self::Effects => matches!(
                kind,
                CatalogKind::Effect | CatalogKind::Transition | CatalogKind::LutPreset
            ),
            Self::Ai => matches!(kind, CatalogKind::AiCapability),
            Self::Project => matches!(
                kind,
                CatalogKind::Clip
                    | CatalogKind::Asset
                    | CatalogKind::Marker
                    | CatalogKind::Transcript
                    | CatalogKind::Time
            ),
            Self::Commands => matches!(kind, CatalogKind::SlashCommand),
        }
    }
}

/// Active UI locale used to resolve catalog titles and descriptions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CatalogLocale {
    #[default]
    En,
    ZhCn,
}

impl CatalogLocale {
    /// Canonical BCP-47 locale tag matching `crates/viva-app/locales/palette.yml`.
    pub const fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::ZhCn => "zh-CN",
        }
    }

    /// Detects the active locale from a BCP-47 tag (defaults to English).
    pub fn from_tag(tag: &str) -> Self {
        let lower = tag.trim().to_ascii_lowercase();
        if lower.starts_with("zh") {
            Self::ZhCn
        } else {
            Self::En
        }
    }
}

fn tr(key: &str, locale: CatalogLocale) -> String {
    t!(key, locale = locale.code()).into_owned()
}

/// Static catalog materialized for a given locale (`rust_i18n::t!`-backed).
#[derive(Debug, Clone)]
pub struct StaticCatalog {
    entries: Vec<CatalogEntry>,
    locale: CatalogLocale,
}

impl StaticCatalog {
    /// Builds the full static catalog for the given locale:
    /// app actions + `/` slash commands + all 10 primary & 46 extended `viva-coreai`
    /// capabilities + all 20 Camera Log LUT presets + all 328 `viva-effects` effects/transitions.
    pub fn build(locale: CatalogLocale) -> Self {
        let mut entries = Vec::with_capacity(440);
        entries.extend(build_app_actions(locale));
        entries.extend(build_slash_commands(locale));
        entries.extend(build_coreai_entries(locale));
        entries.extend(build_lut_entries(locale));
        entries.extend(build_effect_entries(locale));
        Self { entries, locale }
    }

    /// Returns all static entries (actions, slash commands, AI capabilities, LUTs, effects, transitions).
    pub fn entries(&self) -> &[CatalogEntry] {
        &self.entries
    }

    /// Active locale this catalog was built with.
    pub const fn locale(&self) -> CatalogLocale {
        self.locale
    }

    /// Queries static entries plus dynamic project entities and optional parsed `@time` entry.
    pub fn search(
        &self,
        query: &str,
        filter: PaletteFilter,
        project: &ProjectContext,
        recent_ids: &[String],
        limit: usize,
    ) -> Vec<ScoredCatalogEntry> {
        let mut candidates = Vec::with_capacity(
            self.entries.len() + project.clips.len() + project.transcripts.len() + 16,
        );
        for entry in &self.entries {
            if filter.matches(entry.kind) {
                candidates.push(entry.clone());
            }
        }
        if matches!(filter, PaletteFilter::All | PaletteFilter::Project) {
            append_project_entries(&mut candidates, project, query, self.locale);
        }
        score_and_rank(candidates, query, recent_ids, limit)
    }

    /// Queries `/` slash commands for the chat composer.
    pub fn search_commands(
        &self,
        query: &str,
        _project: &ProjectContext,
        limit: usize,
    ) -> Vec<ScoredCatalogEntry> {
        let clean = query.strip_prefix('/').unwrap_or(query);
        let candidates: Vec<CatalogEntry> = self
            .entries
            .iter()
            .filter(|e| e.kind == CatalogKind::SlashCommand)
            .cloned()
            .collect();
        score_and_rank(candidates, clean, &[], limit)
    }

    /// Queries `@` mention candidates for the chat composer.
    pub fn search_mentions(
        &self,
        trigger: CatalogTrigger,
        query: &str,
        project: &ProjectContext,
        limit: usize,
    ) -> Vec<ScoredCatalogEntry> {
        let clean = query.strip_prefix('@').unwrap_or(query);
        let mut candidates = Vec::new();
        match trigger {
            CatalogTrigger::Slash => {
                return self.search_commands(clean, project, limit);
            }
            CatalogTrigger::MentionClip => {
                append_clip_entries(&mut candidates, project, self.locale);
            }
            CatalogTrigger::MentionAsset => {
                append_asset_entries(&mut candidates, project, self.locale);
            }
            CatalogTrigger::MentionEffect => {
                for entry in &self.entries {
                    if matches!(entry.kind, CatalogKind::Effect | CatalogKind::Transition) {
                        candidates.push(entry.clone());
                    }
                }
            }
            CatalogTrigger::MentionTime => {
                append_marker_entries(&mut candidates, project, self.locale);
                append_transcript_entries(&mut candidates, project, self.locale);
                if let Some(time_entry) = parse_time_entry(clean, self.locale) {
                    candidates.push(time_entry);
                }
            }
            CatalogTrigger::AnyMention => {
                append_project_entries(&mut candidates, project, clean, self.locale);
                for entry in &self.entries {
                    if matches!(entry.kind, CatalogKind::Effect | CatalogKind::Transition) {
                        candidates.push(entry.clone());
                    }
                }
            }
        }
        score_and_rank(candidates, clean, &[], limit)
    }
}

/// Convenience helper: searches `/` slash commands using a fresh catalog for the given locale.
pub fn search_commands(
    query: &str,
    locale: CatalogLocale,
    project: &ProjectContext,
    limit: usize,
) -> Vec<ScoredCatalogEntry> {
    StaticCatalog::build(locale).search_commands(query, project, limit)
}

/// Convenience helper: searches `@` mentions using a fresh catalog for the given locale.
pub fn search_mentions(
    trigger: CatalogTrigger,
    query: &str,
    locale: CatalogLocale,
    project: &ProjectContext,
    limit: usize,
) -> Vec<ScoredCatalogEntry> {
    StaticCatalog::build(locale).search_mentions(trigger, query, project, limit)
}

fn score_and_rank(
    candidates: Vec<CatalogEntry>,
    query: &str,
    recent_ids: &[String],
    limit: usize,
) -> Vec<ScoredCatalogEntry> {
    let q_trimmed = query.trim();
    let mut scored: Vec<(usize, ScoredCatalogEntry)> = Vec::new();
    for (orig_idx, entry) in candidates.into_iter().enumerate() {
        let Some(m) = fuzzy_match_entry(
            q_trimmed,
            &entry.title,
            &entry.id,
            entry.subtitle.as_deref(),
            &entry.keywords,
        ) else {
            continue;
        };
        let recent_boost = recent_ids
            .iter()
            .position(|id| id == &entry.id)
            .map(|idx| (300 - (idx as i32 * 25)).max(40))
            .unwrap_or(0);
        // Keep the 10 primary native operators ranked above the 46 legacy compatibility aliases.
        let ai_tier_adjust = match &entry.payload {
            CatalogPayload::AiCapability { operator_id }
                if !PRIMARY_NATIVE_OPERATOR_IDS.contains(&operator_id.as_str()) =>
            {
                -55
            }
            _ => 0,
        };
        let total = m.score + entry.kind.priority_bonus() + recent_boost + ai_tier_adjust;
        scored.push((
            orig_idx,
            ScoredCatalogEntry {
                entry,
                score: total,
                matched_indices: m.matched_indices,
            },
        ));
    }

    if q_trimmed.is_empty() {
        scored.sort_by(|(ia, a), (ib, b)| b.score.cmp(&a.score).then_with(|| ia.cmp(ib)));
    } else {
        scored.sort_by(|(_, a), (_, b)| {
            b.score
                .cmp(&a.score)
                .then_with(|| a.entry.title.len().cmp(&b.entry.title.len()))
                .then_with(|| a.entry.title.cmp(&b.entry.title))
        });
    }

    if limit > 0 && scored.len() > limit {
        scored.truncate(limit);
    }
    scored.into_iter().map(|(_, item)| item).collect()
}

fn append_project_entries(
    out: &mut Vec<CatalogEntry>,
    project: &ProjectContext,
    query: &str,
    locale: CatalogLocale,
) {
    append_clip_entries(out, project, locale);
    append_asset_entries(out, project, locale);
    append_marker_entries(out, project, locale);
    append_transcript_entries(out, project, locale);
    if let Some(time_entry) = parse_time_entry(query, locale) {
        out.push(time_entry);
    }
}

fn append_clip_entries(
    out: &mut Vec<CatalogEntry>,
    project: &ProjectContext,
    locale: CatalogLocale,
) {
    let loc = locale.code();
    for clip in &project.clips {
        let icon = match clip.kind_label.as_str() {
            "audio" => CatalogIcon::FileAudio,
            "image" => CatalogIcon::Image,
            "text" | "overlay" => CatalogIcon::Type,
            _ => CatalogIcon::Film,
        };
        let range_label = format!(
            "{}–{}",
            format_time_short(clip.start_sec),
            format_time_short(clip.start_sec + clip.duration_sec)
        );
        let subtitle = format!("{} · {}", clip.track_name, range_label);
        let title = if clip.label.is_empty() {
            clip.id.clone()
        } else {
            clip.label.clone()
        };
        out.push(CatalogEntry {
            id: format!("clip:{}", clip.id),
            kind: CatalogKind::Clip,
            title: title.clone(),
            subtitle: Some(subtitle),
            keywords: vec![
                clip.id.clone(),
                clip.track_name.clone(),
                clip.kind_label.clone(),
                "clip".into(),
                "片段".into(),
            ],
            icon,
            shortcut: None,
            insert_text: format!("@clip:{}", clip.id),
            prompt_template: Some(
                t!(
                    "palette.dynamic.clip_prompt",
                    locale = loc,
                    title = title,
                    range = range_label
                )
                .into_owned(),
            ),
            payload: CatalogPayload::Clip {
                clip_id: clip.id.clone(),
                start_sec: clip.start_sec,
            },
        });
    }
}

fn append_asset_entries(
    out: &mut Vec<CatalogEntry>,
    project: &ProjectContext,
    locale: CatalogLocale,
) {
    let loc = locale.code();
    for asset in &project.assets {
        let icon = if asset.is_audio_only {
            CatalogIcon::FileAudio
        } else if asset.is_image {
            CatalogIcon::Image
        } else {
            CatalogIcon::FileVideo
        };
        let subtitle = if asset.duration_sec > 0.0 {
            Some(format_time_short(asset.duration_sec))
        } else {
            Some(asset.path.clone())
        };
        out.push(CatalogEntry {
            id: format!("asset:{}", asset.id),
            kind: CatalogKind::Asset,
            title: asset.name.clone(),
            subtitle,
            keywords: vec![
                asset.id.clone(),
                asset.path.clone(),
                "asset".into(),
                "media".into(),
                "素材".into(),
            ],
            icon,
            shortcut: None,
            insert_text: format!("@asset:{}", asset.id),
            prompt_template: Some(
                t!(
                    "palette.dynamic.asset_prompt",
                    locale = loc,
                    name = asset.name
                )
                .into_owned(),
            ),
            payload: CatalogPayload::Asset {
                asset_id: asset.id.clone(),
                media_path: asset.path.clone(),
            },
        });
    }
}

fn append_marker_entries(
    out: &mut Vec<CatalogEntry>,
    project: &ProjectContext,
    locale: CatalogLocale,
) {
    let loc = locale.code();
    for marker in &project.markers {
        let tc = format_time_short(marker.time_sec);
        out.push(CatalogEntry {
            id: format!("marker:{}", marker.id),
            kind: CatalogKind::Marker,
            title: marker.label.clone(),
            subtitle: Some(
                t!("palette.dynamic.marker_subtitle", locale = loc, time = tc).into_owned(),
            ),
            keywords: vec![
                marker.id.clone(),
                marker.kind.clone(),
                tc.clone(),
                "marker".into(),
                "time".into(),
                "标记".into(),
                "时间".into(),
            ],
            icon: CatalogIcon::Flag,
            shortcut: None,
            insert_text: format!("@time:{tc}"),
            prompt_template: Some(
                t!(
                    "palette.dynamic.marker_prompt",
                    locale = loc,
                    label = marker.label,
                    time = tc
                )
                .into_owned(),
            ),
            payload: CatalogPayload::Marker {
                marker_id: marker.id.clone(),
                time_sec: marker.time_sec,
            },
        });
    }
}

fn append_transcript_entries(
    out: &mut Vec<CatalogEntry>,
    project: &ProjectContext,
    locale: CatalogLocale,
) {
    let loc = locale.code();
    for line in &project.transcripts {
        let tc = format_time_short(line.start_sec);
        let subtitle = if let Some(ref speaker) = line.speaker {
            t!(
                "palette.dynamic.transcript_subtitle_speaker",
                locale = loc,
                speaker = speaker,
                time = tc,
                asset = line.asset_name
            )
            .into_owned()
        } else {
            t!(
                "palette.dynamic.transcript_subtitle",
                locale = loc,
                time = tc,
                asset = line.asset_name
            )
            .into_owned()
        };
        let mut keywords = vec![
            line.id.clone(),
            line.asset_id.clone(),
            line.asset_name.clone(),
            tc.clone(),
            "transcript".into(),
            "speech".into(),
            "dialogue".into(),
            "spoken".into(),
            "文字稿".into(),
            "口播".into(),
            "台词".into(),
            "语音".into(),
        ];
        if let Some(ref speaker) = line.speaker {
            keywords.push(speaker.clone());
        }
        out.push(CatalogEntry {
            id: format!("transcript:{}", line.id),
            kind: CatalogKind::Transcript,
            title: line.text.clone(),
            subtitle: Some(subtitle),
            keywords,
            icon: CatalogIcon::FileText,
            shortcut: None,
            insert_text: format!("@time:{tc}"),
            prompt_template: Some(
                t!(
                    "palette.dynamic.transcript_prompt",
                    locale = loc,
                    time = tc,
                    text = line.text
                )
                .into_owned(),
            ),
            payload: CatalogPayload::Transcript {
                transcript_id: line.id.clone(),
                asset_id: line.asset_id.clone(),
                time_sec: line.start_sec,
            },
        });
    }
}

/// Parses a human time string like `12.5`, `12.5s`, `01:23`, or `00:01:23.4` into seconds.
pub fn parse_time_query(raw: &str) -> Option<f64> {
    let s = raw.trim().trim_start_matches('@');
    let s = s.strip_prefix("time:").unwrap_or(s).trim();
    if s.is_empty() {
        return None;
    }
    if let Some(num) = s.strip_suffix('s').or_else(|| s.strip_suffix('S')) {
        let val: f64 = num.trim().parse().ok()?;
        return (val.is_finite() && val >= 0.0).then_some(val);
    }
    if s.contains(':') {
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() == 2 {
            let mins: f64 = parts[0].trim().parse().ok()?;
            let secs: f64 = parts[1].trim().parse().ok()?;
            let total = mins * 60.0 + secs;
            return (mins >= 0.0 && (0.0..60.0).contains(&secs) && total.is_finite())
                .then_some(total);
        }
        if parts.len() == 3 {
            let hrs: f64 = parts[0].trim().parse().ok()?;
            let mins: f64 = parts[1].trim().parse().ok()?;
            let secs: f64 = parts[2].trim().parse().ok()?;
            let total = hrs * 3600.0 + mins * 60.0 + secs;
            return (hrs >= 0.0
                && (0.0..60.0).contains(&mins)
                && (0.0..60.0).contains(&secs)
                && total.is_finite())
            .then_some(total);
        }
        return None;
    }
    if s.chars().all(|c| c.is_ascii_digit() || c == '.') {
        let val: f64 = s.parse().ok()?;
        return (val.is_finite() && val >= 0.0).then_some(val);
    }
    None
}

fn parse_time_entry(raw: &str, locale: CatalogLocale) -> Option<CatalogEntry> {
    let sec = parse_time_query(raw)?;
    let tc = format_time_short(sec);
    let loc = locale.code();
    let sec_fmt = format!("{sec:.2}");
    Some(CatalogEntry {
        id: format!("time:{sec:.3}"),
        kind: CatalogKind::Time,
        title: t!("palette.dynamic.time_title", locale = loc, time = tc).into_owned(),
        subtitle: Some(
            t!("palette.dynamic.time_subtitle", locale = loc, sec = sec_fmt).into_owned(),
        ),
        keywords: vec![
            tc.clone(),
            raw.trim().to_string(),
            "time".into(),
            "时间".into(),
        ],
        icon: CatalogIcon::Clock,
        shortcut: None,
        insert_text: format!("@time:{tc}"),
        prompt_template: Some(
            t!("palette.dynamic.time_prompt", locale = loc, time = tc).into_owned(),
        ),
        payload: CatalogPayload::Time { time_sec: sec },
    })
}

/// Formats seconds as `MM:SS` (or `HH:MM:SS` when >= 1 hour).
pub fn format_time_short(sec: f64) -> String {
    let clamped = sec.max(0.0);
    let total_sec = clamped.floor() as u64;
    let hrs = total_sec / 3600;
    let mins = (total_sec % 3600) / 60;
    let rem = total_sec % 60;
    if hrs > 0 {
        format!("{hrs:02}:{mins:02}:{rem:02}")
    } else {
        format!("{mins:02}:{rem:02}")
    }
}

fn file_stem_fallback(path: &str, fallback: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback)
        .to_string()
}

type AppActionSpec<'a> = (
    AppActionId,
    &'a str,
    &'a str,
    CatalogIcon,
    Option<&'a str>,
    &'a [&'a str],
);

fn build_app_actions(locale: CatalogLocale) -> Vec<CatalogEntry> {
    let loc = locale.code();
    let specs: &[AppActionSpec<'_>] = &[
        (
            AppActionId::TogglePlay,
            "palette.app_action.toggle_play.title",
            "palette.app_action.toggle_play.subtitle",
            CatalogIcon::Play,
            Some("⌘P"),
            &["play", "pause", "playback", "播放", "暂停"],
        ),
        (
            AppActionId::UndoEdit,
            "palette.app_action.undo_edit.title",
            "palette.app_action.undo_edit.subtitle",
            CatalogIcon::Undo,
            Some("⌘Z"),
            &["undo", "revert", "撤销", "还原"],
        ),
        (
            AppActionId::RedoEdit,
            "palette.app_action.redo_edit.title",
            "palette.app_action.redo_edit.subtitle",
            CatalogIcon::Redo,
            Some("⌘⇧Z"),
            &["redo", "重做"],
        ),
        (
            AppActionId::SplitClip,
            "palette.app_action.split_clip.title",
            "palette.app_action.split_clip.subtitle",
            CatalogIcon::Scissors,
            Some("⌘B"),
            &["split", "cut", "razor", "分割", "切开"],
        ),
        (
            AppActionId::DeleteClip,
            "palette.app_action.delete_clip.title",
            "palette.app_action.delete_clip.subtitle",
            CatalogIcon::Trash,
            Some("⌘⌫"),
            &["delete", "remove", "ripple", "删除", "波纹"],
        ),
        (
            AppActionId::ImportMedia,
            "palette.app_action.import_media.title",
            "palette.app_action.import_media.subtitle",
            CatalogIcon::Upload,
            Some("⇧⌘I"),
            &["import", "open", "add media", "导入", "素材", "导入素材"],
        ),
        (
            AppActionId::OpenProjectFolder,
            "palette.app_action.open_project_folder.title",
            "palette.app_action.open_project_folder.subtitle",
            CatalogIcon::Layers,
            Some("⌘O"),
            &[
                "open",
                "project",
                "folder",
                "workspace",
                "打开",
                "项目",
                "文件夹",
            ],
        ),
        (
            AppActionId::NewProjectInFolder,
            "palette.app_action.new_project_in_folder.title",
            "palette.app_action.new_project_in_folder.subtitle",
            CatalogIcon::Command,
            Some("⇧⌘N"),
            &[
                "new",
                "project",
                "folder",
                "create",
                "新建",
                "项目",
                "文件夹",
            ],
        ),
        (
            AppActionId::AutoCloseGaps,
            "palette.app_action.auto_close_gaps.title",
            "palette.app_action.auto_close_gaps.subtitle",
            CatalogIcon::Wand,
            None,
            &[
                "gaps",
                "close gaps",
                "pack",
                "ripple",
                "magnet",
                "空隙",
                "间隙",
                "拼接",
                "消除空隙",
                "主轨",
            ],
        ),
        (
            AppActionId::ReviewTimelineQa,
            "palette.app_action.review_timeline_qa.title",
            "palette.app_action.review_timeline_qa.subtitle",
            CatalogIcon::Sparkles,
            None,
            &[
                "check",
                "issues",
                "health",
                "black frame",
                "freeze",
                "loudness",
                "qa",
                "review",
                "检测",
                "问题",
                "黑帧",
                "爆音",
                "画面",
                "检查成片",
            ],
        ),
        (
            AppActionId::ToggleRightDock,
            "palette.app_action.toggle_right_dock.title",
            "palette.app_action.toggle_right_dock.subtitle",
            CatalogIcon::Layers,
            Some("⌘L"),
            &["right", "panel", "dock", "sidebar", "右侧", "面板"],
        ),
        (
            AppActionId::FocusInspectorTab,
            "palette.app_action.focus_inspector_tab.title",
            "palette.app_action.focus_inspector_tab.subtitle",
            CatalogIcon::Sliders,
            Some("⌘I"),
            &["inspector", "properties", "params", "检查器", "参数"],
        ),
        (
            AppActionId::FocusAssistantTab,
            "palette.app_action.focus_assistant_tab.title",
            "palette.app_action.focus_assistant_tab.subtitle",
            CatalogIcon::MessageSquare,
            Some("⇧⌘L"),
            &["assistant", "chat", "ai", "助手", "对话"],
        ),
        (
            AppActionId::OpenSettings,
            "palette.app_action.open_settings.title",
            "palette.app_action.open_settings.subtitle",
            CatalogIcon::Sliders,
            Some("⌘,"),
            &[
                "settings",
                "preferences",
                "appearance",
                "theme",
                "dark",
                "light",
                "language",
                "locale",
                "设置",
                "偏好设置",
                "外观",
                "主题",
                "深色",
                "浅色",
                "语言",
            ],
        ),
        (
            AppActionId::OpenAgentManager,
            "palette.app_action.open_agent_manager.title",
            "palette.app_action.open_agent_manager.subtitle",
            CatalogIcon::Cpu,
            None,
            &[
                "agents",
                "assistants",
                "ai",
                "manage",
                "claude",
                "codex",
                "gemini",
                "助手",
                "管理",
            ],
        ),
        (
            AppActionId::OpenDesignBlueprint,
            "palette.app_action.open_design_blueprint.title",
            "palette.app_action.open_design_blueprint.subtitle",
            CatalogIcon::Wand,
            None,
            &[
                "design",
                "design.md",
                "blueprint",
                "editing logic",
                "rules",
                "剪辑蓝图",
                "剪辑逻辑",
                "设计文档",
            ],
        ),
        (
            AppActionId::ExportMp4,
            "palette.app_action.export_mp4.title",
            "palette.app_action.export_mp4.subtitle",
            CatalogIcon::Download,
            Some("⌘E"),
            &["export", "export video", "render", "mp4", "导出", "渲染"],
        ),
        (
            AppActionId::AddMarker,
            "palette.app_action.add_marker.title",
            "palette.app_action.add_marker.subtitle",
            CatalogIcon::Flag,
            Some("⌘M"),
            &["marker", "bookmark", "标记", "书签"],
        ),
        (
            AppActionId::ToggleSafeZones,
            "palette.app_action.toggle_safe_zones.title",
            "palette.app_action.toggle_safe_zones.subtitle",
            CatalogIcon::Grid,
            Some("⌘⇧S"),
            &["safe", "guides", "overlay", "安全区", "参考线"],
        ),
        (
            AppActionId::ZoomInTimeline,
            "palette.app_action.zoom_in_timeline.title",
            "palette.app_action.zoom_in_timeline.subtitle",
            CatalogIcon::ZoomIn,
            Some("⌘="),
            &["zoom in", "expand", "放大", "时间线"],
        ),
        (
            AppActionId::ZoomOutTimeline,
            "palette.app_action.zoom_out_timeline.title",
            "palette.app_action.zoom_out_timeline.subtitle",
            CatalogIcon::ZoomOut,
            Some("⌘-"),
            &["zoom out", "shrink", "缩小", "时间线"],
        ),
        (
            AppActionId::FocusEffectSearch,
            "palette.app_action.focus_effect_search.title",
            "palette.app_action.focus_effect_search.subtitle",
            CatalogIcon::Search,
            Some("⌘F"),
            &["search", "find", "effects", "搜索", "特效"],
        ),
        (
            AppActionId::ToggleFullScreen,
            "palette.app_action.toggle_full_screen.title",
            "palette.app_action.toggle_full_screen.subtitle",
            CatalogIcon::Layers,
            Some("⌃⌘F"),
            &[
                "fullscreen",
                "full screen",
                "window",
                "maximize",
                "全屏",
                "全屏幕",
                "窗口",
            ],
        ),
        (
            AppActionId::ZoomWindow,
            "palette.app_action.zoom_window.title",
            "palette.app_action.zoom_window.subtitle",
            CatalogIcon::ZoomIn,
            None,
            &[
                "zoom",
                "window",
                "fill",
                "maximize",
                "fit",
                "缩放",
                "最大化",
                "窗口",
            ],
        ),
        (
            AppActionId::QuitApp,
            "palette.app_action.quit_app.title",
            "palette.app_action.quit_app.subtitle",
            CatalogIcon::Power,
            Some("⌘Q"),
            &["quit", "exit", "close", "退出"],
        ),
    ];

    let mut out = Vec::with_capacity(specs.len());
    for &(id, title_key, sub_key, icon, shortcut, kws) in specs {
        let title = tr(title_key, locale);
        let subtitle = tr(sub_key, locale);
        let mut keywords: Vec<String> = kws.iter().map(|s| (*s).to_string()).collect();
        keywords.push(t!(title_key, locale = "en").into_owned());
        keywords.push(t!(title_key, locale = "zh-CN").into_owned());
        out.push(CatalogEntry {
            id: format!("action:{}", id.as_str()),
            kind: CatalogKind::Action,
            title: title.clone(),
            subtitle: Some(subtitle),
            keywords,
            icon,
            shortcut: shortcut.map(str::to_string),
            insert_text: title.clone(),
            prompt_template: Some(
                t!("palette.app_action.prompt", locale = loc, title = title).into_owned(),
            ),
            payload: CatalogPayload::Action(id),
        });
    }
    out
}

type SlashCommandSpec<'a> = (
    SlashCommandId,
    &'a str,
    &'a str,
    &'a str,
    CatalogIcon,
    &'a [&'a str],
);

fn build_slash_commands(locale: CatalogLocale) -> Vec<CatalogEntry> {
    let specs: &[SlashCommandSpec<'_>] = &[
        (
            SlashCommandId::RemovePauses,
            "palette.slash.remove_pauses.title",
            "palette.slash.remove_pauses.subtitle",
            "palette.slash.remove_pauses.prompt",
            CatalogIcon::Scissors,
            &[
                "silence",
                "pause",
                "jump cut",
                "vad",
                "气口",
                "静音",
                "去停顿",
                "精剪",
            ],
        ),
        (
            SlashCommandId::AddCaptions,
            "palette.slash.add_captions.title",
            "palette.slash.add_captions.subtitle",
            "palette.slash.add_captions.prompt",
            CatalogIcon::Type,
            &["captions", "subtitles", "transcribe", "asr", "字幕", "转写"],
        ),
        (
            SlashCommandId::CleanAudio,
            "palette.slash.clean_audio.title",
            "palette.slash.clean_audio.subtitle",
            "palette.slash.clean_audio.prompt",
            CatalogIcon::AudioLines,
            &["denoise", "noise", "voice", "降噪", "人声", "净化"],
        ),
        (
            SlashCommandId::DetectBeats,
            "palette.slash.detect_beats.title",
            "palette.slash.detect_beats.subtitle",
            "palette.slash.detect_beats.prompt",
            CatalogIcon::AudioLines,
            &["beats", "bpm", "music", "rhythm", "节拍", "卡点"],
        ),
        (
            SlashCommandId::AutoColor,
            "palette.slash.auto_color.title",
            "palette.slash.auto_color.subtitle",
            "palette.slash.auto_color.prompt",
            CatalogIcon::Palette,
            &["color", "grade", "lut", "balance", "调色", "曝光"],
        ),
        (
            SlashCommandId::Export,
            "palette.slash.export.title",
            "palette.slash.export.subtitle",
            "palette.slash.export.prompt",
            CatalogIcon::Download,
            &["export", "render", "mp4", "导出"],
        ),
        (
            SlashCommandId::SplitAtPlayhead,
            "palette.slash.split.title",
            "palette.slash.split.subtitle",
            "palette.slash.split.prompt",
            CatalogIcon::Scissors,
            &["split", "cut", "分割"],
        ),
        (
            SlashCommandId::AddMarker,
            "palette.slash.marker.title",
            "palette.slash.marker.subtitle",
            "palette.slash.marker.prompt",
            CatalogIcon::Flag,
            &["marker", "note", "标记"],
        ),
        (
            SlashCommandId::ImportMedia,
            "palette.slash.import.title",
            "palette.slash.import.subtitle",
            "palette.slash.import.prompt",
            CatalogIcon::Upload,
            &["import", "media", "素材", "导入"],
        ),
        (
            SlashCommandId::Undo,
            "palette.slash.undo.title",
            "palette.slash.undo.subtitle",
            "palette.slash.undo.prompt",
            CatalogIcon::Undo,
            &["undo", "revert", "撤销"],
        ),
        (
            SlashCommandId::Redo,
            "palette.slash.redo.title",
            "palette.slash.redo.subtitle",
            "palette.slash.redo.prompt",
            CatalogIcon::Redo,
            &["redo", "重做"],
        ),
        (
            SlashCommandId::OcrText,
            "palette.slash.ocr.title",
            "palette.slash.ocr.subtitle",
            "palette.slash.ocr.prompt",
            CatalogIcon::ScanText,
            &["ocr", "text", "read", "识别文字", "提取文字", "取字"],
        ),
        (
            SlashCommandId::CutoutSubject,
            "palette.slash.cutout.title",
            "palette.slash.cutout.subtitle",
            "palette.slash.cutout.prompt",
            CatalogIcon::Layers,
            &["matte", "cutout", "background", "remove bg", "抠像", "主体"],
        ),
        (
            SlashCommandId::UpscaleClip,
            "palette.slash.upscale.title",
            "palette.slash.upscale.subtitle",
            "palette.slash.upscale.prompt",
            CatalogIcon::Sparkles,
            &["upscale", "4k", "sharp", "超分", "放大"],
        ),
        (
            SlashCommandId::SeparateSpeakers,
            "palette.slash.speakers.title",
            "palette.slash.speakers.subtitle",
            "palette.slash.speakers.prompt",
            CatalogIcon::UserRound,
            &["speaker", "diarization", "interview", "说话人", "访谈"],
        ),
        (
            SlashCommandId::DraftVoiceover,
            "palette.slash.voiceover.title",
            "palette.slash.voiceover.subtitle",
            "palette.slash.voiceover.prompt",
            CatalogIcon::Mic,
            &["tts", "voiceover", "scratch", "配音", "草稿"],
        ),
        (
            SlashCommandId::SummarizeTimeline,
            "palette.slash.summarize.title",
            "palette.slash.summarize.subtitle",
            "palette.slash.summarize.prompt",
            CatalogIcon::MessageSquare,
            &["summary", "review", "feedback", "总结", "检查成片", "审片"],
        ),
        (
            SlashCommandId::SyncDesignBlueprint,
            "palette.slash.design.title",
            "palette.slash.design.subtitle",
            "palette.slash.design.prompt",
            CatalogIcon::Wand,
            &[
                "design",
                "design.md",
                "blueprint",
                "editing logic",
                "剪辑蓝图",
                "剪辑逻辑",
                "同步设计文档",
            ],
        ),
    ];

    let mut out = Vec::with_capacity(specs.len());
    for &(id, title_key, sub_key, prompt_key, icon, kws) in specs {
        let slug = id.as_str();
        let title_label = tr(title_key, locale);
        let subtitle = tr(sub_key, locale);
        let prompt = tr(prompt_key, locale);
        let mut keywords: Vec<String> = kws.iter().map(|s| (*s).to_string()).collect();
        keywords.push(slug.to_string());
        keywords.push(t!(title_key, locale = "en").into_owned());
        keywords.push(t!(title_key, locale = "zh-CN").into_owned());
        out.push(CatalogEntry {
            id: format!("slash:{slug}"),
            kind: CatalogKind::SlashCommand,
            title: format!("/{slug} · {title_label}"),
            subtitle: Some(subtitle),
            keywords,
            icon,
            shortcut: None,
            insert_text: format!("/{slug} "),
            prompt_template: Some(prompt),
            payload: CatalogPayload::SlashCommand(id),
        });
    }
    out
}

fn build_coreai_entries(locale: CatalogLocale) -> Vec<CatalogEntry> {
    let catalog = global_model_catalog();
    let mut entries = Vec::with_capacity(catalog.primary_operators().len() + catalog.all().len());
    for spec in catalog.primary_operators() {
        entries.push(primary_coreai_entry(spec, locale));
    }
    for spec in catalog.all() {
        entries.push(extended_coreai_entry(spec, locale));
    }
    entries
}

fn primary_coreai_entry(spec: &CoreAiModelSpec, locale: CatalogLocale) -> CatalogEntry {
    let loc = locale.code();
    let (title_key, sub_key, icon, extra_kws): (&str, &str, CatalogIcon, &[&str]) =
        match spec.id.as_str() {
            "transcribe" => (
                "palette.ai.primary.transcribe.title",
                "palette.ai.primary.transcribe.subtitle",
                CatalogIcon::Type,
                &["transcribe", "captions", "asr", "subtitle", "转写", "字幕"],
            ),
            "vad" => (
                "palette.ai.primary.vad.title",
                "palette.ai.primary.vad.subtitle",
                CatalogIcon::Scissors,
                &["silence", "pause", "vad", "trim", "静音", "气口", "去停顿"],
            ),
            "diarization" => (
                "palette.ai.primary.diarization.title",
                "palette.ai.primary.diarization.subtitle",
                CatalogIcon::UserRound,
                &["speaker", "diarization", "podcast", "说话人"],
            ),
            "beats" => (
                "palette.ai.primary.beats.title",
                "palette.ai.primary.beats.subtitle",
                CatalogIcon::AudioLines,
                &["beats", "bpm", "music", "tempo", "节拍", "卡点"],
            ),
            "audio_clean" => (
                "palette.ai.primary.audio_clean.title",
                "palette.ai.primary.audio_clean.subtitle",
                CatalogIcon::AudioLines,
                &["denoise", "vocal", "clean", "stems", "降噪", "分轨"],
            ),
            "ocr" => (
                "palette.ai.primary.ocr.title",
                "palette.ai.primary.ocr.subtitle",
                CatalogIcon::ScanText,
                &["ocr", "text", "vision", "文字", "取字"],
            ),
            "faces" => (
                "palette.ai.primary.faces.title",
                "palette.ai.primary.faces.subtitle",
                CatalogIcon::UserRound,
                &["face", "person", "cluster", "人脸", "人物"],
            ),
            "matte" => (
                "palette.ai.primary.matte.title",
                "palette.ai.primary.matte.subtitle",
                CatalogIcon::Layers,
                &["matte", "cutout", "mask", "segment", "抠像", "遮罩"],
            ),
            "upscale" => (
                "palette.ai.primary.upscale.title",
                "palette.ai.primary.upscale.subtitle",
                CatalogIcon::Sparkles,
                &["upscale", "sr", "metalfx", "4x", "超分", "放大"],
            ),
            "scratch_tts" => (
                "palette.ai.primary.scratch_tts.title",
                "palette.ai.primary.scratch_tts.subtitle",
                CatalogIcon::Mic,
                &["tts", "voiceover", "speech", "配音", "草稿"],
            ),
            _ => (
                "palette.ai.model.fallback.title",
                "palette.ai.model.fallback.subtitle",
                icon_for_coreai_capability(spec.capability),
                &["ai", "coreai"],
            ),
        };

    let title = tr(title_key, locale);
    let subtitle = tr(sub_key, locale);
    let mut keywords: Vec<String> = extra_kws.iter().map(|s| (*s).to_string()).collect();
    keywords.push(spec.id.clone());
    keywords.push(spec.display_name.clone());
    keywords.push(spec.apple_framework.clone());
    keywords.push(t!(title_key, locale = "en").into_owned());
    keywords.push(t!(title_key, locale = "zh-CN").into_owned());
    keywords.push("ai".into());

    CatalogEntry {
        id: format!("ai:{}", spec.id),
        kind: CatalogKind::AiCapability,
        title: title.clone(),
        subtitle: Some(subtitle),
        keywords,
        icon,
        shortcut: None,
        insert_text: format!("@ai:{}", spec.id),
        prompt_template: Some(t!("palette.ai.prompt", locale = loc, title = title).into_owned()),
        payload: CatalogPayload::AiCapability {
            operator_id: spec.id.clone(),
        },
    }
}

fn extended_coreai_entry(spec: &CoreAiModelSpec, locale: CatalogLocale) -> CatalogEntry {
    let loc = locale.code();
    let (key_prefix, extra_kws): (&str, &[&str]) = match spec.id.as_str() {
        "align-en-wav2vec2" | "align-en-wav2vec2-onnx" => (
            "palette.ai.model.align_en",
            &["align", "wav2vec2", "english", "sync", "对齐", "英文"],
        ),
        "align-zh-wav2vec2" | "align-zh-wav2vec2-onnx" => (
            "palette.ai.model.align_zh",
            &["align", "wav2vec2", "chinese", "sync", "对齐", "中文"],
        ),
        "align-multilingual-qwen3" | "align-multilingual-qwen3-onnx" => (
            "palette.ai.model.align_multi",
            &["align", "qwen3", "multilingual", "forced", "对齐", "多语种"],
        ),
        "sensevoice-small-int8" => (
            "palette.ai.model.transcribe_fast",
            &["sensevoice", "asr", "transcribe", "语音转文字", "转写"],
        ),
        "funasr-nano-int8" => (
            "palette.ai.model.transcribe_mandarin",
            &["funasr", "asr", "mandarin", "普通话", "转写"],
        ),
        "cohere-transcribe-2-nano-onnx" => (
            "palette.ai.model.transcribe_verbatim",
            &["cohere", "verbatim", "filler", "原话", "口癖", "转写"],
        ),
        "whisper-large-v3-turbo-int8" => (
            "palette.ai.model.transcribe_high_accuracy",
            &["whisper", "large", "turbo", "asr", "高精度", "转写"],
        ),
        "whisper-small-int8" => (
            "palette.ai.model.transcribe_draft",
            &["whisper", "small", "draft", "asr", "轻量", "转写"],
        ),
        "silero-vad" => (
            "palette.ai.model.silero_vad",
            &["silero", "vad", "silence", "pause", "静音", "去停顿"],
        ),
        "speaker-diarization" => (
            "palette.ai.model.speaker_diarization",
            &["diarization", "speaker", "说话人", "声纹"],
        ),
        "ast-audioset" => (
            "palette.ai.model.sound_events",
            &[
                "ast",
                "audioset",
                "sound",
                "applause",
                "sfx",
                "环境音",
                "声音事件",
            ],
        ),
        "clap-general" => (
            "palette.ai.model.sound_search",
            &["clap", "audio search", "sfx", "环境音", "音效检索"],
        ),
        "clap-music" => (
            "palette.ai.model.music_style",
            &["clap", "music", "genre", "mood", "bgm", "音乐风格", "曲风"],
        ),
        "beat-this" => (
            "palette.ai.model.beat_legacy",
            &["beat-this", "beats", "bpm", "downbeat", "节拍", "卡点"],
        ),
        "dpdfnet2-48k" => (
            "palette.ai.model.denoise_48k",
            &["dpdfnet2", "denoise", "voice isolation", "48k", "降噪"],
        ),
        "uvr-mdx-voc-ft" => (
            "palette.ai.model.separate_stems",
            &["uvr", "mdx", "stems", "vocal", "伴奏", "分轨", "人声分离"],
        ),
        "qwen3-tts-0-6b-mlx8" | "qwen3-tts-0-6b-onnx-int4" => (
            "palette.ai.model.tts_multilingual",
            &["qwen3", "tts", "voiceover", "speech", "配音", "文字转语音"],
        ),
        "qwen3-tts-0-6b-base-mlx8" => (
            "palette.ai.model.voice_clone",
            &[
                "qwen3",
                "tts",
                "clone",
                "voice clone",
                "声音克隆",
                "音色克隆",
            ],
        ),
        "intern-decision-2b-mlx4" | "intern-decision-2b-onnx-q4" => (
            "palette.ai.model.highlights_hq",
            &[
                "intern",
                "vlm",
                "highlights",
                "decision",
                "高光",
                "镜头筛选",
            ],
        ),
        "intern-decision-0-8b-mlx8" | "intern-decision-0-8b-onnx-q8" => (
            "palette.ai.model.highlights_fast",
            &["intern", "vlm", "keyframe", "highlights", "初筛", "高光"],
        ),
        "qwen3-5-2b-mlx4" | "qwen3-5-2b-onnx-q4" => (
            "palette.ai.model.describe_scenes",
            &["qwen3", "vlm", "describe", "scene", "画面描述"],
        ),
        "embeddinggemma-2-740m-litert" => (
            "palette.ai.model.visual_search_text",
            &[
                "embeddinggemma",
                "embedding",
                "search",
                "向量",
                "以文搜画面",
            ],
        ),
        "siglip2-base-mlx8" | "siglip2-base-onnx" => (
            "palette.ai.model.visual_search",
            &[
                "siglip2",
                "embedding",
                "visual search",
                "以文搜画面",
                "视觉检索",
            ],
        ),
        "ppocr-v4" => (
            "palette.ai.model.ocr_legacy",
            &["ppocr", "ocr", "text", "画面文字", "取字"],
        ),
        "yunet" => (
            "palette.ai.model.face_landmarks",
            &["yunet", "face", "landmarks", "pose", "人脸", "关键点"],
        ),
        "ultraface" => (
            "palette.ai.model.face_fast",
            &["ultraface", "face", "detect", "人脸"],
        ),
        "sface" => (
            "palette.ai.model.follow_people",
            &[
                "sface",
                "person",
                "cluster",
                "follow",
                "人物跟随",
                "人脸聚类",
            ],
        ),
        "mediapipe-selfie" => (
            "palette.ai.model.matte_legacy",
            &["mediapipe", "selfie", "matte", "cutout", "抠像", "人像分割"],
        ),
        "real-esrgan-x4" | "realesr-general-x4v3" => (
            "palette.ai.model.upscale_legacy",
            &["esrgan", "upscale", "4x", "sr", "metalfx", "超分", "放大"],
        ),
        "mlx-python" | "litert-python" => (
            "palette.ai.model.runtime_coreai",
            &["mlx", "litert", "coreai", "runtime", "原生引擎"],
        ),
        "node" => (
            "palette.ai.model.runtime_async",
            &["node", "tokio", "runtime", "引擎"],
        ),
        "chrome-headless-shell" => (
            "palette.ai.model.runtime_webkit",
            &["chrome", "webkit", "overlay", "html", "动效渲染"],
        ),
        "claude-agent-sdk" => (
            "palette.ai.model.runtime_agent_host",
            &["claude", "acp", "agent", "assistant", "AI 助手"],
        ),
        "cua-driver" => (
            "palette.ai.model.runtime_screen",
            &["cua", "screen", "accessibility", "录屏"],
        ),
        "ffmpeg" => (
            "palette.ai.model.runtime_media",
            &[
                "ffmpeg",
                "videotoolbox",
                "codec",
                "prores",
                "hevc",
                "编解码",
            ],
        ),
        "yt-dlp" => (
            "palette.ai.model.runtime_import",
            &["yt-dlp", "import", "media", "素材导入"],
        ),
        _ => ("palette.ai.model.fallback", &["ai", "coreai"]),
    };

    let title_key = format!("{key_prefix}.title");
    let sub_key = format!("{key_prefix}.subtitle");
    let title = tr(&title_key, locale);
    let subtitle = tr(&sub_key, locale);

    let mut keywords: Vec<String> = extra_kws.iter().map(|s| (*s).to_string()).collect();
    keywords.push(spec.id.clone());
    keywords.push(spec.display_name.clone());
    keywords.push(spec.apple_framework.clone());
    keywords.push(spec.summary_zh.clone());
    if let Some(ref canonical) = spec.canonical_operator_id {
        keywords.push(canonical.clone());
    }
    keywords.push(t!(title_key.as_str(), locale = "en").into_owned());
    keywords.push(t!(title_key.as_str(), locale = "zh-CN").into_owned());
    keywords.push("ai".into());
    keywords.push("legacy".into());

    CatalogEntry {
        id: format!("ai:{}", spec.id),
        kind: CatalogKind::AiCapability,
        title: title.clone(),
        subtitle: Some(subtitle),
        keywords,
        icon: icon_for_coreai_capability(spec.capability),
        shortcut: None,
        insert_text: format!("@ai:{}", spec.id),
        prompt_template: Some(t!("palette.ai.prompt", locale = loc, title = title).into_owned()),
        payload: CatalogPayload::AiCapability {
            operator_id: spec.id.clone(),
        },
    }
}

fn icon_for_coreai_capability(cap: CoreAiCapability) -> CatalogIcon {
    match cap {
        CoreAiCapability::Transcribe | CoreAiCapability::WordAlignment => CatalogIcon::Type,
        CoreAiCapability::VoiceActivity => CatalogIcon::Scissors,
        CoreAiCapability::SpeakerDiarization
        | CoreAiCapability::FaceDetection
        | CoreAiCapability::FaceRecognition => CatalogIcon::UserRound,
        CoreAiCapability::Ocr => CatalogIcon::ScanText,
        CoreAiCapability::Matting => CatalogIcon::Layers,
        CoreAiCapability::SuperResolution => CatalogIcon::Sparkles,
        CoreAiCapability::BeatTracking
        | CoreAiCapability::MusicTagging
        | CoreAiCapability::AudioUnderstanding
        | CoreAiCapability::SpeechDenoise
        | CoreAiCapability::VocalSeparation => CatalogIcon::AudioLines,
        CoreAiCapability::SpeechSynthesis | CoreAiCapability::VoiceCloning => CatalogIcon::Mic,
        _ => CatalogIcon::Cpu,
    }
}

fn build_lut_entries(locale: CatalogLocale) -> Vec<CatalogEntry> {
    CameraLogPreset::ALL
        .iter()
        .copied()
        .map(|preset| lut_entry_from_preset(preset, locale))
        .collect()
}

fn lut_entry_from_preset(preset: CameraLogPreset, locale: CatalogLocale) -> CatalogEntry {
    let loc = locale.code();
    let preset_id = preset.id();
    let (key_slug, extra_kws): (&str, &[&str]) = match preset {
        CameraLogPreset::SdrAppleLog => (
            "sdr_apple",
            &[
                "apple",
                "apple log",
                "iphone",
                "prores",
                "log",
                "lut",
                "color",
                "苹果",
                "调色",
            ],
        ),
        CameraLogPreset::SdrAppleLog2 => (
            "sdr_apple2",
            &[
                "apple",
                "apple log 2",
                "apple2",
                "iphone",
                "prores",
                "log",
                "lut",
                "color",
                "苹果",
                "调色",
            ],
        ),
        CameraLogPreset::SdrSonySLog3 => (
            "sdr_sony",
            &[
                "sony", "slog3", "s-log3", "slog", "s-log", "sgamut3", "fx3", "a7s3", "log", "lut",
                "color", "索尼", "调色",
            ],
        ),
        CameraLogPreset::SdrSonyCine => (
            "sdr_sony_cine",
            &[
                "sony",
                "slog3",
                "slog3 cine",
                "s-log3.cine",
                "cine",
                "fx6",
                "log",
                "lut",
                "color",
                "索尼",
                "电影",
                "调色",
            ],
        ),
        CameraLogPreset::SdrCanonCLog2 => (
            "sdr_clog2",
            &[
                "canon", "clog2", "c-log2", "clog", "c-log", "log", "lut", "color", "佳能", "调色",
            ],
        ),
        CameraLogPreset::SdrCanonCLog3 => (
            "sdr_clog3",
            &[
                "canon", "clog3", "c-log3", "clog", "c-log", "r5", "c70", "log", "lut", "color",
                "佳能", "调色",
            ],
        ),
        CameraLogPreset::SdrDjiDLog => (
            "sdr_dlog",
            &[
                "dji", "dlog", "d-log", "mavic", "drone", "log", "lut", "color", "大疆", "调色",
            ],
        ),
        CameraLogPreset::SdrDjiDLog2 => (
            "sdr_dlog2",
            &[
                "dji", "dlog2", "d-log2", "dlog", "drone", "log", "lut", "color", "大疆", "调色",
            ],
        ),
        CameraLogPreset::SdrDjiDLogPocket4 => (
            "sdr_dlog_pocket4",
            &[
                "dji", "dlog", "d-log", "pocket4", "pocket 4", "osmo", "log", "lut", "color",
                "大疆", "调色",
            ],
        ),
        CameraLogPreset::SdrDjiDLogMPocket3 => (
            "sdr_dlogm_pocket3",
            &[
                "dji", "dlog", "dlogm", "d-log m", "pocket3", "pocket 3", "osmo", "log", "lut",
                "color", "大疆", "调色",
            ],
        ),
        CameraLogPreset::SdrDjiDLogMAvata2 => (
            "sdr_dlogm_avata2",
            &[
                "dji", "dlog", "dlogm", "d-log m", "avata2", "avata 2", "fpv", "log", "lut",
                "color", "大疆", "调色",
            ],
        ),
        CameraLogPreset::SdrFujiFLog => (
            "sdr_flog",
            &[
                "fuji", "fujifilm", "flog", "f-log", "xt5", "xh2s", "log", "lut", "color", "富士",
                "调色",
            ],
        ),
        CameraLogPreset::SdrFujiFLog2 => (
            "sdr_flog2",
            &[
                "fuji", "fujifilm", "flog2", "f-log2", "flog", "xh2s", "gfx", "log", "lut",
                "color", "富士", "调色",
            ],
        ),
        CameraLogPreset::SdrPanasonicVLog => (
            "sdr_vlog",
            &[
                "panasonic",
                "lumix",
                "vlog",
                "v-log",
                "gh6",
                "s5ii",
                "log",
                "lut",
                "color",
                "松下",
                "调色",
            ],
        ),
        CameraLogPreset::SdrILogLuna => (
            "sdr_ilog_luna",
            &[
                "ilog", "i-log", "luna", "insta360", "log", "lut", "color", "调色",
            ],
        ),
        CameraLogPreset::DisplayLinear => (
            "display_linear",
            &[
                "linear", "display", "rec709", "logc", "arri", "red", "bmd", "nlog", "lut",
                "color", "线性", "调色",
            ],
        ),
        CameraLogPreset::GraphicsLinear => (
            "graphics_linear",
            &["linear", "graphics", "srgb", "lut", "color", "线性", "调色"],
        ),
        CameraLogPreset::LinearDisplay => (
            "linear_display",
            &[
                "linear", "display", "rec709", "logc", "arri", "red", "bmd", "nlog", "lut",
                "color", "线性", "调色",
            ],
        ),
        CameraLogPreset::SdrLegal => (
            "sdr_legal",
            &[
                "sdr",
                "legal",
                "broadcast",
                "rec709",
                "lut",
                "color",
                "广播",
                "调色",
            ],
        ),
        CameraLogPreset::SdrSrgb => (
            "sdr_srgb",
            &[
                "sdr", "srgb", "rec709", "standard", "lut", "color", "标准", "调色",
            ],
        ),
    };

    let title_key = format!("palette.lut.{key_slug}.title");
    let sub_key = format!("palette.lut.{key_slug}.subtitle");
    let title = tr(&title_key, locale);
    let subtitle = tr(&sub_key, locale);

    let mut keywords: Vec<String> = extra_kws.iter().map(|s| (*s).to_string()).collect();
    keywords.push(preset_id.to_string());
    keywords.push(t!(title_key.as_str(), locale = "en").into_owned());
    keywords.push(t!(title_key.as_str(), locale = "zh-CN").into_owned());
    keywords.push("camera lut".into());
    keywords.push("相机调色".into());

    CatalogEntry {
        id: format!("lut:{preset_id}"),
        kind: CatalogKind::LutPreset,
        title: title.clone(),
        subtitle: Some(subtitle),
        keywords,
        icon: CatalogIcon::Palette,
        shortcut: None,
        insert_text: format!("@effect:builtin.apply-color-lut@1({preset_id})"),
        prompt_template: Some(t!("palette.lut.prompt", locale = loc, title = title).into_owned()),
        payload: CatalogPayload::LutPreset(preset_id.to_string()),
    }
}

fn build_effect_entries(locale: CatalogLocale) -> Vec<CatalogEntry> {
    global_catalog()
        .all()
        .iter()
        .map(|manifest| effect_entry_from_manifest(manifest, locale))
        .collect()
}

fn effect_category_i18n_key(cat: EffectCategory) -> &'static str {
    match cat {
        EffectCategory::ColorCorrection => "palette.effect_category.color_correction",
        EffectCategory::ColorManagementOcio => "palette.effect_category.color_management_ocio",
        EffectCategory::BlurAndSharpen => "palette.effect_category.blur_and_sharpen",
        EffectCategory::DistortAndTransform => "palette.effect_category.distort_and_transform",
        EffectCategory::KeyingAndMatte => "palette.effect_category.keying_and_matte",
        EffectCategory::ChannelAndComposite => "palette.effect_category.channel_and_composite",
        EffectCategory::PerspectiveAnd3D => "palette.effect_category.perspective_and_3d",
        EffectCategory::StylizeAndGrain => "palette.effect_category.stylize_and_grain",
        EffectCategory::GenerateAndText => "palette.effect_category.generate_and_text",
        EffectCategory::SimulationAndParticles => {
            "palette.effect_category.simulation_and_particles"
        }
        EffectCategory::TimeAndTracking => "palette.effect_category.time_and_tracking",
        EffectCategory::ImmersiveVr360 => "palette.effect_category.immersive_vr_360",
        EffectCategory::TransitionTwoInput => "palette.effect_category.transition_two_input",
        EffectCategory::ClipWipeReveal => "palette.effect_category.clip_wipe_reveal",
        EffectCategory::AudioDsp => "palette.effect_category.audio_dsp",
        EffectCategory::UtilityAndControls => "palette.effect_category.utility_and_controls",
    }
}

fn localized_effect_title(manifest: &EffectManifest, locale: CatalogLocale) -> String {
    let key = match manifest.id.as_str() {
        "builtin.ocio-cdl@1" => Some("palette.effect_title.ocio_cdl"),
        "builtin.ocio-color-space@1" => Some("palette.effect_title.ocio_color_space"),
        "builtin.ocio-display@1" => Some("palette.effect_title.ocio_display"),
        "builtin.ocio-file@1" => Some("palette.effect_title.ocio_file"),
        "builtin.ocio-look@1" => Some("palette.effect_title.ocio_look"),
        _ => None,
    };
    key.map(|k| tr(k, locale))
        .unwrap_or_else(|| manifest.name.clone())
}

fn chinese_effect_aliases(slug: &str, category: EffectCategory) -> Vec<&'static str> {
    let mut aliases = Vec::new();
    if slug.contains("gaussian") {
        aliases.extend(["高斯", "高斯模糊"]);
    }
    if slug.contains("blur")
        || slug.contains("deblur")
        || category == EffectCategory::BlurAndSharpen
    {
        aliases.push("模糊");
    }
    if slug.contains("sharpen") || slug.contains("unsharp") {
        aliases.extend(["锐化", "清晰"]);
    }
    if slug.contains("key")
        || slug.contains("matte")
        || slug.contains("spill")
        || slug.contains("choker")
        || category == EffectCategory::KeyingAndMatte
    {
        aliases.extend(["色度键", "绿幕", "抠像", "遮罩"]);
    }
    if slug.contains("grain") || slug.contains("noise") {
        aliases.extend(["颗粒", "胶片颗粒", "噪点"]);
    }
    if slug.contains("glow")
        || slug.contains("light")
        || slug.contains("flare")
        || slug.contains("beam")
    {
        aliases.extend(["辉光", "发光", "光效"]);
    }
    if slug.contains("vignette") {
        aliases.extend(["暗角", "晕影"]);
    }
    if slug.contains("text") || slug.contains("numbers") || slug.contains("timecode") {
        aliases.extend(["字幕", "文字", "标题"]);
    }
    if slug.contains("dissolve") || slug.contains("blend") {
        aliases.extend(["叠化", "溶解", "淡入淡出"]);
    }
    if slug.contains("wipe")
        || slug.contains("sweep")
        || slug.contains("blinds")
        || category == EffectCategory::ClipWipeReveal
    {
        aliases.extend(["擦除", "划像"]);
    }
    if slug.contains("scale")
        || slug.contains("zoom")
        || slug.contains("magnify")
        || slug.contains("transform")
        || slug.contains("upscale")
    {
        aliases.extend(["缩放", "放大", "变换"]);
    }
    if slug.contains("compressor") || slug.contains("compander") || slug.contains("limiter") {
        aliases.extend(["压缩", "压缩器"]);
    }
    if slug.contains("denoise")
        || slug.contains("remove-grain")
        || slug.contains("dust")
        || slug.contains("gate")
        || slug.contains("deesser")
    {
        aliases.extend(["降噪", "去噪"]);
    }
    if slug.contains("eq")
        || slug.contains("equalize")
        || slug.contains("bass-treble")
        || slug.contains("high-low-pass")
    {
        aliases.extend(["均衡", "均衡器", "滤波"]);
    }
    if slug.contains("reverb") || slug.contains("delay") || slug.contains("echo") {
        aliases.extend(["混响", "回声", "延迟"]);
    }
    if slug.contains("color")
        || slug.contains("lut")
        || slug.contains("curves")
        || slug.contains("levels")
        || slug.contains("exposure")
        || slug.contains("hue")
        || slug.contains("saturate")
        || slug.contains("vibrance")
        || slug.contains("tint")
        || slug.contains("lumetri")
        || slug.contains("ocio")
        || matches!(
            category,
            EffectCategory::ColorCorrection | EffectCategory::ColorManagementOcio
        )
    {
        aliases.extend(["调色", "色彩"]);
    }
    if slug.contains("shadow") || slug.contains("bevel") {
        aliases.extend(["阴影", "投影"]);
    }
    if slug.contains("warp")
        || slug.contains("twirl")
        || slug.contains("ripple")
        || slug.contains("bulge")
        || slug.contains("liquify")
        || slug.contains("mirror")
    {
        aliases.extend(["变形", "扭曲"]);
    }
    if slug.contains("stabilizer") || slug.contains("tracker") {
        aliases.extend(["防抖", "稳定", "追踪"]);
    }
    if slug.contains("particle")
        || slug.contains("rain")
        || slug.contains("snow")
        || slug.contains("bubble")
        || slug.contains("foam")
        || slug.contains("star")
    {
        aliases.push("粒子");
    }
    if slug.contains("mosaic") || slug.contains("posterize") || slug.contains("cartoon") {
        aliases.extend(["马赛克", "风格化"]);
    }
    if slug.contains("audio") || category == EffectCategory::AudioDsp {
        aliases.extend(["音频", "声音"]);
    }
    aliases
}

fn effect_entry_from_manifest(manifest: &EffectManifest, locale: CatalogLocale) -> CatalogEntry {
    let loc = locale.code();
    let is_transition = matches!(
        manifest.category,
        EffectCategory::TransitionTwoInput | EffectCategory::ClipWipeReveal
    );
    let kind = if is_transition {
        CatalogKind::Transition
    } else {
        CatalogKind::Effect
    };
    let cat_key = effect_category_i18n_key(manifest.category);
    let category_label = tr(cat_key, locale);
    let icon = if is_transition {
        CatalogIcon::ArrowLeftRight
    } else {
        icon_for_effect_category(manifest.category)
    };

    let slug = manifest
        .id
        .strip_prefix("builtin.")
        .unwrap_or(&manifest.id)
        .split('@')
        .next()
        .unwrap_or(&manifest.id);

    let mut keywords = vec![
        manifest.id.clone(),
        manifest.name.clone(),
        manifest.summary.clone(),
        slug.to_string(),
        t!(cat_key, locale = "en").into_owned(),
        t!(cat_key, locale = "zh-CN").into_owned(),
    ];
    for alias in chinese_effect_aliases(slug, manifest.category) {
        keywords.push(alias.to_string());
    }
    if manifest.id == "builtin.apply-color-lut@1" {
        keywords.extend(
            [
                "slog3",
                "sony",
                "clog3",
                "canon",
                "dlog",
                "dji",
                "flog2",
                "fuji",
                "vlog",
                "panasonic",
                "logc",
                "arri",
                "red",
                "bmd",
                "nlog",
                "apple",
                "lut",
            ]
            .into_iter()
            .map(str::to_string),
        );
    }
    if is_transition {
        keywords.push("transition".into());
        keywords.push("转场".into());
    } else {
        keywords.push("effect".into());
        keywords.push("特效".into());
    }

    let title = localized_effect_title(manifest, locale);
    CatalogEntry {
        id: format!("effect:{}", manifest.id),
        kind,
        title: title.clone(),
        subtitle: Some(category_label),
        keywords,
        icon,
        shortcut: None,
        insert_text: format!("@effect:{}", manifest.id),
        prompt_template: Some(
            t!("palette.effect_prompt", locale = loc, title = title).into_owned(),
        ),
        payload: if is_transition {
            CatalogPayload::Transition {
                effect_id: manifest.id.clone(),
            }
        } else {
            CatalogPayload::Effect {
                effect_id: manifest.id.clone(),
            }
        },
    }
}

const fn icon_for_effect_category(cat: EffectCategory) -> CatalogIcon {
    match cat {
        EffectCategory::ColorCorrection | EffectCategory::ColorManagementOcio => {
            CatalogIcon::Palette
        }
        EffectCategory::BlurAndSharpen | EffectCategory::StylizeAndGrain => CatalogIcon::Sparkles,
        EffectCategory::KeyingAndMatte => CatalogIcon::Layers,
        EffectCategory::GenerateAndText => CatalogIcon::Type,
        EffectCategory::AudioDsp => CatalogIcon::AudioLines,
        EffectCategory::TransitionTwoInput | EffectCategory::ClipWipeReveal => {
            CatalogIcon::ArrowLeftRight
        }
        EffectCategory::UtilityAndControls => CatalogIcon::Sliders,
        _ => CatalogIcon::Wand,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use viva_coreai::{MediaAssetEntry, MediaObservation};
    use viva_effects::ALL_328_EFFECT_IDS;

    fn sample_project() -> ProjectContext {
        ProjectContext {
            clips: vec![ProjectClipRef {
                id: "clip-intro".into(),
                label: "Opening Hook".into(),
                track_id: "v1".into(),
                track_name: "Video 1".into(),
                start_sec: 0.0,
                duration_sec: 8.5,
                kind_label: "video".into(),
            }],
            assets: vec![ProjectAssetRef {
                id: "asset-bgm".into(),
                name: "Upbeat Synth.wav".into(),
                path: "media/upbeat-synth.wav".into(),
                duration_sec: 64.0,
                is_audio_only: true,
                is_image: false,
            }],
            markers: vec![ProjectMarkerRef {
                id: "m-1".into(),
                label: "Chorus Drop".into(),
                time_sec: 32.0,
                kind: "beat".into(),
            }],
            transcripts: vec![ProjectTranscriptRef {
                id: "obs-1".into(),
                asset_id: "aroll-01".into(),
                asset_name: "opening-aroll.mp4".into(),
                text: "Welcome to Viva native Metal editing".into(),
                start_sec: 4.2,
                end_sec: 7.8,
                speaker: Some("S1".into()),
            }],
        }
    }

    #[test]
    fn catalog_contains_all_effects_luts_and_coreai_models() {
        let cat = StaticCatalog::build(CatalogLocale::En);
        let effect_count = cat
            .entries()
            .iter()
            .filter(|e| matches!(e.kind, CatalogKind::Effect | CatalogKind::Transition))
            .count();
        assert_eq!(effect_count, ALL_328_EFFECT_IDS.len());

        let lut_count = cat
            .entries()
            .iter()
            .filter(|e| e.kind == CatalogKind::LutPreset)
            .count();
        assert_eq!(lut_count, CameraLogPreset::ALL.len());
        assert_eq!(lut_count, 20);

        let model_catalog = global_model_catalog();
        let ai_count = cat
            .entries()
            .iter()
            .filter(|e| e.kind == CatalogKind::AiCapability)
            .count();
        assert_eq!(
            ai_count,
            model_catalog.primary_operators().len() + model_catalog.all().len()
        );

        // Primary 10 must rank ahead of legacy aliases when searching AI capabilities.
        let project = ProjectContext::default();
        let ai_results = cat.search("", PaletteFilter::Ai, &project, &[], 60);
        for item in ai_results.iter().take(PRIMARY_NATIVE_OPERATOR_IDS.len()) {
            match &item.entry.payload {
                CatalogPayload::AiCapability { operator_id } => {
                    assert!(
                        PRIMARY_NATIVE_OPERATOR_IDS.contains(&operator_id.as_str()),
                        "expected primary operator in top 10, got {operator_id}"
                    );
                }
                other => panic!("unexpected payload in AI filter: {other:?}"),
            }
        }
    }

    #[test]
    fn slash_commands_search_works() {
        let project = sample_project();
        let results = search_commands("pause", CatalogLocale::En, &project, 10);
        assert!(!results.is_empty());
        assert_eq!(results[0].entry.insert_text, "/remove-pauses ");
    }

    #[test]
    fn mentions_filter_by_trigger_type() {
        let project = sample_project();
        let clips = search_mentions(
            CatalogTrigger::MentionClip,
            "hook",
            CatalogLocale::En,
            &project,
            10,
        );
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].entry.insert_text, "@clip:clip-intro");

        let assets = search_mentions(
            CatalogTrigger::MentionAsset,
            "synth",
            CatalogLocale::En,
            &project,
            10,
        );
        assert_eq!(assets.len(), 1);
        assert_eq!(assets[0].entry.insert_text, "@asset:asset-bgm");

        let effects = search_mentions(
            CatalogTrigger::MentionEffect,
            "blur",
            CatalogLocale::En,
            &project,
            10,
        );
        assert!(!effects.is_empty());
        assert!(
            effects
                .iter()
                .all(|e| matches!(e.entry.kind, CatalogKind::Effect | CatalogKind::Transition))
        );

        let times = search_mentions(
            CatalogTrigger::MentionTime,
            "01:15",
            CatalogLocale::En,
            &project,
            10,
        );
        assert!(times.iter().any(|e| e.entry.insert_text == "@time:01:15"));
    }

    #[test]
    fn parse_time_query_formats() {
        assert_eq!(parse_time_query("12.5s"), Some(12.5));
        assert_eq!(parse_time_query("01:30"), Some(90.0));
        assert_eq!(parse_time_query("01:02:03"), Some(3723.0));
        assert_eq!(parse_time_query("42"), Some(42.0));
        assert_eq!(parse_time_query("abc"), None);
        assert_eq!(parse_time_query("01:99"), None);
    }

    #[test]
    fn zh_locale_uses_creator_friendly_strings_without_vad_jargon() {
        let cat = StaticCatalog::build(CatalogLocale::ZhCn);
        let vad = cat
            .entries()
            .iter()
            .find(|e| e.id == "ai:vad")
            .expect("vad operator present");
        assert!(!vad.title.contains("VAD"));
        assert!(vad.title.contains("静音"));
    }

    #[test]
    fn no_forbidden_glossary_jargon_in_titles_or_subtitles() {
        let forbidden = [
            "OCIO",
            "DSP",
            "工程",
            "VAD",
            "ASR",
            "VLM",
            "TTS",
            "ANE",
            "NPU",
            "ONNX",
            "MLX",
            "去除气口静音",
            "导入本地素材",
        ];
        let project = sample_project();
        for locale in [CatalogLocale::En, CatalogLocale::ZhCn] {
            let cat = StaticCatalog::build(locale);
            let all_entries = cat.search("", PaletteFilter::All, &project, &[], 0);
            assert!(!all_entries.is_empty());
            for scored in &all_entries {
                let entry = &scored.entry;
                for term in forbidden {
                    assert!(
                        !entry.title.contains(term),
                        "locale={locale:?} entry={} title {:?} contains forbidden term {term:?}",
                        entry.id,
                        entry.title
                    );
                    if let Some(ref sub) = entry.subtitle {
                        assert!(
                            !sub.contains(term),
                            "locale={locale:?} entry={} subtitle {:?} contains forbidden term {term:?}",
                            entry.id,
                            sub
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn all_catalog_i18n_keys_resolve_in_en_and_zh() {
        let project = sample_project();
        for locale in [CatalogLocale::En, CatalogLocale::ZhCn] {
            let cat = StaticCatalog::build(locale);
            let mut entries = cat.search("", PaletteFilter::All, &project, &[], 0);
            entries.extend(cat.search("01:15", PaletteFilter::Project, &project, &[], 5));
            assert!(!entries.is_empty());
            for scored in &entries {
                let e = &scored.entry;
                assert!(
                    !e.title.contains("palette."),
                    "unresolved title key in {locale:?}: {} -> {}",
                    e.id,
                    e.title
                );
                if let Some(ref sub) = e.subtitle {
                    assert!(
                        !sub.contains("palette."),
                        "unresolved subtitle key in {locale:?}: {} -> {sub}",
                        e.id
                    );
                }
                if let Some(ref prompt) = e.prompt_template {
                    assert!(
                        !prompt.contains("palette."),
                        "unresolved prompt key in {locale:?}: {} -> {prompt}",
                        e.id
                    );
                }
            }
        }
    }

    #[test]
    fn extended_46_coreai_models_are_searchable_by_model_and_capability_keywords() {
        let cat = StaticCatalog::build(CatalogLocale::En);
        let project = ProjectContext::default();
        for spec in global_model_catalog().all() {
            let expected_id = format!("ai:{}", spec.id);
            assert!(
                cat.entries().iter().any(|e| e.id == expected_id),
                "missing extended CoreAI entry {expected_id}"
            );
        }
        let whisper = cat.search("whisper", PaletteFilter::Ai, &project, &[], 10);
        assert!(
            whisper
                .iter()
                .any(|e| e.entry.id == "ai:whisper-large-v3-turbo-int8")
        );
        let ast = cat.search("ast-audioset", PaletteFilter::Ai, &project, &[], 10);
        assert!(!ast.is_empty() && ast[0].entry.id == "ai:ast-audioset");
    }

    #[test]
    fn transcript_lines_and_asset_words_are_indexed_and_searchable() {
        let doc = TimelineDocument::default_demo("Palette Transcript Test");
        let mut media_map = MediaMap::demo_populated();
        // Add an asset that only has word timestamps (no speech.transcript observation).
        media_map.assets.insert(
            "interview-02".into(),
            MediaAssetEntry {
                asset_id: "interview-02".into(),
                display_name: "interview.wav".into(),
                media_path: "@project/media/interview.wav".into(),
                duration_sec: 20.0,
                width: None,
                height: None,
                words: vec![
                    WordTimestamp {
                        word_id: "iw1".into(),
                        text: "Quantum".into(),
                        start_sec: 12.4,
                        end_sec: 12.9,
                        confidence: 0.98,
                    },
                    WordTimestamp {
                        word_id: "iw2".into(),
                        text: "rendering".into(),
                        start_sec: 12.95,
                        end_sec: 13.5,
                        confidence: 0.97,
                    },
                ],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );
        // Non-transcript observation should not be indexed as a transcript line.
        media_map.observations.push(MediaObservation {
            id: "obs_vis".into(),
            asset_id: "aroll-01".into(),
            analysis_key: "visual.description".into(),
            start_sec: 1.0,
            end_sec: 2.0,
            text: "Zephyr camera rig on set".into(),
            speaker: None,
            receipt_id: None,
        });

        let project = ProjectContext::from_doc_and_media(&doc, &media_map);
        assert!(
            !project.transcripts.iter().any(|t| t.id == "obs_vis"),
            "visual.description observation must not be indexed as a spoken transcript"
        );
        let cat = StaticCatalog::build(CatalogLocale::ZhCn);

        // Search spoken text from speech.transcript observation.
        let obs_hits = cat.search("Metal 120Hz", PaletteFilter::All, &project, &[], 10);
        assert!(
            obs_hits.iter().any(|h| matches!(
                h.entry.payload,
                CatalogPayload::Transcript { time_sec, .. } if (time_sec - 0.5).abs() < 1e-6
            )),
            "expected observation transcript match, got: {:?}",
            obs_hits.iter().map(|h| &h.entry.id).collect::<Vec<_>>()
        );

        // Search spoken text grouped from asset.words.
        let word_hits = cat.search("Quantum", PaletteFilter::Project, &project, &[], 10);
        assert!(!word_hits.is_empty());
        assert!(matches!(
            word_hits[0].entry.payload,
            CatalogPayload::Transcript { time_sec, .. } if (time_sec - 12.4).abs() < 1e-6
        ));

        // Visual observation must NOT appear as a transcript entry.
        let vis_hits = cat.search("Zephyr", PaletteFilter::Project, &project, &[], 10);
        assert!(vis_hits.is_empty());
    }

    #[test]
    fn all_20_camera_log_luts_are_indexed_and_searchable_by_camera_keywords() {
        let cat = StaticCatalog::build(CatalogLocale::En);
        let project = ProjectContext::default();

        for preset in CameraLogPreset::ALL {
            let expected_id = format!("lut:{}", preset.id());
            assert!(
                cat.entries().iter().any(|e| e.id == expected_id),
                "missing LUT entry {expected_id}"
            );
        }

        let slog3 = cat.search("slog3", PaletteFilter::All, &project, &[], 10);
        assert!(!slog3.is_empty());
        assert_eq!(
            slog3[0].entry.payload,
            CatalogPayload::LutPreset("sdr-sony".into())
        );

        let flog2 = cat.search("flog2", PaletteFilter::All, &project, &[], 10);
        assert!(!flog2.is_empty());
        assert_eq!(
            flog2[0].entry.payload,
            CatalogPayload::LutPreset("sdr-flog2".into())
        );

        let dlog = cat.search("dlog", PaletteFilter::Effects, &project, &[], 10);
        assert!(dlog.iter().any(
            |e| matches!(e.entry.payload, CatalogPayload::LutPreset(ref p) if p == "sdr-dlog")
        ));
    }

    #[test]
    fn chinese_effect_keywords_find_expected_effects() {
        let cat = StaticCatalog::build(CatalogLocale::ZhCn);
        let project = ProjectContext::default();

        let gaussian = cat.search("高斯", PaletteFilter::Effects, &project, &[], 10);
        assert!(
            gaussian
                .iter()
                .any(|e| e.entry.id == "effect:builtin.gaussian-blur@1"),
            "expected gaussian blur for 高斯, got {:?}",
            gaussian.iter().map(|e| &e.entry.id).collect::<Vec<_>>()
        );

        let vignette = cat.search("暗角", PaletteFilter::Effects, &project, &[], 10);
        assert!(
            vignette
                .iter()
                .any(|e| e.entry.id == "effect:builtin.cc-vignette@1")
        );

        let reverb = cat.search("混响", PaletteFilter::Effects, &project, &[], 10);
        assert!(
            reverb
                .iter()
                .any(|e| e.entry.id == "effect:builtin.audio-reverb@1")
        );
    }

    #[test]
    fn recent_ids_boost_ranking() {
        let cat = StaticCatalog::build(CatalogLocale::En);
        let project = ProjectContext::default();
        let recent = vec!["effect:builtin.blur@1".to_string()];
        let results = cat.search("blur", PaletteFilter::Effects, &project, &recent, 10);
        assert!(!results.is_empty());
        assert_eq!(results[0].entry.id, "effect:builtin.blur@1");
    }

    #[test]
    fn empty_query_preserves_curated_command_order() {
        let cat = StaticCatalog::build(CatalogLocale::En);
        let project = ProjectContext::default();
        let results = cat.search("", PaletteFilter::All, &project, &[], 5);
        assert_eq!(results[0].entry.id, "slash:remove-pauses");
        assert_eq!(results[1].entry.id, "slash:add-captions");
    }

    #[test]
    fn window_actions_are_indexed_in_en_and_zh() {
        let project = ProjectContext::default();
        for (locale, fs_query, zoom_query) in [
            (CatalogLocale::En, "full screen", "zoom window"),
            (CatalogLocale::ZhCn, "全屏", "缩放窗口"),
        ] {
            let cat = StaticCatalog::build(locale);
            let fs_hits = cat.search(fs_query, PaletteFilter::Actions, &project, &[], 10);
            assert!(
                fs_hits
                    .iter()
                    .any(|h| h.entry.payload
                        == CatalogPayload::Action(AppActionId::ToggleFullScreen)),
                "missing ToggleFullScreen for locale={locale:?} query={fs_query:?}"
            );
            let zoom_hits = cat.search(zoom_query, PaletteFilter::Actions, &project, &[], 10);
            assert!(
                zoom_hits
                    .iter()
                    .any(|h| h.entry.payload == CatalogPayload::Action(AppActionId::ZoomWindow)),
                "missing ZoomWindow for locale={locale:?} query={zoom_query:?}"
            );
        }
    }

    #[test]
    fn settings_action_replaces_raw_theme_and_locale_actions_in_palette() {
        let project = ProjectContext::default();
        for locale in [CatalogLocale::En, CatalogLocale::ZhCn] {
            let cat = StaticCatalog::build(locale);
            assert!(
                !cat.entries()
                    .iter()
                    .any(|e| e.id.starts_with("action:set_theme_")
                        || e.id.starts_with("action:set_locale_")),
                "raw theme/locale rows must not pollute Command Palette in {locale:?}"
            );

            for query in ["theme", "language", "外观", "语言", "设置"] {
                let hits = cat.search(query, PaletteFilter::Actions, &project, &[], 10);
                assert!(
                    hits.iter().any(|h| {
                        h.entry.payload == CatalogPayload::Action(AppActionId::OpenSettings)
                            && h.entry.shortcut.as_deref() == Some("⌘,")
                    }),
                    "expected OpenSettings (⌘,) for query={query:?} in {locale:?}"
                );
            }
        }

        let cat_en = StaticCatalog::build(CatalogLocale::En);
        assert!(
            cat_en
                .search("close gaps", PaletteFilter::Actions, &project, &[], 10)
                .iter()
                .any(|h| h.entry.payload == CatalogPayload::Action(AppActionId::AutoCloseGaps))
        );
        assert!(
            cat_en
                .search("check issues", PaletteFilter::Actions, &project, &[], 10)
                .iter()
                .any(|h| h.entry.payload == CatalogPayload::Action(AppActionId::ReviewTimelineQa))
        );

        let cat_zh = StaticCatalog::build(CatalogLocale::ZhCn);
        assert!(
            cat_zh
                .search("消除空隙", PaletteFilter::Actions, &project, &[], 10)
                .iter()
                .any(|h| h.entry.payload == CatalogPayload::Action(AppActionId::AutoCloseGaps))
        );
        assert!(
            cat_zh
                .search("检测画面", PaletteFilter::Actions, &project, &[], 10)
                .iter()
                .any(|h| h.entry.payload == CatalogPayload::Action(AppActionId::ReviewTimelineQa))
        );
    }

    #[test]
    fn design_blueprint_action_and_slash_command_are_searchable_in_en_and_zh() {
        let project = ProjectContext::default();
        for (locale, query) in [
            (CatalogLocale::En, "blueprint"),
            (CatalogLocale::ZhCn, "剪辑蓝图"),
        ] {
            let cat = StaticCatalog::build(locale);
            assert!(
                cat.search(query, PaletteFilter::Actions, &project, &[], 10)
                    .iter()
                    .any(|h| h.entry.payload
                        == CatalogPayload::Action(AppActionId::OpenDesignBlueprint)),
                "missing OpenDesignBlueprint for locale={locale:?} query={query:?}"
            );
            assert!(
                cat.search("design", PaletteFilter::Commands, &project, &[], 10)
                    .iter()
                    .any(|h| h.entry.payload
                        == CatalogPayload::SlashCommand(SlashCommandId::SyncDesignBlueprint)),
                "missing /design slash command for locale={locale:?}"
            );
        }
    }
}
