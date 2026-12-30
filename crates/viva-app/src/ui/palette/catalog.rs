//! Headless searchable catalog powering both the ⌘K Command Palette and the chat composer's
//! `@` mentions and `/` slash commands.
//!
//! Contains zero GPUI/window dependencies so it can be unit-tested headlessly.

use super::fuzzy::fuzzy_match_entry;
use viva_coreai::{CoreAiCapability, CoreAiModelSpec, MediaMap, global_model_catalog};
use viva_effects::{EffectCategory, EffectManifest, global_catalog};
use viva_timeline::{ClipKind, TimelineDocument};

/// High-level entry category inside the searchable catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CatalogKind {
    /// Native app action wired to `actions!` in `main.rs`.
    Action,
    /// Built-in video/audio effect (`builtin.*@1`).
    Effect,
    /// Built-in transition or clip wipe (`builtin.*-transition@1`, etc.).
    Transition,
    /// Apple native on-device CoreAI perception/DSP operator.
    AiCapability,
    /// Composer `/` slash command.
    SlashCommand,
    /// Project timeline clip supplied at query time.
    Clip,
    /// Project media asset supplied at query time.
    Asset,
    /// Project timeline marker supplied at query time.
    Marker,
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
            Self::Time => 250,
            Self::AiCapability => 150,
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
    /// `@time` mentions (markers + parsed timecodes).
    MentionTime,
    /// Unqualified `@` mention (clips, assets, effects, transitions, markers, time).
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

/// Stable identifier for app actions declared via `actions!` in `main.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AppActionId {
    OpenCommandPalette,
    UndoEdit,
    RedoEdit,
    TogglePlay,
    SplitClip,
    DeleteClip,
    ToggleSafeZones,
    ExportMp4,
    ImportMedia,
    AddMarker,
    ZoomInTimeline,
    ZoomOutTimeline,
    FocusEffectSearch,
    QuitApp,
}

impl AppActionId {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenCommandPalette => "open_command_palette",
            Self::UndoEdit => "undo_edit",
            Self::RedoEdit => "redo_edit",
            Self::TogglePlay => "toggle_play",
            Self::SplitClip => "split_clip",
            Self::DeleteClip => "delete_clip",
            Self::ToggleSafeZones => "toggle_safe_zones",
            Self::ExportMp4 => "export_mp4",
            Self::ImportMedia => "import_media",
            Self::AddMarker => "add_marker",
            Self::ZoomInTimeline => "zoom_in_timeline",
            Self::ZoomOutTimeline => "zoom_out_timeline",
            Self::FocusEffectSearch => "focus_effect_search",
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
    /// Optional fuller prompt template used by "Send to Agent" or slash expansion.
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
            CatalogKind::Effect | CatalogKind::Transition => CatalogTrigger::MentionEffect,
            CatalogKind::Marker | CatalogKind::Time => CatalogTrigger::MentionTime,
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

/// Project-specific entities injected into catalog queries at runtime.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProjectContext {
    pub clips: Vec<ProjectClipRef>,
    pub assets: Vec<ProjectAssetRef>,
    pub markers: Vec<ProjectMarkerRef>,
}

impl ProjectContext {
    /// Extracts clips, assets, and markers from the live timeline document and media map.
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

        Self {
            clips,
            assets,
            markers,
        }
    }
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
            Self::Effects => matches!(kind, CatalogKind::Effect | CatalogKind::Transition),
            Self::Ai => matches!(kind, CatalogKind::AiCapability),
            Self::Project => matches!(
                kind,
                CatalogKind::Clip | CatalogKind::Asset | CatalogKind::Marker | CatalogKind::Time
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

/// Localizer callback injected by the UI crate (`rust_i18n::t!`).
/// The default headless catalog uses clean bilingual strings so tests work without global state.
#[derive(Debug, Clone)]
pub struct StaticCatalog {
    entries: Vec<CatalogEntry>,
    locale: CatalogLocale,
}

impl StaticCatalog {
    /// Builds the full static catalog for the given locale:
    /// app actions + all 328 `viva-effects` effects/transitions + all primary `viva-coreai`
    /// capabilities + `/` slash commands.
    pub fn build(locale: CatalogLocale) -> Self {
        let mut entries = Vec::with_capacity(380);
        entries.extend(build_app_actions(locale));
        entries.extend(build_slash_commands(locale));
        entries.extend(build_coreai_entries(locale));
        entries.extend(build_effect_entries(locale));
        Self { entries, locale }
    }

    /// Returns all static entries (actions, slash commands, AI capabilities, effects, transitions).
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
        let mut candidates = Vec::with_capacity(self.entries.len() + project.clips.len() + 16);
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
        let total = m.score + entry.kind.priority_bonus() + recent_boost;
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
    if let Some(time_entry) = parse_time_entry(query, locale) {
        out.push(time_entry);
    }
}

fn append_clip_entries(
    out: &mut Vec<CatalogEntry>,
    project: &ProjectContext,
    locale: CatalogLocale,
) {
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
            prompt_template: Some(match locale {
                CatalogLocale::En => format!("Regarding clip \"{title}\" ({range_label}): "),
                CatalogLocale::ZhCn => format!("针对片段「{title}」（{range_label}）："),
            }),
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
            prompt_template: Some(match locale {
                CatalogLocale::En => format!("Using media asset \"{}\": ", asset.name),
                CatalogLocale::ZhCn => format!("使用素材「{}」：", asset.name),
            }),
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
    for marker in &project.markers {
        let tc = format_time_short(marker.time_sec);
        out.push(CatalogEntry {
            id: format!("marker:{}", marker.id),
            kind: CatalogKind::Marker,
            title: marker.label.clone(),
            subtitle: Some(match locale {
                CatalogLocale::En => format!("Marker at {tc}"),
                CatalogLocale::ZhCn => format!("标记 · {tc}"),
            }),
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
            prompt_template: Some(match locale {
                CatalogLocale::En => {
                    format!("At marker \"{}\" ({tc}): ", marker.label)
                }
                CatalogLocale::ZhCn => format!("在标记「{}」（{tc}）处：", marker.label),
            }),
            payload: CatalogPayload::Marker {
                marker_id: marker.id.clone(),
                time_sec: marker.time_sec,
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
    Some(CatalogEntry {
        id: format!("time:{sec:.3}"),
        kind: CatalogKind::Time,
        title: match locale {
            CatalogLocale::En => format!("Jump to {tc}"),
            CatalogLocale::ZhCn => format!("跳转到 {tc}"),
        },
        subtitle: Some(match locale {
            CatalogLocale::En => format!("{sec:.2} seconds"),
            CatalogLocale::ZhCn => format!("{sec:.2} 秒"),
        }),
        keywords: vec![
            tc.clone(),
            raw.trim().to_string(),
            "time".into(),
            "时间".into(),
        ],
        icon: CatalogIcon::Clock,
        shortcut: None,
        insert_text: format!("@time:{tc}"),
        prompt_template: Some(match locale {
            CatalogLocale::En => format!("At {tc}: "),
            CatalogLocale::ZhCn => format!("在 {tc} 处："),
        }),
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
    &'a str,
    &'a str,
    CatalogIcon,
    Option<&'a str>,
    &'a [&'a str],
);

fn build_app_actions(locale: CatalogLocale) -> Vec<CatalogEntry> {
    let zh = locale == CatalogLocale::ZhCn;
    let mut out = Vec::new();
    let specs: &[AppActionSpec<'_>] = &[
        (
            AppActionId::TogglePlay,
            "Play / Pause",
            "播放 / 暂停",
            "Toggle timeline preview playback",
            "切换时间线预览播放",
            CatalogIcon::Play,
            Some("⌘P"),
            &["play", "pause", "playback", "播放", "暂停"],
        ),
        (
            AppActionId::UndoEdit,
            "Undo",
            "撤销",
            "Revert the most recent edit",
            "撤销上一步编辑",
            CatalogIcon::Undo,
            Some("⌘Z"),
            &["undo", "revert", "撤销", "还原"],
        ),
        (
            AppActionId::RedoEdit,
            "Redo",
            "重做",
            "Reapply the undone edit",
            "重做已撤销的编辑",
            CatalogIcon::Redo,
            Some("⌘⇧Z"),
            &["redo", "重做"],
        ),
        (
            AppActionId::SplitClip,
            "Split Clip at Playhead",
            "在播放头分割片段",
            "Cut the selected clip at the current playhead time",
            "在当前播放头位置切分选中片段",
            CatalogIcon::Scissors,
            Some("⌘B"),
            &["split", "cut", "razor", "分割", "切开"],
        ),
        (
            AppActionId::DeleteClip,
            "Delete Selected Clip",
            "删除选中片段",
            "Ripple delete the currently selected clip",
            "波纹删除当前选中的片段",
            CatalogIcon::Trash,
            Some("⌘⌫"),
            &["delete", "remove", "ripple", "删除", "波纹"],
        ),
        (
            AppActionId::ImportMedia,
            "Import Media…",
            "导入本地素材…",
            "Add video, audio, or image files to the project",
            "向工程添加视频、音频或图片文件",
            CatalogIcon::Upload,
            Some("⌘I"),
            &["import", "open", "add media", "导入", "素材"],
        ),
        (
            AppActionId::ExportMp4,
            "Export Video (MP4)",
            "导出视频 (MP4)",
            "Render and export the sequence with hardware encoding",
            "使用硬件编码渲染并导出序列",
            CatalogIcon::Download,
            Some("⌘E"),
            &["export", "render", "mp4", "导出", "渲染"],
        ),
        (
            AppActionId::AddMarker,
            "Add Marker at Playhead",
            "在播放头添加标记",
            "Place a timeline marker at the current time",
            "在当前播放位置添加时间线标记",
            CatalogIcon::Flag,
            Some("⌘M"),
            &["marker", "bookmark", "标记", "书签"],
        ),
        (
            AppActionId::ToggleSafeZones,
            "Toggle Safe Zones",
            "切换安全区参考线",
            "Show or hide title and action safe area guides",
            "显示或隐藏字幕与画面安全区参考线",
            CatalogIcon::Grid,
            Some("⌘⇧S"),
            &["safe", "guides", "overlay", "安全区", "参考线"],
        ),
        (
            AppActionId::ZoomInTimeline,
            "Zoom In Timeline",
            "放大时间线",
            "Increase horizontal zoom on the timeline",
            "增大时间线横向缩放比例",
            CatalogIcon::ZoomIn,
            Some("⌘="),
            &["zoom in", "expand", "放大", "时间线"],
        ),
        (
            AppActionId::ZoomOutTimeline,
            "Zoom Out Timeline",
            "缩小时间线",
            "Decrease horizontal zoom on the timeline",
            "减小时间线横向缩放比例",
            CatalogIcon::ZoomOut,
            Some("⌘-"),
            &["zoom out", "shrink", "缩小", "时间线"],
        ),
        (
            AppActionId::FocusEffectSearch,
            "Search Effects",
            "搜索特效库",
            "Open and focus the effects search input",
            "打开并聚焦特效库搜索框",
            CatalogIcon::Search,
            Some("⌘F"),
            &["search", "find", "effects", "搜索", "特效"],
        ),
        (
            AppActionId::QuitApp,
            "Quit Viva",
            "退出 Viva",
            "Stop playback and close the application",
            "停止播放并退出应用",
            CatalogIcon::Power,
            Some("⌘Q"),
            &["quit", "exit", "close", "退出"],
        ),
    ];

    for &(id, en_title, zh_title, en_sub, zh_sub, icon, shortcut, kws) in specs {
        let title = if zh { zh_title } else { en_title }.to_string();
        let subtitle = if zh { zh_sub } else { en_sub }.to_string();
        let mut keywords: Vec<String> = kws.iter().map(|s| (*s).to_string()).collect();
        keywords.push(en_title.to_string());
        keywords.push(zh_title.to_string());
        out.push(CatalogEntry {
            id: format!("action:{}", id.as_str()),
            kind: CatalogKind::Action,
            title: title.clone(),
            subtitle: Some(subtitle),
            keywords,
            icon,
            shortcut: shortcut.map(str::to_string),
            insert_text: title.clone(),
            prompt_template: Some(if zh {
                format!("请帮我执行：{zh_title}")
            } else {
                format!("Please run: {en_title}")
            }),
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
    &'a str,
    &'a str,
    &'a str,
    CatalogIcon,
    &'a [&'a str],
);

fn build_slash_commands(locale: CatalogLocale) -> Vec<CatalogEntry> {
    let zh = locale == CatalogLocale::ZhCn;
    let specs: &[SlashCommandSpec<'_>] = &[
        (
            SlashCommandId::RemovePauses,
            "Remove Pauses",
            "去除气口静音",
            "Automatically tighten long silences and pauses in speech",
            "自动裁剪演讲中的长停顿与空白气口",
            "Remove long pauses and silences from the timeline while keeping natural breathing room.",
            "帮我裁剪时间线上的长停顿与无效气口，保留自然的说话节奏。",
            CatalogIcon::Scissors,
            &[
                "silence", "pause", "jump cut", "vad", "气口", "静音", "精剪",
            ],
        ),
        (
            SlashCommandId::AddCaptions,
            "Add Captions",
            "生成字幕",
            "Transcribe speech and place synced captions on the timeline",
            "转写人声并在时间线上生成同步字幕",
            "Transcribe the main spoken audio and add synced, well-timed captions to the timeline.",
            "转写主音轨人声并在时间线上生成同步字幕。",
            CatalogIcon::Type,
            &["captions", "subtitles", "transcribe", "字幕", "转写"],
        ),
        (
            SlashCommandId::CleanAudio,
            "Clean Audio",
            "音频降噪",
            "Reduce background noise and clarify voices",
            "降低背景噪音并提升人声清晰度",
            "Clean up background noise and enhance voice clarity on the active audio clips.",
            "对当前音轨进行降噪并提升人声清晰度。",
            CatalogIcon::AudioLines,
            &["denoise", "noise", "voice", "降噪", "净化"],
        ),
        (
            SlashCommandId::DetectBeats,
            "Detect Beats",
            "识别音乐节拍",
            "Find music beats and downbeats for rhythm cuts",
            "检测 BPM 与小节重拍，便于卡点剪辑",
            "Detect beats and downbeats on the music track and add beat markers for rhythmic cuts.",
            "检测背景音乐的节拍和重拍，并添加节拍标记。",
            CatalogIcon::AudioLines,
            &["beats", "bpm", "music", "rhythm", "节拍", "卡点"],
        ),
        (
            SlashCommandId::AutoColor,
            "Auto Color Balance",
            "自动调色",
            "Balance exposure, contrast, and white balance on the clip",
            "自动平衡选中片段的曝光、对比度与白平衡",
            "Apply balanced auto color correction (exposure, contrast, and saturation) to the selected clip.",
            "对当前选中片段执行自动调色，平衡曝光、对比度与色彩。",
            CatalogIcon::Palette,
            &["color", "grade", "lut", "balance", "调色", "曝光"],
        ),
        (
            SlashCommandId::Export,
            "Export Video",
            "导出视频",
            "Render and export the sequence as MP4",
            "将当前序列渲染导出为 MP4",
            "Export the current sequence as a high-quality MP4 video.",
            "将当前序列导出为高质量 MP4 视频。",
            CatalogIcon::Download,
            &["export", "render", "mp4", "导出"],
        ),
        (
            SlashCommandId::SplitAtPlayhead,
            "Split at Playhead",
            "在播放头分割",
            "Cut the selected clip at the current playhead position",
            "在当前播放头位置切开选中片段",
            "Split the selected clip at the current playhead position.",
            "在当前播放头位置分割选中片段。",
            CatalogIcon::Scissors,
            &["split", "cut", "分割"],
        ),
        (
            SlashCommandId::AddMarker,
            "Add Marker",
            "添加标记",
            "Drop a review marker at the current time",
            "在当前播放位置添加审片标记",
            "Add a marker at the current playhead position.",
            "在当前播放头位置添加一个标记。",
            CatalogIcon::Flag,
            &["marker", "note", "标记"],
        ),
        (
            SlashCommandId::ImportMedia,
            "Import Media",
            "导入素材",
            "Open the file picker to add footage or audio",
            "打开文件选择器导入视频或音频",
            "Import local media files into the project.",
            "导入本地素材到当前工程。",
            CatalogIcon::Upload,
            &["import", "media", "素材", "导入"],
        ),
        (
            SlashCommandId::Undo,
            "Undo Last Edit",
            "撤销上一步",
            "Restore the timeline to the previous revision",
            "将时间线恢复到上一个版本",
            "Undo the most recent timeline edit.",
            "撤销上一步时间线修改。",
            CatalogIcon::Undo,
            &["undo", "revert", "撤销"],
        ),
        (
            SlashCommandId::Redo,
            "Redo Edit",
            "重做",
            "Reapply the last undone edit",
            "重新应用刚刚撤销的修改",
            "Redo the previously undone timeline edit.",
            "重做上一步已撤销的修改。",
            CatalogIcon::Redo,
            &["redo", "重做"],
        ),
        (
            SlashCommandId::OcrText,
            "Read On-Screen Text",
            "识别画面文字",
            "Extract visible text from video frames",
            "提取画面中的中英文与多语种文字",
            "Recognize on-screen text from the selected clip and summarize what appears.",
            "识别选中片段画面中的文字并汇总。",
            CatalogIcon::ScanText,
            &["ocr", "text", "read", "识别文字", "取字"],
        ),
        (
            SlashCommandId::CutoutSubject,
            "Cut Out Subject",
            "抠出画面主体",
            "Isolate the main person or foreground object",
            "自动分割人像或前景主体",
            "Create a clean subject cutout mask for the selected clip.",
            "为选中片段抠出人像或前景主体。",
            CatalogIcon::Layers,
            &["matte", "cutout", "background", "remove bg", "抠像", "主体"],
        ),
        (
            SlashCommandId::UpscaleClip,
            "Enhance Resolution 4×",
            "4× 超清放大",
            "Upscale low-resolution footage using hardware acceleration",
            "使用硬件加速将低分辨率画面放大 4 倍",
            "Upscale the selected clip 4× with MetalFX spatial scaling.",
            "使用 MetalFX 对选中片段进行 4 倍超分辨率放大。",
            CatalogIcon::Sparkles,
            &["upscale", "4k", "sharp", "超分", "放大"],
        ),
        (
            SlashCommandId::SeparateSpeakers,
            "Label Speakers",
            "区分说话人",
            "Group spoken segments by speaker (S1, S2…)",
            "按说话人声纹聚类区分访谈中的不同发言者",
            "Identify and label different speakers across the selected dialogue clip.",
            "识别并标注选中对话片段中的不同说话人。",
            CatalogIcon::UserRound,
            &["speaker", "diarization", "interview", "说话人", "访谈"],
        ),
        (
            SlashCommandId::DraftVoiceover,
            "Generate Draft Voiceover",
            "生成草稿配音",
            "Create a temporary scratch voiceover for timing edits",
            "生成用于粗剪占位的本地草稿配音",
            "Generate a draft scratch voiceover for the timeline script: ",
            "为当前文稿生成草稿占位配音：",
            CatalogIcon::Mic,
            &["tts", "voiceover", "scratch", "配音", "草稿"],
        ),
        (
            SlashCommandId::SummarizeTimeline,
            "Summarize Edit",
            "总结当前剪辑",
            "Review pacing, duration, tracks, and suggested next edits",
            "分析当前节奏、时长、轨道并给出下一步建议",
            "Summarize the current timeline structure, pacing, and suggest the highest-impact next edits.",
            "总结当前时间线的结构与节奏，并给出下一步优化建议。",
            CatalogIcon::MessageSquare,
            &["summary", "review", "feedback", "总结", "审片"],
        ),
    ];

    let mut out = Vec::with_capacity(specs.len());
    for &(id, en_title, zh_title, en_sub, zh_sub, en_prompt, zh_prompt, icon, kws) in specs {
        let slug = id.as_str();
        let mut keywords: Vec<String> = kws.iter().map(|s| (*s).to_string()).collect();
        keywords.push(slug.to_string());
        keywords.push(en_title.to_string());
        keywords.push(zh_title.to_string());
        out.push(CatalogEntry {
            id: format!("slash:{slug}"),
            kind: CatalogKind::SlashCommand,
            title: format!("/{slug} · {}", if zh { zh_title } else { en_title }),
            subtitle: Some(if zh { zh_sub } else { en_sub }.to_string()),
            keywords,
            icon,
            shortcut: None,
            insert_text: format!("/{slug} "),
            prompt_template: Some(if zh { zh_prompt } else { en_prompt }.to_string()),
            payload: CatalogPayload::SlashCommand(id),
        });
    }
    out
}

fn build_coreai_entries(locale: CatalogLocale) -> Vec<CatalogEntry> {
    let zh = locale == CatalogLocale::ZhCn;
    let catalog = global_model_catalog();
    catalog
        .primary_operators()
        .iter()
        .map(|spec| coreai_entry_from_spec(spec, zh))
        .collect()
}

fn coreai_entry_from_spec(spec: &CoreAiModelSpec, zh: bool) -> CatalogEntry {
    // Creator-friendly titles avoiding raw jargon like "VAD" or "ASR".
    let (en_title, zh_title, en_sub, zh_sub, icon, extra_kws): (
        &str,
        &str,
        &str,
        &str,
        CatalogIcon,
        &[&str],
    ) = match spec.id.as_str() {
        "transcribe" => (
            "Transcribe speech",
            "语音转文字",
            "Word-timed transcript using on-device Speech engine",
            "本地原生语音引擎生成逐字时间轴",
            CatalogIcon::Type,
            &["transcribe", "captions", "asr", "subtitle", "转写", "字幕"],
        ),
        "vad" => (
            "Remove silences",
            "智能去停顿 / 静音检测",
            "Find spoken spans vs. quiet gaps for auto-trimming",
            "区分有效人声与空白停顿，用于自动精剪",
            CatalogIcon::Scissors,
            &["silence", "pause", "vad", "trim", "静音", "气口"],
        ),
        "diarization" => (
            "Identify speakers",
            "区分说话人",
            "Cluster dialogue into distinct speakers (S1, S2…)",
            "按声音特征区分访谈中的不同说话人",
            CatalogIcon::UserRound,
            &["speaker", "diarization", "podcast", "说话人"],
        ),
        "beats" => (
            "Detect beats",
            "音乐节拍卡点",
            "Locate BPM, beats, and bar downbeats for rhythm cuts",
            "识别 BPM、拍点与小节重拍，便于卡点",
            CatalogIcon::AudioLines,
            &["beats", "bpm", "music", "tempo", "节拍", "卡点"],
        ),
        "audio_clean" => (
            "Clean up voice",
            "人声降噪",
            "Reduce background noise or separate voice & music",
            "降低背景噪音或分离人声与伴奏",
            CatalogIcon::AudioLines,
            &["denoise", "vocal", "clean", "stems", "降噪", "分轨"],
        ),
        "ocr" => (
            "Read text on screen",
            "提取画面文字",
            "Extract visible multilingual text from images and frames",
            "识别画面中的多语种文字",
            CatalogIcon::ScanText,
            &["ocr", "text", "vision", "文字", "取字"],
        ),
        "faces" => (
            "Track faces",
            "人脸追踪",
            "Detect faces and follow recurring people in the project",
            "检测人脸并按人物聚类跟随",
            CatalogIcon::UserRound,
            &["face", "person", "cluster", "人脸", "人物"],
        ),
        "matte" => (
            "Remove background",
            "智能人像抠像",
            "Create a clean person or foreground mask",
            "自动提取人像或前景主体遮罩",
            CatalogIcon::Layers,
            &["matte", "cutout", "mask", "segment", "抠像", "遮罩"],
        ),
        "upscale" => (
            "Enhance resolution (4×)",
            "画质超分（4×）",
            "Sharpen and enlarge low-res footage on GPU",
            "在 GPU 上进行 4 倍硬件超分放大",
            CatalogIcon::Sparkles,
            &["upscale", "sr", "metalfx", "4x", "超分", "放大"],
        ),
        "scratch_tts" => (
            "Text to speech",
            "文字转语音",
            "Generate temporary local narration for rough cuts",
            "生成用于粗剪占位的本地临时配音",
            CatalogIcon::Mic,
            &["tts", "voiceover", "speech", "配音", "草稿"],
        ),
        _ => (
            &spec.display_name,
            &spec.display_name,
            &spec.apple_framework,
            &spec.summary_zh,
            icon_for_coreai_capability(spec.capability),
            &["ai", "coreai"],
        ),
    };

    let mut keywords: Vec<String> = extra_kws.iter().map(|s| (*s).to_string()).collect();
    keywords.push(spec.id.clone());
    keywords.push(spec.display_name.clone());
    keywords.push(spec.apple_framework.clone());
    keywords.push("ai".into());

    let title = if zh { zh_title } else { en_title }.to_string();
    CatalogEntry {
        id: format!("ai:{}", spec.id),
        kind: CatalogKind::AiCapability,
        title: title.clone(),
        subtitle: Some(if zh { zh_sub } else { en_sub }.to_string()),
        keywords,
        icon,
        shortcut: None,
        insert_text: format!("@ai:{}", spec.id),
        prompt_template: Some(if zh {
            format!("请运行「{zh_title}」分析当前选中片段。")
        } else {
            format!("Run \"{en_title}\" on the selected clip.")
        }),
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

fn build_effect_entries(locale: CatalogLocale) -> Vec<CatalogEntry> {
    let zh = locale == CatalogLocale::ZhCn;
    global_catalog()
        .all()
        .iter()
        .map(|manifest| effect_entry_from_manifest(manifest, zh))
        .collect()
}

fn effect_entry_from_manifest(manifest: &EffectManifest, zh: bool) -> CatalogEntry {
    let is_transition = matches!(
        manifest.category,
        EffectCategory::TransitionTwoInput | EffectCategory::ClipWipeReveal
    );
    let kind = if is_transition {
        CatalogKind::Transition
    } else {
        CatalogKind::Effect
    };
    let category_label = if zh {
        manifest.category.display_zh()
    } else {
        effect_category_en(manifest.category)
    };
    let icon = if is_transition {
        CatalogIcon::ArrowLeftRight
    } else {
        icon_for_effect_category(manifest.category)
    };

    let mut keywords = vec![
        manifest.id.clone(),
        manifest.name.clone(),
        category_label.to_string(),
        effect_category_en(manifest.category).to_string(),
    ];
    // Include stripped slug without `builtin.` and `@1` for effortless search (e.g. "blur").
    let slug = manifest
        .id
        .strip_prefix("builtin.")
        .unwrap_or(&manifest.id)
        .split('@')
        .next()
        .unwrap_or(&manifest.id);
    keywords.push(slug.to_string());
    if is_transition {
        keywords.push("transition".into());
        keywords.push("转场".into());
    } else {
        keywords.push("effect".into());
        keywords.push("特效".into());
    }

    let title = manifest.name.clone();
    CatalogEntry {
        id: format!("effect:{}", manifest.id),
        kind,
        title: title.clone(),
        subtitle: Some(category_label.to_string()),
        keywords,
        icon,
        shortcut: None,
        insert_text: format!("@effect:{}", manifest.id),
        prompt_template: Some(if zh {
            format!("请为当前选中片段应用「{title}」特效。")
        } else {
            format!("Apply the \"{title}\" effect to the selected clip.")
        }),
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

const fn effect_category_en(cat: EffectCategory) -> &'static str {
    match cat {
        EffectCategory::ColorCorrection => "Color Correction",
        EffectCategory::ColorManagementOcio => "Color Management / LUT",
        EffectCategory::BlurAndSharpen => "Blur & Sharpen",
        EffectCategory::DistortAndTransform => "Distort & Transform",
        EffectCategory::KeyingAndMatte => "Keying & Matte",
        EffectCategory::ChannelAndComposite => "Channel & Composite",
        EffectCategory::PerspectiveAnd3D => "Perspective & 3D",
        EffectCategory::StylizeAndGrain => "Stylize & Grain",
        EffectCategory::GenerateAndText => "Generate & Text",
        EffectCategory::SimulationAndParticles => "Simulation & Particles",
        EffectCategory::TimeAndTracking => "Time & Tracking",
        EffectCategory::ImmersiveVr360 => "Immersive VR 360",
        EffectCategory::TransitionTwoInput => "Transition",
        EffectCategory::ClipWipeReveal => "Wipe & Reveal",
        EffectCategory::AudioDsp => "Audio Effects",
        EffectCategory::UtilityAndControls => "Utility & Controls",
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
        }
    }

    #[test]
    fn catalog_contains_all_effects_and_primary_ai_operators() {
        let cat = StaticCatalog::build(CatalogLocale::En);
        let effect_count = cat
            .entries()
            .iter()
            .filter(|e| matches!(e.kind, CatalogKind::Effect | CatalogKind::Transition))
            .count();
        assert_eq!(effect_count, ALL_328_EFFECT_IDS.len());

        let ai_count = cat
            .entries()
            .iter()
            .filter(|e| e.kind == CatalogKind::AiCapability)
            .count();
        assert_eq!(ai_count, global_model_catalog().primary_operators().len());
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
}
