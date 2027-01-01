//! Pure, headless catalog, filtering, creator-friendly naming, and availability helpers
//! for the left-rail drawers (Assets, Effects & Transitions, AI Tools).

use std::path::Path;

use gpui_kit_assets::IconName;
use rust_i18n::t;
use viva_apple_sys::CoreAiHardwareStatus;
use viva_coreai::{CoreAiCapability, CoreAiModelSpec, MediaAssetEntry};
use viva_effects::{EffectCategory, EffectManifest, EffectParamKind};

use crate::ui::i18n::{AppLocale, current_locale};
use crate::workbench::{CoreAiGroupFilter, EffectFilter};

/// Active drawer panel opened from the left `IconRail`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DrawerTab {
    Assets,
    Documents,
    Compositions,
    Effects,
    AiModels,
}

impl DrawerTab {
    pub fn title_key(self) -> &'static str {
        match self {
            Self::Assets => "drawers.assets.title",
            Self::Documents => "drawers.documents.title",
            Self::Compositions => "drawers.compositions.title",
            Self::Effects => "drawers.effects.title",
            Self::AiModels => "drawers.ai.title",
        }
    }

    pub fn rail_label_key(self) -> &'static str {
        match self {
            Self::Assets => "drawers.rail.assets",
            Self::Documents => "drawers.rail.documents",
            Self::Compositions => "drawers.rail.compositions",
            Self::Effects => "drawers.rail.effects",
            Self::AiModels => "drawers.rail.ai_models",
        }
    }

    pub fn icon(self) -> IconName {
        match self {
            Self::Assets => IconName::Folder,
            Self::Documents => IconName::FileText,
            Self::Compositions => IconName::Layers,
            Self::Effects => IconName::Sparkles,
            Self::AiModels => IconName::WandSparkles,
        }
    }
}

/// Display layout toggle for the Assets drawer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum AssetViewMode {
    List,
    #[default]
    Grid,
}

/// High-level media type for creator-facing badges and icons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AssetKind {
    Video,
    Audio,
    Image,
}

impl AssetKind {
    pub fn label_key(self) -> &'static str {
        match self {
            Self::Video => "drawers.assets.kind_video",
            Self::Audio => "drawers.assets.kind_audio",
            Self::Image => "drawers.assets.kind_image",
        }
    }

    pub fn icon(self) -> IconName {
        match self {
            Self::Video => IconName::Film,
            Self::Audio => IconName::Music,
            Self::Image => IconName::Image,
        }
    }
}

/// Classifies an asset path/name into Video, Audio, or Image.
pub fn classify_asset_kind(media_path: &str, display_name: &str) -> AssetKind {
    let ext = Path::new(media_path)
        .extension()
        .or_else(|| Path::new(display_name).extension())
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tiff" | "tif" | "heic" | "gif" | "svg" => {
            AssetKind::Image
        }
        "wav" | "mp3" | "m4a" | "aac" | "flac" | "aiff" | "aif" | "ogg" | "opus" => {
            AssetKind::Audio
        }
        _ => AssetKind::Video,
    }
}

/// Returns `true` if `path` has a supported video, audio, or image extension for drop import.
pub fn is_supported_media_file(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "mp4"
            | "mov"
            | "m4v"
            | "mkv"
            | "webm"
            | "avi"
            | "wav"
            | "mp3"
            | "m4a"
            | "aac"
            | "flac"
            | "aiff"
            | "aif"
            | "ogg"
            | "png"
            | "jpg"
            | "jpeg"
            | "webp"
            | "bmp"
            | "tiff"
            | "tif"
            | "heic"
    )
}

/// Formats a clip/asset duration compactly for list/grid metadata (`4.2s`, `1:05`).
pub fn format_duration_compact(sec: f64) -> String {
    let safe = if sec.is_finite() && sec > 0.0 {
        sec
    } else {
        0.0
    };
    if safe < 60.0 {
        format!("{safe:.1}s")
    } else {
        let total = safe.round() as u64;
        let mins = total / 60;
        let rem = total % 60;
        if mins >= 60 {
            let hrs = mins / 60;
            format!("{hrs}:{:02}:{rem:02}", mins % 60)
        } else {
            format!("{mins}:{rem:02}")
        }
    }
}

/// Quick search preset chips shown in the Effects drawer: `(i18n_key, query)`.
pub const EFFECT_QUICK_PRESETS: &[(&str, &str)] = &[
    ("drawers.effects.preset.blur", "blur"),
    ("drawers.effects.preset.color_lut", "lut|color|lumetri"),
    ("drawers.effects.preset.grain_glow", "grain|glow"),
    ("drawers.effects.preset.keying", "key|matte"),
    ("drawers.effects.preset.text", "text"),
    ("drawers.effects.preset.transitions", "dissolve|wipe"),
    ("drawers.effects.preset.audio_eq", "eq|reverb|comp"),
];

pub const EFFECT_FILTERS: &[EffectFilter] = &[
    EffectFilter::All,
    EffectFilter::ColorAndOcio,
    EffectFilter::KeyingAndMatte,
    EffectFilter::DistortAndBlur,
    EffectFilter::Sim3DVr,
    EffectFilter::Transitions,
    EffectFilter::AudioDsp,
];

pub fn effect_filter_i18n_key(filter: EffectFilter) -> &'static str {
    match filter {
        EffectFilter::All => "drawers.effects.filter.all",
        EffectFilter::ColorAndOcio => "drawers.effects.filter.color_ocio",
        EffectFilter::KeyingAndMatte => "drawers.effects.filter.keying",
        EffectFilter::DistortAndBlur => "drawers.effects.filter.distort_blur",
        EffectFilter::Sim3DVr => "drawers.effects.filter.sim_3d_vr",
        EffectFilter::Transitions => "drawers.effects.filter.transitions",
        EffectFilter::AudioDsp => "drawers.effects.filter.audio_dsp",
    }
}

pub fn effect_category_i18n_key(cat: EffectCategory) -> &'static str {
    match cat {
        EffectCategory::ColorCorrection => "drawers.effects.category.color_correction",
        EffectCategory::ColorManagementOcio => "drawers.effects.category.color_management_ocio",
        EffectCategory::BlurAndSharpen => "drawers.effects.category.blur_and_sharpen",
        EffectCategory::DistortAndTransform => "drawers.effects.category.distort_and_transform",
        EffectCategory::KeyingAndMatte => "drawers.effects.category.keying_and_matte",
        EffectCategory::ChannelAndComposite => "drawers.effects.category.channel_and_composite",
        EffectCategory::PerspectiveAnd3D => "drawers.effects.category.perspective_and_3d",
        EffectCategory::StylizeAndGrain => "drawers.effects.category.stylize_and_grain",
        EffectCategory::GenerateAndText => "drawers.effects.category.generate_and_text",
        EffectCategory::SimulationAndParticles => {
            "drawers.effects.category.simulation_and_particles"
        }
        EffectCategory::TimeAndTracking => "drawers.effects.category.time_and_tracking",
        EffectCategory::ImmersiveVr360 => "drawers.effects.category.immersive_vr_360",
        EffectCategory::TransitionTwoInput => "drawers.effects.category.transition_two_input",
        EffectCategory::ClipWipeReveal => "drawers.effects.category.clip_wipe_reveal",
        EffectCategory::AudioDsp => "drawers.effects.category.audio_dsp",
        EffectCategory::UtilityAndControls => "drawers.effects.category.utility_and_controls",
    }
}

pub fn effect_category_icon(cat: EffectCategory) -> IconName {
    match cat {
        EffectCategory::ColorCorrection | EffectCategory::ColorManagementOcio => IconName::Palette,
        EffectCategory::BlurAndSharpen => IconName::Droplets,
        EffectCategory::DistortAndTransform => IconName::Maximize2,
        EffectCategory::KeyingAndMatte => IconName::Scissors,
        EffectCategory::ChannelAndComposite => IconName::Layers,
        EffectCategory::PerspectiveAnd3D => IconName::Box,
        EffectCategory::StylizeAndGrain => IconName::Sparkles,
        EffectCategory::GenerateAndText => IconName::Type,
        EffectCategory::SimulationAndParticles => IconName::Activity,
        EffectCategory::TimeAndTracking => IconName::Clock,
        EffectCategory::ImmersiveVr360 => IconName::Eye,
        EffectCategory::TransitionTwoInput | EffectCategory::ClipWipeReveal => IconName::Blend,
        EffectCategory::AudioDsp => IconName::AudioLines,
        EffectCategory::UtilityAndControls => IconName::SlidersHorizontal,
    }
}

/// Maps common built-in effect IDs to bilingual title keys in `locales/drawers.yml`.
pub fn effect_title_i18n_key(effect_id: &str) -> Option<&'static str> {
    match effect_id {
        "builtin.apply-color-lut@1" => Some("drawers.effects.title_map.apply_color_lut"),
        "builtin.lumetri-basic@1" => Some("drawers.effects.title_map.lumetri_basic"),
        "builtin.brightness-contrast@1" => Some("drawers.effects.title_map.brightness_contrast"),
        "builtin.brightness@1" => Some("drawers.effects.title_map.brightness"),
        "builtin.exposure@1" => Some("drawers.effects.title_map.exposure"),
        "builtin.hue-saturation@1" => Some("drawers.effects.title_map.hue_saturation"),
        "builtin.vibrance@1" => Some("drawers.effects.title_map.vibrance"),
        "builtin.saturate@1" => Some("drawers.effects.title_map.saturate"),
        "builtin.curves@1" => Some("drawers.effects.title_map.curves"),
        "builtin.levels@1" => Some("drawers.effects.title_map.levels"),
        "builtin.color-balance@1" => Some("drawers.effects.title_map.color_balance"),
        "builtin.shadow-highlight@1" => Some("drawers.effects.title_map.shadow_highlight"),
        "builtin.black-white@1" => Some("drawers.effects.title_map.black_white"),
        "builtin.tint@1" => Some("drawers.effects.title_map.tint"),
        "builtin.photo-filter@1" => Some("drawers.effects.title_map.photo_filter"),
        "builtin.ocio-file@1" => Some("drawers.effects.title_map.ocio_file"),
        "builtin.ocio-color-space@1" => Some("drawers.effects.title_map.ocio_color_space"),
        "builtin.hdr-tonemap@1" => Some("drawers.effects.title_map.hdr_tonemap"),
        "builtin.gaussian-blur@1" => Some("drawers.effects.title_map.gaussian_blur"),
        "builtin.blur@1" => Some("drawers.effects.title_map.blur"),
        "builtin.box-blur@1" => Some("drawers.effects.title_map.box_blur"),
        "builtin.directional-blur@1" => Some("drawers.effects.title_map.directional_blur"),
        "builtin.radial-blur@1" => Some("drawers.effects.title_map.radial_blur"),
        "builtin.camera-lens-blur@1" => Some("drawers.effects.title_map.camera_lens_blur"),
        "builtin.bilateral-blur@1" => Some("drawers.effects.title_map.bilateral_blur"),
        "builtin.sharpen@1" => Some("drawers.effects.title_map.sharpen"),
        "builtin.unsharp-mask@1" => Some("drawers.effects.title_map.unsharp_mask"),
        "builtin.add-grain@1" => Some("drawers.effects.title_map.add_grain"),
        "builtin.remove-grain@1" => Some("drawers.effects.title_map.remove_grain"),
        "builtin.noise@1" => Some("drawers.effects.title_map.noise"),
        "builtin.glow@1" => Some("drawers.effects.title_map.glow"),
        "builtin.cc-vignette@1" => Some("drawers.effects.title_map.cc_vignette"),
        "builtin.drop-shadow@1" => Some("drawers.effects.title_map.drop_shadow"),
        "builtin.mosaic@1" => Some("drawers.effects.title_map.mosaic"),
        "builtin.mirror@1" => Some("drawers.effects.title_map.mirror"),
        "builtin.transform@1" => Some("drawers.effects.title_map.transform"),
        "builtin.zoom@1" => Some("drawers.effects.title_map.zoom"),
        "builtin.warp-stabilizer@1" => Some("drawers.effects.title_map.warp_stabilizer"),
        "builtin.color-key@1" => Some("drawers.effects.title_map.color_key"),
        "builtin.screen-key@1" => Some("drawers.effects.title_map.screen_key"),
        "builtin.luma-key@1" => Some("drawers.effects.title_map.luma_key"),
        "builtin.linear-color-key@1" => Some("drawers.effects.title_map.linear_color_key"),
        "builtin.spill-suppressor@1" => Some("drawers.effects.title_map.spill_suppressor"),
        "builtin.basic-text@1" => Some("drawers.effects.title_map.basic_text"),
        "builtin.path-text@1" => Some("drawers.effects.title_map.path_text"),
        "builtin.timecode@1" => Some("drawers.effects.title_map.timecode"),
        "builtin.dissolve@1" => Some("drawers.effects.title_map.dissolve"),
        "builtin.linear-dissolve@1" => Some("drawers.effects.title_map.linear_dissolve"),
        "builtin.wipe@1" => Some("drawers.effects.title_map.wipe"),
        "builtin.linear-wipe@1" => Some("drawers.effects.title_map.linear_wipe"),
        "builtin.radial-wipe@1" => Some("drawers.effects.title_map.radial_wipe"),
        "builtin.push@1" => Some("drawers.effects.title_map.push"),
        "builtin.audio-compressor@1" => Some("drawers.effects.title_map.audio_compressor"),
        "builtin.audio-reverb@1" => Some("drawers.effects.title_map.audio_reverb"),
        "builtin.audio-delay@1" => Some("drawers.effects.title_map.audio_delay"),
        "builtin.audio-gate@1" => Some("drawers.effects.title_map.audio_gate"),
        "builtin.audio-deesser@1" => Some("drawers.effects.title_map.audio_deesser"),
        "builtin.parametric-eq@1" => Some("drawers.effects.title_map.parametric_eq"),
        "builtin.bass-treble@1" => Some("drawers.effects.title_map.bass_treble"),
        "builtin.stereo-mixer@1" => Some("drawers.effects.title_map.stereo_mixer"),
        "builtin.upscale@1" => Some("drawers.effects.title_map.upscale"),
        _ => None,
    }
}

/// Returns the localized display title for an effect manifest.
/// In `zh-CN`, common built-in effects resolve to natural Chinese creator titles;
/// all other effects preserve their manifest name.
pub fn localized_effect_title(manifest: &EffectManifest) -> String {
    if current_locale() == AppLocale::ZhCn
        && let Some(key) = effect_title_i18n_key(&manifest.id)
    {
        return t!(key).into_owned();
    }
    manifest.name.clone()
}

/// Common Chinese search keywords mapped to matching English effect stems.
const CHINESE_EFFECT_KEYWORDS: &[(&str, &[&str])] = &[
    ("高斯", &["gaussian"]),
    ("模糊", &["blur"]),
    ("锐化", &["sharpen", "unsharp"]),
    ("颗粒", &["grain", "noise"]),
    (
        "色度键",
        &[
            "color-key",
            "screen-key",
            "linear-color-key",
            "color-difference-key",
            "inner-outer-key",
            "luma-key",
            "key-cleaner",
            "cryptomatte",
        ],
    ),
    (
        "绿幕",
        &[
            "screen-key",
            "color-key",
            "linear-color-key",
            "color-difference-key",
            "spill-suppressor",
            "key-cleaner",
        ],
    ),
    ("辉光", &["glow", "light-burst", "light-rays", "lens-flare"]),
    ("暗角", &["vignette"]),
    (
        "字幕",
        &["basic-text", "path-text", "timecode", "numbers", "text"],
    ),
    ("叠化", &["dissolve"]),
    ("擦除", &["wipe"]),
    (
        "缩放",
        &["zoom", "scale", "magnify", "upscale", "transform"],
    ),
    ("压缩", &["compressor", "compander"]),
    (
        "降噪",
        &[
            "denoise",
            "remove-grain",
            "dust-scratches",
            "audio-gate",
            "deesser",
        ],
    ),
    (
        "均衡",
        &["parametric-eq", "equalize", "bass-treble", "high-low-pass"],
    ),
    ("混响", &["reverb"]),
];

fn camera_log_search_aliases(opt: &str) -> &'static str {
    match opt {
        "sdr-apple" => "apple log apple-log applelog",
        "sdr-apple2" => "apple log 2 apple-log2 applelog2",
        "sdr-sony" => "sony slog slog3 s-log s-log3",
        "sdr-sony-cine" => "sony cine s-cine s-cinetone",
        "sdr-clog2" => "canon clog clog2 c-log c-log2",
        "sdr-clog3" => "canon clog clog3 c-log c-log3",
        "sdr-dlog" => "dji dlog d-log",
        "sdr-dlog2" => "dji dlog2 d-log2",
        "sdr-dlog-pocket4" => "dji dlog pocket4",
        "sdr-dlogm-pocket3" => "dji dlogm d-log-m pocket3",
        "sdr-dlogm-avata2" => "dji dlogm d-log-m avata2",
        "sdr-flog" => "fuji fujifilm flog f-log",
        "sdr-flog2" => "fuji fujifilm flog2 f-log2",
        "sdr-vlog" => "panasonic vlog v-log",
        "sdr-ilog-luna" => "insta360 ilog i-log luna",
        _ => "",
    }
}

fn tokens_match_haystack(haystack: &str, query: &str) -> bool {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return true;
    }
    trimmed.split_whitespace().all(|token| {
        token
            .split('|')
            .filter(|alt| !alt.is_empty())
            .any(|alt| haystack.contains(&alt.to_lowercase()))
    })
}

/// Returns `true` when an effect matches both the category filter and the search query.
/// Matches effect ID, display name, summary, localized titles/categories, enum parameter options
/// (including Camera Log synonyms like `slog3`/`clog3`/`dlog`/`flog2`/`vlog`/`logc`), and common
/// Chinese effect keywords (`高斯`, `模糊`, `绿幕`, `混响`, etc.).
/// Whitespace splits AND tokens; `|` splits OR alternatives within a token.
pub fn effect_matches_query(manifest: &EffectManifest, filter: EffectFilter, query: &str) -> bool {
    if !filter.matches(manifest.category) {
        return false;
    }
    if query.trim().is_empty() {
        return true;
    }
    let cat_key = effect_category_i18n_key(manifest.category);
    let localized_cat_en = t!(cat_key, locale = "en");
    let localized_cat_zh = t!(cat_key, locale = "zh-CN");
    let mut haystack = format!(
        "{} {} {} {} {} {}",
        manifest.id,
        manifest.name,
        manifest.summary,
        manifest.category.display_zh(),
        localized_cat_en,
        localized_cat_zh
    );

    if let Some(title_key) = effect_title_i18n_key(&manifest.id) {
        haystack.push(' ');
        haystack.push_str(&t!(title_key, locale = "en"));
        haystack.push(' ');
        haystack.push_str(&t!(title_key, locale = "zh-CN"));
    }

    for spec in &manifest.params {
        haystack.push(' ');
        haystack.push_str(&spec.name);
        haystack.push(' ');
        haystack.push_str(&spec.label);
        if let EffectParamKind::Enum { options, .. } = &spec.kind {
            for opt in options {
                haystack.push(' ');
                haystack.push_str(opt);
                let aliases = camera_log_search_aliases(opt);
                if !aliases.is_empty() {
                    haystack.push(' ');
                    haystack.push_str(aliases);
                }
            }
        }
    }

    if matches!(
        manifest.id.as_str(),
        "builtin.apply-color-lut@1" | "builtin.ocio-file@1"
    ) {
        haystack.push_str(" logc logc3 logc4 arri red log3g10 bmd cube lut 调色 相机 色彩 还原");
    }

    let base_lower = haystack.to_lowercase();
    let mut enriched = base_lower.clone();
    for &(zh_kw, en_stems) in CHINESE_EFFECT_KEYWORDS {
        if en_stems.iter().any(|stem| base_lower.contains(stem)) {
            enriched.push(' ');
            enriched.push_str(zh_kw);
        }
    }

    tokens_match_haystack(&enriched, query)
}

/// Returns `true` when a media library asset matches the Assets drawer search query.
pub fn asset_matches_query(asset: &MediaAssetEntry, query: &str) -> bool {
    if query.trim().is_empty() {
        return true;
    }
    let kind = classify_asset_kind(&asset.media_path, &asset.display_name);
    let kind_en = t!(kind.label_key(), locale = "en");
    let kind_zh = t!(kind.label_key(), locale = "zh-CN");
    let haystack = format!(
        "{} {} {} {} {}",
        asset.display_name, asset.asset_id, asset.media_path, kind_en, kind_zh
    )
    .to_lowercase();
    tokens_match_haystack(&haystack, query)
}

/// Returns `true` when a CoreAI model operator matches the AI Tools drawer search query.
pub fn ai_operator_matches_query(spec: &CoreAiModelSpec, query: &str) -> bool {
    if query.trim().is_empty() {
        return true;
    }
    let (title, description) = localized_operator_copy(spec);
    let cap_key = ai_capability_i18n_key(spec.capability);
    let cap_en = t!(cap_key, locale = "en");
    let cap_zh = t!(cap_key, locale = "zh-CN");
    let haystack = format!(
        "{} {} {} {} {} {} {} {}",
        spec.id,
        spec.display_name,
        spec.apple_framework,
        spec.summary_zh,
        title,
        description,
        cap_en,
        cap_zh
    )
    .to_lowercase();
    tokens_match_haystack(&haystack, query)
}

pub const AI_GROUP_FILTERS: &[CoreAiGroupFilter] = &[
    CoreAiGroupFilter::All,
    CoreAiGroupFilter::SpeechAndAsr,
    CoreAiGroupFilter::AudioAndMusic,
    CoreAiGroupFilter::VisionAndVlm,
    CoreAiGroupFilter::FaceMattingSr,
    CoreAiGroupFilter::NativeRuntime,
];

pub fn ai_group_i18n_key(group: CoreAiGroupFilter) -> &'static str {
    match group {
        CoreAiGroupFilter::All => "drawers.ai.group.all",
        CoreAiGroupFilter::SpeechAndAsr => "drawers.ai.group.speech",
        CoreAiGroupFilter::AudioAndMusic => "drawers.ai.group.audio",
        CoreAiGroupFilter::VisionAndVlm => "drawers.ai.group.vision",
        CoreAiGroupFilter::FaceMattingSr => "drawers.ai.group.enhance",
        CoreAiGroupFilter::NativeRuntime => "drawers.ai.group.system",
    }
}

pub fn ai_capability_i18n_key(cap: CoreAiCapability) -> &'static str {
    match cap {
        CoreAiCapability::Transcribe => "drawers.ai.cap.transcribe",
        CoreAiCapability::WordAlignment => "drawers.ai.cap.word_alignment",
        CoreAiCapability::VoiceActivity => "drawers.ai.cap.voice_activity",
        CoreAiCapability::SpeakerDiarization => "drawers.ai.cap.speaker_diarization",
        CoreAiCapability::SpeechSynthesis => "drawers.ai.cap.speech_synthesis",
        CoreAiCapability::VoiceCloning => "drawers.ai.cap.voice_cloning",
        CoreAiCapability::AudioUnderstanding => "drawers.ai.cap.audio_understanding",
        CoreAiCapability::MusicTagging => "drawers.ai.cap.music_tagging",
        CoreAiCapability::BeatTracking => "drawers.ai.cap.beat_tracking",
        CoreAiCapability::SpeechDenoise => "drawers.ai.cap.speech_denoise",
        CoreAiCapability::VocalSeparation => "drawers.ai.cap.vocal_separation",
        CoreAiCapability::VisualDecision => "drawers.ai.cap.visual_decision",
        CoreAiCapability::VisualDescription => "drawers.ai.cap.visual_description",
        CoreAiCapability::ImageTextEmbedding => "drawers.ai.cap.image_text_embedding",
        CoreAiCapability::Ocr => "drawers.ai.cap.ocr",
        CoreAiCapability::FaceDetection => "drawers.ai.cap.face_detection",
        CoreAiCapability::FaceRecognition => "drawers.ai.cap.face_recognition",
        CoreAiCapability::Matting => "drawers.ai.cap.matting",
        CoreAiCapability::SuperResolution => "drawers.ai.cap.super_resolution",
        CoreAiCapability::NativeSystemRuntime => "drawers.ai.cap.native_system_runtime",
    }
}

/// Maps canonical primary (and direct secondary) operator IDs to creator-friendly
/// `(title_key, description_key)` pairs in `locales/drawers.yml`.
pub fn ai_operator_i18n_keys(operator_id: &str) -> Option<(&'static str, &'static str)> {
    match operator_id {
        "transcribe" => Some((
            "drawers.ai.op.transcribe_name",
            "drawers.ai.op.transcribe_desc",
        )),
        "vad" => Some(("drawers.ai.op.vad_name", "drawers.ai.op.vad_desc")),
        "diarization" => Some((
            "drawers.ai.op.diarization_name",
            "drawers.ai.op.diarization_desc",
        )),
        "beats" => Some(("drawers.ai.op.beats_name", "drawers.ai.op.beats_desc")),
        "audio_clean" => Some((
            "drawers.ai.op.audio_clean_name",
            "drawers.ai.op.audio_clean_desc",
        )),
        "denoise" => Some(("drawers.ai.op.denoise_name", "drawers.ai.op.denoise_desc")),
        "vocal_split" => Some((
            "drawers.ai.op.vocal_split_name",
            "drawers.ai.op.vocal_split_desc",
        )),
        "ocr" => Some(("drawers.ai.op.ocr_name", "drawers.ai.op.ocr_desc")),
        "faces" => Some(("drawers.ai.op.faces_name", "drawers.ai.op.faces_desc")),
        "matte" => Some(("drawers.ai.op.matte_name", "drawers.ai.op.matte_desc")),
        "upscale" => Some(("drawers.ai.op.upscale_name", "drawers.ai.op.upscale_desc")),
        "scratch_tts" => Some((
            "drawers.ai.op.scratch_tts_name",
            "drawers.ai.op.scratch_tts_desc",
        )),
        _ => None,
    }
}

pub fn ai_capability_icon(cap: CoreAiCapability) -> IconName {
    match cap {
        CoreAiCapability::Transcribe | CoreAiCapability::WordAlignment => IconName::Mic,
        CoreAiCapability::VoiceActivity => IconName::Scissors,
        CoreAiCapability::SpeakerDiarization => IconName::Users,
        CoreAiCapability::SpeechSynthesis | CoreAiCapability::VoiceCloning => IconName::Volume2,
        CoreAiCapability::AudioUnderstanding
        | CoreAiCapability::SpeechDenoise
        | CoreAiCapability::VocalSeparation => IconName::AudioWaveform,
        CoreAiCapability::MusicTagging | CoreAiCapability::BeatTracking => IconName::Music,
        CoreAiCapability::VisualDecision | CoreAiCapability::VisualDescription => IconName::Film,
        CoreAiCapability::ImageTextEmbedding => IconName::Search,
        CoreAiCapability::Ocr => IconName::Type,
        CoreAiCapability::FaceDetection | CoreAiCapability::FaceRecognition => IconName::ScanFace,
        CoreAiCapability::Matting => IconName::Eraser,
        CoreAiCapability::SuperResolution => IconName::ZoomIn,
        CoreAiCapability::NativeSystemRuntime => IconName::Cpu,
    }
}

/// Hardware/system availability state shown on each AI tool card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AiToolAvailability {
    Ready,
    Unavailable,
}

impl AiToolAvailability {
    pub fn label_key(self) -> &'static str {
        match self {
            Self::Ready => "drawers.ai.status_ready",
            Self::Unavailable => "drawers.ai.status_unavailable",
        }
    }
}

/// Checks whether a `CoreAiModelSpec` is runnable on the current machine using
/// `CoreAiHardwareStatus`. When hardware telemetry is absent (e.g. headless test),
/// zero-download operators default to `Ready`.
pub fn check_operator_availability(
    spec: &CoreAiModelSpec,
    hardware: Option<&CoreAiHardwareStatus>,
) -> AiToolAvailability {
    let Some(hw) = hardware else {
        return if spec.zero_download_system_ready {
            AiToolAvailability::Ready
        } else {
            AiToolAvailability::Unavailable
        };
    };

    let ready = match spec.capability {
        CoreAiCapability::Transcribe
        | CoreAiCapability::WordAlignment
        | CoreAiCapability::VoiceActivity => hw.speech_analyzer_on_device || hw.unified_memory,
        CoreAiCapability::AudioUnderstanding | CoreAiCapability::MusicTagging => {
            hw.sound_analysis_ready || hw.unified_memory
        }
        CoreAiCapability::Ocr
        | CoreAiCapability::FaceDetection
        | CoreAiCapability::FaceRecognition
        | CoreAiCapability::Matting => hw.vision_neural_engine_ready,
        CoreAiCapability::SuperResolution => hw.metalfx_spatial_scaler_supported,
        CoreAiCapability::VisualDescription | CoreAiCapability::VisualDecision => {
            hw.foundation_models_on_device_available
                || hw.media_intelligence_available
                || hw.vision_neural_engine_ready
        }
        CoreAiCapability::ImageTextEmbedding => hw.vision_neural_engine_ready,
        CoreAiCapability::SpeakerDiarization
        | CoreAiCapability::BeatTracking
        | CoreAiCapability::SpeechDenoise
        | CoreAiCapability::VocalSeparation
        | CoreAiCapability::SpeechSynthesis
        | CoreAiCapability::VoiceCloning => true,
        CoreAiCapability::NativeSystemRuntime => {
            hw.coreai_compute_stream_ready || hw.webkit_route_c_ready || hw.unified_memory
        }
    };

    if ready {
        AiToolAvailability::Ready
    } else {
        AiToolAvailability::Unavailable
    }
}

pub fn ai_capability_desc_i18n_key(cap: CoreAiCapability) -> &'static str {
    match cap {
        CoreAiCapability::Transcribe => "drawers.ai.cap_desc.transcribe",
        CoreAiCapability::WordAlignment => "drawers.ai.cap_desc.word_alignment",
        CoreAiCapability::VoiceActivity => "drawers.ai.cap_desc.voice_activity",
        CoreAiCapability::SpeakerDiarization => "drawers.ai.cap_desc.speaker_diarization",
        CoreAiCapability::SpeechSynthesis => "drawers.ai.cap_desc.speech_synthesis",
        CoreAiCapability::VoiceCloning => "drawers.ai.cap_desc.voice_cloning",
        CoreAiCapability::AudioUnderstanding => "drawers.ai.cap_desc.audio_understanding",
        CoreAiCapability::MusicTagging => "drawers.ai.cap_desc.music_tagging",
        CoreAiCapability::BeatTracking => "drawers.ai.cap_desc.beat_tracking",
        CoreAiCapability::SpeechDenoise => "drawers.ai.cap_desc.speech_denoise",
        CoreAiCapability::VocalSeparation => "drawers.ai.cap_desc.vocal_separation",
        CoreAiCapability::VisualDecision => "drawers.ai.cap_desc.visual_decision",
        CoreAiCapability::VisualDescription => "drawers.ai.cap_desc.visual_description",
        CoreAiCapability::ImageTextEmbedding => "drawers.ai.cap_desc.image_text_embedding",
        CoreAiCapability::Ocr => "drawers.ai.cap_desc.ocr",
        CoreAiCapability::FaceDetection => "drawers.ai.cap_desc.face_detection",
        CoreAiCapability::FaceRecognition => "drawers.ai.cap_desc.face_recognition",
        CoreAiCapability::Matting => "drawers.ai.cap_desc.matting",
        CoreAiCapability::SuperResolution => "drawers.ai.cap_desc.super_resolution",
        CoreAiCapability::NativeSystemRuntime => "drawers.ai.cap_desc.native_system_runtime",
    }
}

/// Returns creator-facing title and description for an AI operator in the active UI locale.
/// Primary operators use glossary-aligned localized strings from `locales/drawers.yml`;
/// unmapped legacy entries use capability-based English descriptions in `AppLocale::En`
/// so Chinese `summary_zh` never leaks into the English UI.
pub fn localized_operator_copy(spec: &CoreAiModelSpec) -> (String, String) {
    localized_operator_copy_for_locale(spec, current_locale())
}

/// Locale-explicit helper backing [`localized_operator_copy`].
pub fn localized_operator_copy_for_locale(
    spec: &CoreAiModelSpec,
    locale: AppLocale,
) -> (String, String) {
    let loc = locale.code();
    if !spec.is_legacy_alias
        && let Some((name_key, desc_key)) = ai_operator_i18n_keys(&spec.id)
    {
        return (
            t!(name_key, locale = loc).into_owned(),
            t!(desc_key, locale = loc).into_owned(),
        );
    }
    if let Some(canon) = spec.canonical_operator_id.as_deref()
        && let Some((name_key, desc_key)) = ai_operator_i18n_keys(canon)
    {
        let suffix = spec.id.clone();
        return (
            format!("{} ({suffix})", t!(name_key, locale = loc)),
            t!(desc_key, locale = loc).into_owned(),
        );
    }
    match locale {
        AppLocale::En => {
            let cap_title = t!(ai_capability_i18n_key(spec.capability), locale = loc).into_owned();
            let desc = t!(
                ai_capability_desc_i18n_key(spec.capability),
                locale = loc,
                framework = spec.apple_framework.as_str()
            )
            .into_owned();
            (format!("{cap_title} ({})", spec.id), desc)
        }
        AppLocale::ZhCn => (spec.display_name.clone(), spec.summary_zh.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use viva_coreai::{PRIMARY_NATIVE_OPERATOR_IDS, global_model_catalog};
    use viva_effects::global_catalog;

    #[test]
    fn classify_and_supported_media_extensions() {
        assert_eq!(
            classify_asset_kind("@project/media/a.mp4", "a.mp4"),
            AssetKind::Video
        );
        assert_eq!(
            classify_asset_kind("@project/media/b.WAV", "b.WAV"),
            AssetKind::Audio
        );
        assert_eq!(
            classify_asset_kind("@project/media/c.png", "c.png"),
            AssetKind::Image
        );
        assert!(is_supported_media_file(Path::new("/tmp/clip.mov")));
        assert!(is_supported_media_file(Path::new("/tmp/vo.m4a")));
        assert!(is_supported_media_file(Path::new("/tmp/cover.webp")));
        assert!(!is_supported_media_file(Path::new("/tmp/notes.txt")));
        assert!(!is_supported_media_file(Path::new("/tmp/noext")));
    }

    #[test]
    fn format_duration_compact_handles_seconds_minutes_hours() {
        assert_eq!(format_duration_compact(0.0), "0.0s");
        assert_eq!(format_duration_compact(-3.0), "0.0s");
        assert_eq!(format_duration_compact(4.26), "4.3s");
        assert_eq!(format_duration_compact(65.0), "1:05");
        assert_eq!(format_duration_compact(3661.0), "1:01:01");
    }

    #[test]
    fn all_primary_operators_have_creator_friendly_i18n_keys() {
        for &op_id in PRIMARY_NATIVE_OPERATOR_IDS {
            let pair = ai_operator_i18n_keys(op_id);
            assert!(
                pair.is_some(),
                "missing creator-friendly i18n keys for primary operator '{op_id}'"
            );
            let (name_key, desc_key) = pair.unwrap();
            let name = t!(name_key, locale = "en");
            assert!(!name.contains("VAD"), "operator {op_id} leaks VAD jargon");
            assert!(!name.contains("ASR"), "operator {op_id} leaks ASR jargon");
            assert!(!name.contains("VLM"), "operator {op_id} leaks VLM jargon");
            assert!(!name.contains("NPU"), "operator {op_id} leaks NPU jargon");
            let desc = t!(desc_key, locale = "en");
            assert!(!desc.is_empty());
        }
    }

    #[test]
    fn effect_matches_query_supports_and_or_tokens() {
        let cat = global_catalog();
        let hits: Vec<_> = cat
            .all()
            .iter()
            .filter(|m| effect_matches_query(m, EffectFilter::All, "blur|glow"))
            .collect();
        assert!(!hits.is_empty());

        let gaussian: Vec<_> = cat
            .all()
            .iter()
            .filter(|m| effect_matches_query(m, EffectFilter::DistortAndBlur, "gaussian"))
            .collect();
        assert!(!gaussian.is_empty());
        assert!(gaussian.len() < 15);
    }

    #[test]
    fn effect_matches_query_covers_camera_luts_and_chinese_keywords() {
        let cat = global_catalog();
        let lut = cat
            .get("builtin.apply-color-lut@1")
            .expect("apply-color-lut manifest");
        for kw in ["slog3", "clog3", "dlog", "flog2", "vlog", "logc"] {
            assert!(
                effect_matches_query(lut, EffectFilter::All, kw),
                "expected builtin.apply-color-lut@1 to match '{kw}'"
            );
        }

        let gaussian = cat
            .get("builtin.gaussian-blur@1")
            .expect("gaussian-blur manifest");
        assert!(effect_matches_query(gaussian, EffectFilter::All, "高斯"));
        assert!(effect_matches_query(gaussian, EffectFilter::All, "模糊"));

        for zh_kw in [
            "高斯",
            "模糊",
            "锐化",
            "颗粒",
            "色度键",
            "绿幕",
            "辉光",
            "暗角",
            "字幕",
            "叠化",
            "擦除",
            "缩放",
            "压缩",
            "降噪",
            "均衡",
            "混响",
        ] {
            let matches: Vec<_> = cat
                .all()
                .iter()
                .filter(|m| effect_matches_query(m, EffectFilter::All, zh_kw))
                .collect();
            assert!(
                !matches.is_empty(),
                "expected at least one effect matching Chinese keyword '{zh_kw}'"
            );
        }
    }

    #[test]
    fn localized_operator_copy_returns_english_for_all_46_models() {
        let model_cat = global_model_catalog();
        assert_eq!(model_cat.all().len(), 46);
        for spec in model_cat.all() {
            let (title, desc) = localized_operator_copy_for_locale(spec, AppLocale::En);
            assert!(
                !title.is_empty() && !desc.is_empty(),
                "empty localized copy for model '{}'",
                spec.id
            );
            assert!(
                !title
                    .chars()
                    .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
                "English title for '{}' leaked CJK characters: '{title}'",
                spec.id
            );
            assert!(
                !desc.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c)),
                "English description for '{}' leaked CJK characters: '{desc}'",
                spec.id
            );
        }
    }

    #[test]
    fn asset_and_ai_search_helpers_filter_cleanly() {
        let asset = MediaAssetEntry {
            asset_id: "local-interview".into(),
            display_name: "Interview_Take01.mp4".into(),
            media_path: "@project/media/Interview_Take01.mp4".into(),
            duration_sec: 12.0,
            width: Some(1920),
            height: Some(1080),
            words: vec![],
            analyzed_spans: vec![],
            issued_receipts: std::collections::HashSet::new(),
        };
        assert!(asset_matches_query(&asset, ""));
        assert!(asset_matches_query(&asset, "interview"));
        assert!(asset_matches_query(&asset, "video"));
        assert!(asset_matches_query(&asset, "视频"));
        assert!(!asset_matches_query(&asset, "audio"));

        let model_cat = global_model_catalog();
        let ocr = model_cat.get("ocr").expect("ocr operator");
        assert!(ai_operator_matches_query(ocr, "ocr"));
        assert!(ai_operator_matches_query(ocr, "text"));
        assert!(ai_operator_matches_query(ocr, "文字"));
        assert!(!ai_operator_matches_query(ocr, "beats"));
    }

    #[test]
    fn hardware_availability_reflects_platform_flags() {
        let model_cat = global_model_catalog();
        let upscale = model_cat.get("upscale").unwrap();
        let matte = model_cat.get("matte").unwrap();

        let hw_unavailable = CoreAiHardwareStatus {
            platform: "macOS".into(),
            sdk: "test".into(),
            metal_device: "none".into(),
            unified_memory: false,
            recommended_max_working_set_bytes: 0,
            coreai_compute_stream_ready: false,
            coreai_model_cache_ready: false,
            foundation_models_on_device_available: false,
            private_cloud_compute_available: false,
            media_intelligence_available: false,
            speech_analyzer_on_device: false,
            vision_neural_engine_ready: false,
            sound_analysis_ready: false,
            metalfx_spatial_scaler_supported: false,
            webkit_route_c_ready: false,
        };
        assert_eq!(
            check_operator_availability(upscale, Some(&hw_unavailable)),
            AiToolAvailability::Unavailable
        );
        assert_eq!(
            check_operator_availability(matte, Some(&hw_unavailable)),
            AiToolAvailability::Unavailable
        );

        let mut hw_ready = hw_unavailable;
        hw_ready.metalfx_spatial_scaler_supported = true;
        hw_ready.vision_neural_engine_ready = true;
        assert_eq!(
            check_operator_availability(upscale, Some(&hw_ready)),
            AiToolAvailability::Ready
        );
        assert_eq!(
            check_operator_availability(matte, Some(&hw_ready)),
            AiToolAvailability::Ready
        );
    }

    #[test]
    fn drawer_tabs_and_bilingual_drawers_locale_have_full_parity() {
        use std::collections::{BTreeMap, BTreeSet};

        // 1. All 5 DrawerTab variants resolve non-empty in both en and zh-CN
        for tab in [
            DrawerTab::Assets,
            DrawerTab::Documents,
            DrawerTab::Compositions,
            DrawerTab::Effects,
            DrawerTab::AiModels,
        ] {
            for key in [tab.title_key(), tab.rail_label_key()] {
                let en = t!(key, locale = "en");
                let zh = t!(key, locale = "zh-CN");
                assert!(!en.is_empty() && en.as_ref() != key, "missing en for {key}");
                assert!(
                    !zh.is_empty() && zh.as_ref() != key,
                    "missing zh-CN for {key}"
                );
            }
        }

        // 2. Parse locales/drawers.yml and assert 100% en <-> zh-CN key & placeholder parity
        let raw = include_str!("../../../locales/drawers.yml");
        let mut stack: Vec<(usize, String)> = Vec::new();
        let mut entries: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let indent = line.len() - line.trim_start_matches(' ').len();
            let Some((raw_k, raw_v)) = trimmed.split_once(':') else {
                continue;
            };
            let key = raw_k
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .to_string();
            let val = raw_v.trim();
            if indent == 0 && key == "_version" {
                assert_eq!(val, "2");
                continue;
            }
            while stack.last().is_some_and(|(ind, _)| *ind >= indent) {
                stack.pop();
            }
            if val.is_empty() || val.starts_with('#') {
                stack.push((indent, key));
                continue;
            }
            if (key == "en" || key == "zh-CN") && !stack.is_empty() {
                let dotted = stack
                    .iter()
                    .map(|(_, k)| k.as_str())
                    .collect::<Vec<_>>()
                    .join(".");
                entries
                    .entry(dotted)
                    .or_default()
                    .insert(key, val.trim_matches('"').to_string());
            } else {
                stack.push((indent, key));
            }
        }

        assert!(
            entries.len() > 200,
            "expected > 200 bilingual drawer keys, got {}",
            entries.len()
        );
        let extract_placeholders = |s: &str| -> BTreeSet<String> {
            let mut set = BTreeSet::new();
            let mut rest = s;
            while let Some(pos) = rest.find("%{") {
                rest = &rest[pos + 2..];
                if let Some(end) = rest.find('}') {
                    set.insert(rest[..end].to_string());
                    rest = &rest[end + 1..];
                } else {
                    break;
                }
            }
            set
        };
        for (k, langs) in &entries {
            let en = langs
                .get("en")
                .unwrap_or_else(|| panic!("missing en translation for '{k}'"));
            let zh = langs
                .get("zh-CN")
                .unwrap_or_else(|| panic!("missing zh-CN translation for '{k}'"));
            assert_eq!(
                extract_placeholders(en),
                extract_placeholders(zh),
                "placeholder mismatch for '{k}': en={en:?} vs zh-CN={zh:?}"
            );
        }
    }
}
