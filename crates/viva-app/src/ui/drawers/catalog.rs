//! Pure, headless catalog, filtering, creator-friendly naming, and availability helpers
//! for the left-rail drawers (Assets, Effects & Transitions, AI Tools).

use std::path::Path;

use gpui_kit_assets::IconName;
use rust_i18n::t;
use viva_apple_sys::CoreAiHardwareStatus;
use viva_coreai::{CoreAiCapability, CoreAiModelSpec};
use viva_effects::{EffectCategory, EffectManifest};

use crate::workbench::{CoreAiGroupFilter, EffectFilter};

/// Active drawer panel opened from the left `IconRail`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DrawerTab {
    Assets,
    Effects,
    AiModels,
}

impl DrawerTab {
    pub fn title_key(self) -> &'static str {
        match self {
            Self::Assets => "drawers.assets.title",
            Self::Effects => "drawers.effects.title",
            Self::AiModels => "drawers.ai.title",
        }
    }

    pub fn rail_label_key(self) -> &'static str {
        match self {
            Self::Assets => "drawers.rail.assets",
            Self::Effects => "drawers.rail.effects",
            Self::AiModels => "drawers.rail.ai_models",
        }
    }

    pub fn icon(self) -> IconName {
        match self {
            Self::Assets => IconName::Folder,
            Self::Effects => IconName::Sparkles,
            Self::AiModels => IconName::WandSparkles,
        }
    }
}

/// Display layout toggle for the Assets drawer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum AssetViewMode {
    #[default]
    List,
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

/// Returns `true` when an effect matches both the category filter and the search query.
/// Matches effect ID, display name, summary, Chinese category label, and localized category label.
/// Whitespace splits AND tokens; `|` splits OR alternatives within a token.
pub fn effect_matches_query(manifest: &EffectManifest, filter: EffectFilter, query: &str) -> bool {
    if !filter.matches(manifest.category) {
        return false;
    }
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return true;
    }
    let localized_cat = t!(effect_category_i18n_key(manifest.category));
    let haystack = format!(
        "{} {} {} {} {}",
        manifest.id,
        manifest.name,
        manifest.summary,
        manifest.category.display_zh(),
        localized_cat
    )
    .to_lowercase();

    trimmed.split_whitespace().all(|token| {
        token
            .split('|')
            .filter(|alt| !alt.is_empty())
            .any(|alt| haystack.contains(&alt.to_lowercase()))
    })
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

/// Returns creator-facing title and description for an AI operator.
/// Primary operators use glossary-aligned localized strings from `locales/drawers.yml`;
/// legacy compatibility entries fall back to their catalog metadata.
pub fn localized_operator_copy(spec: &CoreAiModelSpec) -> (String, String) {
    if !spec.is_legacy_alias
        && let Some((name_key, desc_key)) = ai_operator_i18n_keys(&spec.id)
    {
        return (t!(name_key).into_owned(), t!(desc_key).into_owned());
    }
    if let Some(canon) = spec.canonical_operator_id.as_deref()
        && let Some((name_key, desc_key)) = ai_operator_i18n_keys(canon)
    {
        let suffix = spec.id.clone();
        return (
            format!("{} ({suffix})", t!(name_key)),
            t!(desc_key).into_owned(),
        );
    }
    (spec.display_name.clone(), spec.summary_zh.clone())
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
}
