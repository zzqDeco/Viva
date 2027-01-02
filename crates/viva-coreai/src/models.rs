//! Native Apple Silicon media perception operators & backward-compatible legacy catalog
//! for `viva-coreai`.
//!
//! Converges perception onto **10 canonical zero-download macOS native operators**
//! (`PRIMARY_NATIVE_OPERATOR_IDS`): `transcribe`, `vad`, `diarization`, `beats`, `audio_clean`
//! (plus `denoise` & `vocal_split`), `ocr`, `faces`, `matte`, `upscale`, and `scratch_tts`,
//! while transparently resolving all 46 legacy model IDs (`ALL_46_MODEL_IDS`) via lightweight
//! compatibility aliases.

use crate::asset_registry::{CachedSpecializationRecord, CoreAiAssetRegistry};
use crate::dsp_audio::{
    SpeakerTurn, SpeechSegment, TranscriptResult, VoiceReferenceProfile, analyze_reference_voice,
    apply_voice_clone_timbre_transfer, load_audio_any_container, run_beat_tracking, run_silero_vad,
    run_speaker_diarization, run_speech_denoise_48k, run_transcribe_or_align, run_vocal_separation,
};
use crate::media_map::{AnalyzedSpan, MediaAssetEntry, MediaMap, MediaObservation};
use crate::vision_upscale::{
    RecognizedFace, VisualImageTelemetry, run_sface_recognition_in_project,
    run_super_resolution_x4, run_super_resolution_x4_rgba, run_visual_analysis_on_image,
};
use anyhow::{Context, Result, bail};
use image::{DynamicImage, ImageFormat, RgbaImage};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use viva_apple_sys::{
    CoreAiAssetInspection, CoreAiHardwareStatus, FoundationModelReply, SoundClassificationTag,
    VisionFaceObservation, VisionOcrObservation, decode_video_frame_rgba, foundation_model_respond,
    nl_sentence_embedding, probe_media_file, query_coreai_hardware_status, sound_classify_audio,
    tts_synthesize_to_wav, vision_detect_faces, vision_foreground_subject_mask_png,
    vision_image_feature_print, vision_person_segmentation_png, vision_recognize_text,
};

static TEMP_VIDEO_FRAME_SEQ: AtomicU64 = AtomicU64::new(1);

/// Canonical 10 zero-download macOS native media perception operators.
///
/// Direct editorial reasoning, shot selection, and aesthetic orchestration belong to the external
/// ACP Coding Agent; `viva-coreai` focuses strictly on fast, zero-download on-device perception
/// and DSP operators (plus explicitly draft-labeled `scratch_tts`).
pub const PRIMARY_NATIVE_OPERATOR_IDS: &[&str] = &[
    "transcribe",
    "vad",
    "diarization",
    "beats",
    "audio_clean",
    "ocr",
    "faces",
    "matte",
    "upscale",
    "scratch_tts",
];

/// Maps any canonical operator ID, secondary audio alias (`denoise`, `vocal_split`), or legacy
/// model ID from `ALL_46_MODEL_IDS` to its canonical primary native operator ID.
///
/// Deprecated non-model runtime entries (`node`, `ffmpeg`, etc.) and legacy visual/embedding
/// entries return `None`.
pub fn resolve_legacy_model_alias(id: &str) -> Option<&'static str> {
    match id {
        "transcribe"
        | "sensevoice-small-int8"
        | "funasr-nano-int8"
        | "cohere-transcribe-2-nano-onnx"
        | "whisper-large-v3-turbo-int8"
        | "whisper-small-int8"
        | "align-en-wav2vec2"
        | "align-en-wav2vec2-onnx"
        | "align-zh-wav2vec2"
        | "align-zh-wav2vec2-onnx"
        | "align-multilingual-qwen3"
        | "align-multilingual-qwen3-onnx" => Some("transcribe"),
        "vad" | "silero-vad" => Some("vad"),
        "diarization" | "speaker-diarization" => Some("diarization"),
        "beats" | "beat-this" => Some("beats"),
        "audio_clean" | "denoise" | "dpdfnet2-48k" | "vocal_split" | "uvr-mdx-voc-ft" => {
            Some("audio_clean")
        }
        "ocr" | "ppocr-v4" => Some("ocr"),
        "faces" | "yunet" | "ultraface" | "sface" => Some("faces"),
        "matte" | "mediapipe-selfie" => Some("matte"),
        "upscale" | "real-esrgan-x4" | "realesr-general-x4v3" => Some("upscale"),
        "scratch_tts"
        | "qwen3-tts-0-6b-mlx8"
        | "qwen3-tts-0-6b-onnx-int4"
        | "qwen3-tts-0-6b-base-mlx8" => Some("scratch_tts"),
        _ => None,
    }
}

/// Legacy compatibility list of all 46 historical model & runtime IDs.
/// Prefer `PRIMARY_NATIVE_OPERATOR_IDS` and `CoreAiModelCatalog::primary_operators()` for new UI/API surfaces.
pub const ALL_46_MODEL_IDS: &[&str] = &[
    "align-en-wav2vec2",
    "align-en-wav2vec2-onnx",
    "align-multilingual-qwen3",
    "align-multilingual-qwen3-onnx",
    "align-zh-wav2vec2",
    "align-zh-wav2vec2-onnx",
    "ast-audioset",
    "beat-this",
    "chrome-headless-shell",
    "clap-general",
    "clap-music",
    "claude-agent-sdk",
    "cohere-transcribe-2-nano-onnx",
    "cua-driver",
    "dpdfnet2-48k",
    "embeddinggemma-2-740m-litert",
    "ffmpeg",
    "funasr-nano-int8",
    "intern-decision-0-8b-mlx8",
    "intern-decision-0-8b-onnx-q8",
    "intern-decision-2b-mlx4",
    "intern-decision-2b-onnx-q4",
    "litert-python",
    "mediapipe-selfie",
    "mlx-python",
    "node",
    "ppocr-v4",
    "qwen3-5-2b-mlx4",
    "qwen3-5-2b-onnx-q4",
    "qwen3-tts-0-6b-base-mlx8",
    "qwen3-tts-0-6b-mlx8",
    "qwen3-tts-0-6b-onnx-int4",
    "real-esrgan-x4",
    "realesr-general-x4v3",
    "sensevoice-small-int8",
    "sface",
    "siglip2-base-mlx8",
    "siglip2-base-onnx",
    "silero-vad",
    "speaker-diarization",
    "ultraface",
    "uvr-mdx-voc-ft",
    "whisper-large-v3-turbo-int8",
    "whisper-small-int8",
    "yt-dlp",
    "yunet",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CoreAiCapability {
    Transcribe,
    WordAlignment,
    VoiceActivity,
    SpeakerDiarization,
    VisualDecision,
    VisualDescription,
    ImageTextEmbedding,
    Ocr,
    FaceDetection,
    FaceRecognition,
    Matting,
    SuperResolution,
    BeatTracking,
    MusicTagging,
    AudioUnderstanding,
    SpeechDenoise,
    VocalSeparation,
    SpeechSynthesis,
    VoiceCloning,
    NativeSystemRuntime,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AppleCoreAiDriver {
    /// `CoreAI.framework` (`CoreAIRuntime.AIModel.specialize` + `ComputeStream` on ANE/Metal)
    CoreAiRuntimeModel,
    /// `Speech.framework` (`SpeechAnalyzer` + `SpeechTranscriber` + `SpeechDetector`)
    SpeechFrameworkAne,
    /// `FoundationModels.framework` (`SystemLanguageModel` + `LanguageModelSession`)
    FoundationModelsAne,
    /// `MediaIntelligence.framework` (`VideoAnalyzer` + `FaceGroupAnalyzer`)
    MediaIntelligenceAne,
    /// `Vision.framework` (`VNGenerateForegroundInstanceMaskRequest`, `VNRecognizeTextRequest`, etc.)
    VisionNeuralEngine,
    /// `SoundAnalysis.framework` (`SNClassifySoundRequest` v1 300+ classes)
    SoundAnalysisAne,
    /// `AVFAudio.framework` (`AVSpeechSynthesizer` neural voices)
    AvfAudioSynthesizer,
    /// `MetalFX.framework` (`MTLFXSpatialScaler` hardware upscaling)
    MetalFxSpatialScaler,
    /// `Accelerate.framework` (`vDSP` spectral flux, Wiener denoise, STFT separation)
    AccelerateVdspCoreAi,
    /// Native macOS subsystem (`Tokio`, `VideoToolbox`, `WKWebView` Route-C, `ACP`, `Accessibility`)
    MacOsNativeSubsystem,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoreAiModelSpec {
    pub id: String,
    pub display_name: String,
    pub capability: CoreAiCapability,
    pub driver: AppleCoreAiDriver,
    pub apple_framework: String,
    pub accelerators: Vec<String>,
    pub zero_download_system_ready: bool,
    pub supports_custom_coreai_bundle: bool,
    pub summary_zh: String,
    #[serde(default)]
    pub is_legacy_alias: bool,
    #[serde(default)]
    pub canonical_operator_id: Option<String>,
}

pub struct CoreAiModelCatalog {
    primary: Vec<CoreAiModelSpec>,
    ordered: Vec<CoreAiModelSpec>,
    by_id: HashMap<String, CoreAiModelSpec>,
}

static MODEL_CATALOG: OnceLock<CoreAiModelCatalog> = OnceLock::new();

pub fn global_model_catalog() -> &'static CoreAiModelCatalog {
    MODEL_CATALOG.get_or_init(CoreAiModelCatalog::build)
}

impl CoreAiModelCatalog {
    pub fn build() -> Self {
        let mut primary = Vec::with_capacity(PRIMARY_NATIVE_OPERATOR_IDS.len());
        let mut ordered = Vec::with_capacity(ALL_46_MODEL_IDS.len());
        let mut by_id =
            HashMap::with_capacity(PRIMARY_NATIVE_OPERATOR_IDS.len() + ALL_46_MODEL_IDS.len() + 2);

        for &id in PRIMARY_NATIVE_OPERATOR_IDS {
            let spec = build_primary_operator_spec(id);
            by_id.insert(id.to_string(), spec.clone());
            primary.push(spec);
        }
        // Secondary direct audio operator names (`denoise` & `vocal_split`) under `audio_clean`
        for secondary_id in ["denoise", "vocal_split"] {
            let spec = build_primary_operator_spec(secondary_id);
            by_id.insert(secondary_id.to_string(), spec);
        }

        for &id in ALL_46_MODEL_IDS {
            let mut spec = build_model_spec(id);
            spec.is_legacy_alias = true;
            spec.canonical_operator_id = resolve_legacy_model_alias(id).map(String::from);
            if spec.capability == CoreAiCapability::NativeSystemRuntime {
                spec.supports_custom_coreai_bundle = false;
            }
            by_id.insert(id.to_string(), spec.clone());
            ordered.push(spec);
        }
        Self {
            primary,
            ordered,
            by_id,
        }
    }

    /// Returns ONLY the 10 canonical zero-download macOS native media perception operators.
    pub fn primary_operators(&self) -> &[CoreAiModelSpec] {
        &self.primary
    }

    /// Resolves a primary operator ID or legacy model alias to its canonical native operator ID.
    pub fn resolve_operator_id(&self, id: &str) -> Option<&'static str> {
        resolve_legacy_model_alias(id)
    }

    pub fn len(&self) -> usize {
        self.ordered.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ordered.is_empty()
    }

    /// Returns the legacy 46-entry compatibility table (prefer `primary_operators()` for new UI/API).
    pub fn all(&self) -> &[CoreAiModelSpec] {
        &self.ordered
    }

    /// Resolves BOTH canonical primary native operator IDs (`transcribe`, `vad`, `diarization`,
    /// `beats`, `audio_clean`, `denoise`, `vocal_split`, `ocr`, `faces`, `matte`, `upscale`,
    /// `scratch_tts`) AND all 46 legacy compatibility IDs.
    pub fn get(&self, id: &str) -> Option<&CoreAiModelSpec> {
        self.by_id.get(id)
    }

    pub fn by_capability(&self, cap: CoreAiCapability) -> Vec<&CoreAiModelSpec> {
        self.ordered
            .iter()
            .filter(|m| m.capability == cap)
            .collect()
    }
}

fn spec(
    id: &str,
    display_name: &str,
    capability: CoreAiCapability,
    driver: AppleCoreAiDriver,
    apple_framework: &str,
    accels: &[&str],
    summary_zh: &str,
) -> CoreAiModelSpec {
    CoreAiModelSpec {
        id: id.to_string(),
        display_name: display_name.to_string(),
        capability,
        driver,
        apple_framework: apple_framework.to_string(),
        accelerators: accels.iter().map(|s| (*s).to_string()).collect(),
        zero_download_system_ready: true,
        supports_custom_coreai_bundle: capability != CoreAiCapability::NativeSystemRuntime,
        summary_zh: summary_zh.to_string(),
        is_legacy_alias: false,
        canonical_operator_id: resolve_legacy_model_alias(id).map(String::from),
    }
}

fn build_primary_operator_spec(id: &str) -> CoreAiModelSpec {
    use AppleCoreAiDriver::*;
    use CoreAiCapability::*;

    match id {
        "transcribe" => spec(
            "transcribe",
            "SpeechTranscriber 语音转写与逐字对齐 (ANE)",
            Transcribe,
            SpeechFrameworkAne,
            "Speech.framework (SpeechAnalyzer.SpeechTranscriber)",
            &["ANE", "Metal"],
            "零下载调用 macOS 原生 SpeechAnalyzer.SpeechTranscriber，单次解码输出逐字时间轴与标点",
        ),
        "vad" => spec(
            "vad",
            "语音活动检测 (VAD)",
            VoiceActivity,
            SpeechFrameworkAne,
            "Speech.framework + Accelerate.framework (vDSP)",
            &["ANE", "AMX"],
            "零下载切分有效人声区间与气口静音，用于自动精剪与去气口",
        ),
        "diarization" => spec(
            "diarization",
            "说话人声纹分离 (Diarization)",
            SpeakerDiarization,
            AccelerateVdspCoreAi,
            "Accelerate.framework (MFCC + F0 Voiceprint Clustering)",
            &["AMX", "CPU"],
            "基于 MFCC 与基频 F0 声纹聚类区分访谈与播客中的不同说话人（S1 / S2 …）",
        ),
        "beats" => spec(
            "beats",
            "音乐节拍与小节重拍检测 (Beats + Downbeats)",
            BeatTracking,
            AccelerateVdspCoreAi,
            "Accelerate.framework (STFT Spectral Flux)",
            &["AMX"],
            "检测 BPM、节拍点（beats_sec）与 4/4 小节重拍（downbeats_sec），驱动音乐卡点剪辑",
        ),
        "audio_clean" => spec(
            "audio_clean",
            "48kHz 音频净化与人声/伴奏分轨 (Denoise / Vocal Split)",
            SpeechDenoise,
            AccelerateVdspCoreAi,
            "AVFAudio.framework + Accelerate.framework (48kHz Wiener / Mid-Side STFT)",
            &["AMX"],
            "48 kHz 维纳人声降噪（默认）及 Mid/Side 人声伴奏分轨（支持 text_prompt=vocal_split 或 denoise/vocal_split）",
        ),
        "denoise" => spec(
            "denoise",
            "48kHz 全频人声降噪 (Wiener Denoise)",
            SpeechDenoise,
            AccelerateVdspCoreAi,
            "AVFAudio.framework + Accelerate.framework (48kHz Wiener STFT)",
            &["AMX"],
            "48 kHz 频域噪声估计与维纳滤波人声降噪，输出独立干净人声音轨",
        ),
        "vocal_split" => spec(
            "vocal_split",
            "人声与伴奏双轨分离 (Mid/Side STFT Split)",
            VocalSeparation,
            AccelerateVdspCoreAi,
            "AVFAudio.framework + Accelerate.framework (Mid/Side STFT)",
            &["AMX"],
            "将立体声混音分离为独立人声轨与伴奏轨",
        ),
        "ocr" => spec(
            "ocr",
            "Apple Vision 多语种画面 OCR 取字 (ANE)",
            Ocr,
            VisionNeuralEngine,
            "Vision.framework (VNRecognizeTextRequest .accurate CJK/Multilingual)",
            &["ANE"],
            "零下载调用 Apple Vision 神经引擎高精度识别图像与视频关键帧中的中英日韩文字",
        ),
        "faces" => spec(
            "faces",
            "Apple Vision 人脸检测与工程级人物聚类 (ANE)",
            FaceRecognition,
            VisionNeuralEngine,
            "Vision.framework (VNDetectFaceLandmarksRequest + VNGenerateImageFeaturePrintRequest)",
            &["ANE"],
            "检测人脸框与关键点并提取 ANE FeaturePrint，按当前工程 .viva/face-entities.json 独立聚类",
        ),
        "matte" => spec(
            "matte",
            "Apple Vision 人像与前景主体抠像 (ANE)",
            Matting,
            VisionNeuralEngine,
            "Vision.framework (VNGeneratePersonSegmentationRequest -> VNGenerateForegroundInstanceMaskRequest)",
            &["ANE", "Metal"],
            "优先执行人像分割，画面无人像时自动降级到前景主体实例遮罩（支持图片与视频帧）",
        ),
        "upscale" => spec(
            "upscale",
            "MetalFX GPU 4× 超分辨率放大",
            SuperResolution,
            MetalFxSpatialScaler,
            "MetalFX.framework (MTLFXSpatialScaler) + Low-Memory Scanline Detail Pass",
            &["Metal"],
            "基于 Apple Silicon MetalFX 硬件 4× 超分与 3 行滚动环形缓冲抗振铃锐化（低内存开销）",
        ),
        "scratch_tts" => spec(
            "scratch_tts",
            "草稿/临时配音 Scratch TTS (AVSpeechSynthesizer)",
            SpeechSynthesis,
            AvfAudioSynthesizer,
            "AVFAudio.framework (AVSpeechSynthesizer — Draft/Scratch Voiceover)",
            &["ANE", "CPU"],
            "明确用于粗剪占位的本地草稿配音（支持传入参考人声做基频与音色倾斜迁移）",
        ),
        other => build_model_spec(other),
    }
}

fn build_model_spec(id: &str) -> CoreAiModelSpec {
    use AppleCoreAiDriver::*;
    use CoreAiCapability::*;

    match id {
        // --- Word-level Forced Alignment (6) ---
        "align-en-wav2vec2" | "align-en-wav2vec2-onnx" => spec(
            id,
            "CoreAI 英文逐词对齐 (SpeechTranscriber + CoreAI Wav2Vec2)",
            WordAlignment,
            SpeechFrameworkAne,
            "Speech.framework (SpeechTranscriber TimeRangeAttribute) + CoreAI.framework",
            &["ANE", "Metal"],
            "基于 macOS 27 SpeechTranscriber 与 CoreAI 模型的原生英文 80ms 逐词时间戳校准",
        ),
        "align-zh-wav2vec2" | "align-zh-wav2vec2-onnx" => spec(
            id,
            "CoreAI 中文逐字对齐 (SpeechTranscriber zh-CN/yue + CoreAI)",
            WordAlignment,
            SpeechFrameworkAne,
            "Speech.framework (zh-CN/yue-CN) + CoreAI.framework",
            &["ANE", "Metal"],
            "原生中文/粤语逐字落点对齐，驱动卡拉 OK 高亮字幕与 data-fc-anchor 逐字铆钉",
        ),
        "align-multilingual-qwen3" | "align-multilingual-qwen3-onnx" => spec(
            id,
            "CoreAI 11 语种多语言逐词强制对齐 (CoreAI ForcedAligner)",
            WordAlignment,
            CoreAiRuntimeModel,
            "CoreAI.framework (AIModel + ComputeStream) + Speech.framework",
            &["ANE", "Metal"],
            "中英粤日韩法德意葡俄西 11 语种逐词强制对齐，运行于 CoreAIRuntime",
        ),

        // --- ASR / Speech-to-Text (5) ---
        "sensevoice-small-int8" => spec(
            id,
            "CoreAI SenseVoice 多语种极速转写 (ANE)",
            Transcribe,
            SpeechFrameworkAne,
            "Speech.framework (SpeechAnalyzer) + CoreAI.framework",
            &["ANE", "Metal"],
            "默认本机语音转文字（中英日韩粤），通过 Apple 神经引擎输出标点与逐字时间",
        ),
        "funasr-nano-int8" => spec(
            id,
            "CoreAI 普通话轻量语音转写 (ANE)",
            Transcribe,
            SpeechFrameworkAne,
            "Speech.framework + CoreAI.framework",
            &["ANE"],
            "专注中文普通话口播的原生低延迟语音识别配置",
        ),
        "cohere-transcribe-2-nano-onnx" => spec(
            id,
            "CoreAI 原话保留转写 (DictationTranscriber Verbatim)",
            Transcribe,
            SpeechFrameworkAne,
            "Speech.framework (DictationTranscriber) + CoreAI.framework",
            &["ANE"],
            "支持 verbatim（保留口癖/语气词供精剪剔除）与 clean 两种原生模式",
        ),
        "whisper-large-v3-turbo-int8" => spec(
            id,
            "CoreAI 高精度 99 语种语音转写 (Large Turbo Profile)",
            Transcribe,
            CoreAiRuntimeModel,
            "CoreAI.framework (AIModel) + Speech.framework (SpeechAnalyzer)",
            &["ANE", "Metal"],
            "面向多语种混杂与专业词汇热词注入的高精度 CoreAI 语音转写引擎",
        ),
        "whisper-small-int8" => spec(
            id,
            "CoreAI 轻量多语种转写与英译 (Small Draft Profile)",
            Transcribe,
            SpeechFrameworkAne,
            "Speech.framework + CoreAI.framework",
            &["ANE"],
            "快速草稿级多语种语音识别与跨语种英译",
        ),

        // --- VAD & Diarization (2) ---
        "silero-vad" => spec(
            id,
            "Apple SpeechDetector 原生神经语音活动检测 (VAD)",
            VoiceActivity,
            SpeechFrameworkAne,
            "Speech.framework (SpeechDetector SensitivityLevel) + Accelerate",
            &["ANE", "AMX"],
            "使用 macOS 27 原生 SpeechDetector 精准切分有效人声区间与气口静音",
        ),
        "speaker-diarization" => spec(
            id,
            "CoreAI 说话人角色分离 (Diarization)",
            SpeakerDiarization,
            CoreAiRuntimeModel,
            "CoreAI.framework + SoundAnalysis.framework + Speech.framework",
            &["ANE", "Metal"],
            "按声纹嵌入聚类区分多人访谈与播客中的不同说话人（Speaker 1 / 2 …）",
        ),

        // --- Audio Intelligence, Music, Denoise & Separation (6) ---
        "ast-audioset" => spec(
            id,
            "Apple SoundAnalysis 300+ 声音事件分类",
            AudioUnderstanding,
            SoundAnalysisAne,
            "SoundAnalysis.framework (SNClassifySoundRequest .version1)",
            &["ANE"],
            "零下载直接调用 macOS SoundAnalysis 神经引擎识别掌声、笑声、乐器、环境音等 300+ 声音类别",
        ),
        "clap-general" => spec(
            id,
            "CoreAI 声音-文本语义检索 (SoundAnalysis + NLEmbedding)",
            AudioUnderstanding,
            SoundAnalysisAne,
            "SoundAnalysis.framework + NaturalLanguage.framework + CoreAI.framework",
            &["ANE", "Metal"],
            "按自然语言描述检索项目中的环境声与特定音效片段",
        ),
        "clap-music" => spec(
            id,
            "CoreAI 音乐曲风 / 情绪 / 乐器标签分析",
            MusicTagging,
            SoundAnalysisAne,
            "SoundAnalysis.framework + CoreAI.framework",
            &["ANE"],
            "本机自动识别 BGM 曲风、情绪与主奏乐器，音频不出本机",
        ),
        "beat-this" => spec(
            id,
            "CoreAI + Accelerate 音乐节拍与重拍卡点检测",
            BeatTracking,
            AccelerateVdspCoreAi,
            "Accelerate.framework (vDSP Spectral Flux) + CoreAI.framework",
            &["AMX", "ANE"],
            "识别 BPM 速度、节拍（Beats）与小节重拍（Downbeats），驱动自动音乐卡点剪辑",
        ),
        "dpdfnet2-48k" => spec(
            id,
            "CoreAI 48kHz 全频人声降噪 (Voice Isolation)",
            SpeechDenoise,
            AccelerateVdspCoreAi,
            "AVFAudio.framework + Accelerate.framework (vDSP) + CoreAI.framework",
            &["ANE", "AMX"],
            "48 kHz 视频原声背景噪声抑制，生成独立干净人声音轨且不改动原素材",
        ),
        "uvr-mdx-voc-ft" => spec(
            id,
            "CoreAI 人声与伴奏双轨分离 (MDX Stem Separation)",
            VocalSeparation,
            CoreAiRuntimeModel,
            "CoreAI.framework (ComputeStream + NDArray) + Accelerate vDSP STFT",
            &["Metal", "ANE"],
            "将混合音轨分离为独立人声轨与纯伴奏轨",
        ),

        // --- Speech Synthesis & Voice Cloning (3) ---
        "qwen3-tts-0-6b-mlx8" | "qwen3-tts-0-6b-onnx-int4" => spec(
            id,
            "Apple AVSpeechSynthesizer + CoreAI 多语种神经配音",
            SpeechSynthesis,
            AvfAudioSynthesizer,
            "AVFAudio.framework (AVSpeechSynthesizer) + CoreAI.framework",
            &["ANE"],
            "支持中英日韩德法俄葡西意 10 语种本地离线神经语音合成并直接落盘 WAV 资产",
        ),
        "qwen3-tts-0-6b-base-mlx8" => spec(
            id,
            "CoreAI + Personal Voice 本地参考音色克隆",
            VoiceCloning,
            CoreAiRuntimeModel,
            "CoreAI.framework (AIModel) + AVFAudio.framework (Personal Voice)",
            &["ANE", "Metal"],
            "基于 3–15 秒授权参考人声在本地 CoreAI 运行时生成同音色新旁白",
        ),

        // --- Visual Decision, VLM Description & Multimodal Search (10) ---
        "intern-decision-2b-mlx4" | "intern-decision-2b-onnx-q4" => spec(
            id,
            "Apple FoundationModels + MediaIntelligence 画面高精判断",
            VisualDecision,
            FoundationModelsAne,
            "FoundationModels.framework (LanguageModelSession) + MediaIntelligence.framework (VideoAnalyzer)",
            &["ANE", "Metal"],
            "使用 Apple 原生端侧大模型与 VideoAnalyzer 进行镜头质量筛选、高光识别与素材分类",
        ),
        "intern-decision-0-8b-mlx8" | "intern-decision-0-8b-onnx-q8" => spec(
            id,
            "Apple MediaIntelligence 快速批量抽帧初筛",
            VisualDecision,
            MediaIntelligenceAne,
            "MediaIntelligence.framework (KeyFrameAnalysisRequest + HighlightAnalysisRequest)",
            &["ANE"],
            "极低内存占用的原生关键帧与批量素材初筛引擎",
        ),
        "qwen3-5-2b-mlx4" | "qwen3-5-2b-onnx-q4" => spec(
            id,
            "Apple FoundationModels + Vision 本地画面语义描述",
            VisualDescription,
            FoundationModelsAne,
            "FoundationModels.framework + Vision.framework",
            &["ANE", "Metal"],
            "自动为抽样视频帧生成结构化中文画面描述并写入 Media Map，画面绝不上传云端",
        ),
        "embeddinggemma-2-740m-litert" => spec(
            id,
            "Apple Vision 图像特征 + NLEmbedding 独立文本向量（分空间）",
            ImageTextEmbedding,
            VisionNeuralEngine,
            "Vision.framework (apple.vision.feature_print) + NaturalLanguage.framework (apple.nl.sentence_embedding)",
            &["ANE"],
            "分别输出完整的视觉特征向量与文本语义向量（处于不同向量空间，不可直接跨模态余弦比较）",
        ),
        "siglip2-base-mlx8" | "siglip2-base-onnx" => spec(
            id,
            "Apple Vision 视觉特征指纹 / NLEmbedding 独立文本向量（分空间）",
            ImageTextEmbedding,
            VisionNeuralEngine,
            "Vision.framework (apple.vision.feature_print) + NaturalLanguage.framework (apple.nl.sentence_embedding)",
            &["ANE"],
            "输出完整维度视觉 FeaturePrint 或独立文本 NLEmbedding（显式标注各自独立向量空间）",
        ),
        "ppocr-v4" => spec(
            id,
            "Apple Vision Neural Engine 画面中英文 OCR 取字",
            Ocr,
            VisionNeuralEngine,
            "Vision.framework (VNRecognizeTextRequest .accurate zh-Hans/zh-Hant/en-US)",
            &["ANE"],
            "直接调用 Apple Vision 神经引擎高精度提取视频帧中的中英日韩文字与坐标框",
        ),

        // --- Face Detection, Clustering, Matting & Super-Resolution (6) ---
        "yunet" => spec(
            id,
            "Apple Vision 76 点人脸关键点与姿态定位",
            FaceDetection,
            VisionNeuralEngine,
            "Vision.framework (VNDetectFaceLandmarksRequest)",
            &["ANE"],
            "毫秒级本机人脸框、76 个五官关键点及 Roll/Yaw 朝向检测，用于智能竖屏构图",
        ),
        "ultraface" => spec(
            id,
            "Apple Vision 极速人脸边界框检测",
            FaceDetection,
            VisionNeuralEngine,
            "Vision.framework (VNDetectFaceRectanglesRequest)",
            &["ANE"],
            "超轻量级人脸矩形快速扫描",
        ),
        "sface" => spec(
            id,
            "Apple MediaIntelligence FaceGroupAnalyzer 指定人物聚类跟随",
            FaceRecognition,
            MediaIntelligenceAne,
            "MediaIntelligence.framework (FaceGroupAnalyzer) + Vision.framework",
            &["ANE"],
            "使用 macOS 27 原生 FaceGroupAnalyzer 在多镜头间识别并持续锁定同一人物主体",
        ),
        "mediapipe-selfie" => spec(
            id,
            "Apple Vision 硬件人像与前景主体分割抠像",
            Matting,
            VisionNeuralEngine,
            "Vision.framework (VNGeneratePersonSegmentationRequest + VNGenerateForegroundInstanceMaskRequest)",
            &["ANE", "Metal"],
            "零模型下载直接调用 Apple Vision 神经引擎完成高精度人像抠像与商品主体抠图",
        ),
        "real-esrgan-x4" | "realesr-general-x4v3" => spec(
            id,
            "Apple MetalFX 硬件空间超分辨率放大 (4× Upscale)",
            SuperResolution,
            MetalFxSpatialScaler,
            "MetalFX.framework (MTLFXSpatialScaler) + CoreAI.framework",
            &["Metal", "ANE"],
            "基于 Apple Silicon MetalFX 硬件超分管线与 CoreAI 纹理重建实现图片/视频画质放大",
        ),

        // --- Native macOS Replacement Runtimes (8) ---
        "mlx-python" | "litert-python" => spec(
            id,
            "Apple CoreAIRuntime 原生推理流 (零 Python)",
            NativeSystemRuntime,
            CoreAiRuntimeModel,
            "CoreAI.framework (CoreAIRuntime.ComputeStream + AIModelCache)",
            &["ANE", "Metal"],
            "由 macOS 27 CoreAIRuntime 原生接管张量与 CVPixelBuffer 推理，彻底移除 Python 依赖",
        ),
        "node" => spec(
            id,
            "Viva 单进程 Rust Tokio 异步引擎 (零 Node.js)",
            NativeSystemRuntime,
            MacOsNativeSubsystem,
            "Rust Tokio Native Runtime (arm64-apple-darwin)",
            &["CPU"],
            "由单一 Rust 原生进程替代原版 4 个 Node 24 服务进程",
        ),
        "chrome-headless-shell" => spec(
            id,
            "Route-C 系统 WebKit WKWebView 离屏确定性渲染器 (零 Chromium)",
            NativeSystemRuntime,
            MacOsNativeSubsystem,
            "WebKit.framework (WKWebView Deterministic Clock + CGContext Snapshot)",
            &["Metal", "CPU"],
            "使用 macOS 系统自带 WebKit 离屏劫持时钟渲染 HTML 动效组件，彻底移除内置 Chromium",
        ),
        "claude-agent-sdk" => spec(
            id,
            "Viva 纯标准 ACP 协议宿主 (Agent Client Protocol)",
            NativeSystemRuntime,
            MacOsNativeSubsystem,
            "viva-acp (JSON-RPC 2.0 over stdio)",
            &["CPU"],
            "通过统一 ACP 标准协议连接任意外部 Coding Agent，无需绑定单一厂商私有 SDK",
        ),
        "cua-driver" => spec(
            id,
            "macOS 原生 Accessibility + ScreenCaptureKit 桌面操作驱动",
            NativeSystemRuntime,
            MacOsNativeSubsystem,
            "ApplicationServices (AXUIElement) + CoreGraphics",
            &["CPU"],
            "macOS 原生无障碍与窗口自动化录屏驱动",
        ),
        "ffmpeg" => spec(
            id,
            "AVFoundation / VideoToolbox 硬件编解码 + FFmpeg 管道",
            NativeSystemRuntime,
            MacOsNativeSubsystem,
            "VideoToolbox.framework + AVFoundation.framework",
            &["MediaEngine", "Metal"],
            "Apple Silicon 硬件媒体引擎 ProRes / HEVC / H.264 编解码与封装",
        ),
        "yt-dlp" => spec(
            id,
            "Viva 本地/远程媒体寻源导入器",
            NativeSystemRuntime,
            MacOsNativeSubsystem,
            "Foundation URLSession + Optional External CLI Bridge",
            &["CPU"],
            "授权本地素材与网络公开素材导入管线",
        ),

        other => spec(
            other,
            other,
            NativeSystemRuntime,
            CoreAiRuntimeModel,
            "CoreAI.framework",
            &["ANE", "Metal"],
            "Apple CoreAI 原生封装能力",
        ),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoreAiExecutionRequest {
    pub model_id: String,
    pub input_path: Option<PathBuf>,
    pub output_path: Option<PathBuf>,
    pub text_prompt: Option<String>,
    pub language: Option<String>,
    pub custom_coreai_bundle: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "result_kind", rename_all = "kebab-case")]
pub enum CoreAiExecutionOutput {
    HardwareStatus {
        model_id: String,
        status: CoreAiHardwareStatus,
    },
    CoreAiSpecialized {
        model_id: String,
        inspection: CoreAiAssetInspection,
    },
    OcrResults {
        model_id: String,
        observations: Vec<VisionOcrObservation>,
    },
    FaceResults {
        model_id: String,
        faces: Vec<VisionFaceObservation>,
    },
    FaceRecognition {
        model_id: String,
        recognized_faces: Vec<RecognizedFace>,
    },
    /// Visual-only Apple Vision FeaturePrint embedding (`apple.vision.feature_print.{dim}`).
    /// Note: distinct from `TextEmbedding` (`apple.nl.sentence_embedding.{dim}`) — do NOT compute
    /// raw cross-modal cosine similarity directly between `ImageEmbedding` and `TextEmbedding`.
    ImageEmbedding {
        model_id: String,
        #[serde(default)]
        vector_space: String,
        dimension: usize,
        #[serde(default)]
        vector: Vec<f32>,
        vector_preview: Vec<f32>,
    },
    /// Text-only Apple NaturalLanguage sentence embedding (`apple.nl.sentence_embedding.{dim}`).
    /// Note: distinct from `ImageEmbedding` (`apple.vision.feature_print.{dim}`) — do NOT compute
    /// raw cross-modal cosine similarity directly between `TextEmbedding` and `ImageEmbedding`.
    TextEmbedding {
        model_id: String,
        #[serde(default)]
        vector_space: String,
        dimension: usize,
        #[serde(default)]
        vector: Vec<f64>,
        vector_preview: Vec<f64>,
    },
    MattingMask {
        model_id: String,
        png_bytes_len: usize,
        saved_path: Option<PathBuf>,
    },
    SuperResolution {
        model_id: String,
        input_width: u32,
        input_height: u32,
        output_width: u32,
        output_height: u32,
        output_path: PathBuf,
    },
    SoundTags {
        model_id: String,
        tags: Vec<SoundClassificationTag>,
    },
    SpeechSynthesized {
        model_id: String,
        output_wav: PathBuf,
        frames_written: u64,
    },
    VoiceCloned {
        model_id: String,
        output_wav: PathBuf,
        frames_written: u64,
        reference_profile: VoiceReferenceProfile,
    },
    VisualDecision {
        model_id: String,
        reply: FoundationModelReply,
    },
    VisualReport {
        model_id: String,
        reply: FoundationModelReply,
        telemetry: VisualImageTelemetry,
        quality_score: f32,
        decision: String,
        grounded_report: String,
    },
    BeatAnalysis {
        model_id: String,
        estimated_bpm: f64,
        beats_sec: Vec<f64>,
        #[serde(default)]
        downbeats_sec: Vec<f64>,
    },
    VoiceActivity {
        model_id: String,
        duration_sec: f64,
        segments: Vec<SpeechSegment>,
    },
    SpeakerDiarization {
        model_id: String,
        duration_sec: f64,
        speaker_count: usize,
        turns: Vec<SpeakerTurn>,
    },
    SpeechDenoised {
        model_id: String,
        input_path: PathBuf,
        output_wav: PathBuf,
        sample_rate: u32,
        channels: u16,
        duration_sec: f64,
        estimated_noise_floor_db: f32,
        snr_improvement_db: f32,
    },
    VocalSeparated {
        model_id: String,
        vocals_wav: PathBuf,
        instrumental_wav: PathBuf,
        sample_rate: u32,
        duration_sec: f64,
        vocal_energy_ratio: f32,
    },
    Transcript {
        model_id: String,
        transcript: TranscriptResult,
    },
}

pub struct CoreAiRuntime;

struct DecodedVideoKeyframe {
    png_path: PathBuf,
    actual_time_sec: f64,
    width: u32,
    height: u32,
}

impl Drop for DecodedVideoKeyframe {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.png_path);
    }
}

fn is_video_file_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .is_some_and(|ext| matches!(ext.as_str(), "mp4" | "mov" | "m4v" | "mkv" | "webm" | "avi"))
}

fn is_still_image_path_str(raw: &str) -> bool {
    Path::new(raw)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .is_some_and(|ext| {
            matches!(
                ext.as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "heic" | "heif" | "tiff" | "tif" | "bmp" | "gif"
            )
        })
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn sample_video_timestamps(duration_sec: f64, max_frames: usize) -> Vec<f64> {
    if !duration_sec.is_finite() || duration_sec <= 0.1 || max_frames <= 1 {
        return vec![0.0];
    }
    let count = (duration_sec.ceil() as usize).clamp(1, max_frames);
    if count == 1 {
        return vec![0.0];
    }
    let step = duration_sec / count as f64;
    (0..count).map(|i| round3(i as f64 * step)).collect()
}

fn decode_video_frame_to_temp_png(
    video_path: &Path,
    time_sec: f64,
    max_width: u32,
    max_height: u32,
) -> Result<DecodedVideoKeyframe> {
    let frame = decode_video_frame_rgba(video_path, time_sec, max_width, max_height)?;
    let rgba_img = RgbaImage::from_raw(frame.width, frame.height, frame.rgba).ok_or_else(|| {
        anyhow::anyhow!(
            "Decoded video frame buffer size mismatch ({}x{})",
            frame.width,
            frame.height
        )
    })?;
    let seq = TEMP_VIDEO_FRAME_SEQ.fetch_add(1, Ordering::Relaxed);
    let png_path = std::env::temp_dir().join(format!(
        "viva-coreai-vframe-{}-{seq}.png",
        std::process::id()
    ));
    rgba_img
        .save(&png_path)
        .with_context(|| format!("Failed to save decoded keyframe {}", png_path.display()))?;
    Ok(DecodedVideoKeyframe {
        png_path,
        actual_time_sec: frame.actual_time_sec.max(0.0),
        width: frame.width,
        height: frame.height,
    })
}

fn decode_video_keyframes(
    video_path: &Path,
    max_frames: usize,
    max_width: u32,
    max_height: u32,
) -> Result<(f64, Vec<DecodedVideoKeyframe>)> {
    let probe_dur = probe_media_file(video_path)
        .map(|p| p.duration_sec.max(0.0))
        .unwrap_or(0.0);
    let sample_times = sample_video_timestamps(probe_dur, max_frames);
    let mut frames = Vec::with_capacity(sample_times.len());
    for t in sample_times {
        match decode_video_frame_to_temp_png(video_path, t, max_width, max_height) {
            Ok(kf) => frames.push(kf),
            Err(err) if frames.is_empty() => return Err(err),
            Err(_) => {}
        }
    }
    if frames.is_empty() {
        bail!(
            "Failed to decode any keyframe from video '{}'",
            video_path.display()
        );
    }
    Ok((probe_dur, frames))
}

fn encode_rgba_png_bytes(img: &RgbaImage) -> Result<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    DynamicImage::ImageRgba8(img.clone()).write_to(&mut buf, ImageFormat::Png)?;
    Ok(buf.into_inner())
}

fn resolve_media_path_for_coreai(raw: &str, project_root: Option<&Path>) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix("@external/") {
        let clean = rest.trim_start_matches('/');
        if clean.is_empty() {
            return None;
        }
        return Some(PathBuf::from(format!("/{clean}")));
    }
    if let Some(rest) = trimmed.strip_prefix("@project/") {
        let rel = rest.trim_start_matches('/');
        let base = project_root
            .map(Path::to_path_buf)
            .or_else(|| std::env::current_dir().ok())?;
        return Some(base.join(rel));
    }
    let path = PathBuf::from(trimmed);
    if path.is_absolute() {
        return Some(path);
    }
    match project_root
        .map(Path::to_path_buf)
        .or_else(|| std::env::current_dir().ok())
    {
        Some(base) => Some(base.join(path)),
        None => Some(path),
    }
}

fn frame_window_for_timestamp(frame_t: f64, asset_duration: f64) -> (f64, f64) {
    let st = round3(frame_t.max(0.0));
    let raw_en = st + 0.04;
    let en = if asset_duration > st + 1e-3 {
        round3(raw_en.min(asset_duration))
    } else {
        round3(raw_en)
    };
    (st, en.max(st))
}

#[derive(Debug, Clone, Copy)]
struct VisualSpanHint {
    start_sec: f64,
    end_sec: f64,
    continuous: bool,
}

impl CoreAiRuntime {
    pub fn hardware_status() -> Result<CoreAiHardwareStatus> {
        query_coreai_hardware_status()
    }

    pub fn asset_registry() -> CoreAiAssetRegistry {
        CoreAiAssetRegistry::default_user_registry()
    }

    pub fn inspect_and_specialize_model(
        model_id: &str,
        explicit_bundle: Option<&Path>,
        expected_sha256: Option<&str>,
    ) -> Result<CachedSpecializationRecord> {
        Self::asset_registry().inspect_and_specialize_cached(
            model_id,
            explicit_bundle,
            expected_sha256,
        )
    }

    /// Executes any canonical macOS native perception operator (`PRIMARY_NATIVE_OPERATOR_IDS`,
    /// `denoise`, `vocal_split`) or legacy compatibility alias natively via `viva-apple-sys`,
    /// real Audio DSP (`dsp_audio`), and Vision / Super-Resolution (`vision_upscale`).
    pub fn execute(req: &CoreAiExecutionRequest) -> Result<CoreAiExecutionOutput> {
        Self::execute_with_project_root(req, None)
    }

    fn execute_with_project_root(
        req: &CoreAiExecutionRequest,
        project_root: Option<&Path>,
    ) -> Result<CoreAiExecutionOutput> {
        let catalog = global_model_catalog();
        let Some(spec) = catalog.get(&req.model_id) else {
            tracing::warn!(model_id = %req.model_id, "Rejected unknown CoreAI model ID");
            bail!("Unknown CoreAI model ID '{}'", req.model_id);
        };
        tracing::info!(
            model_id = %spec.id,
            capability = ?spec.capability,
            has_input = req.input_path.is_some(),
            "Executing Apple native CoreAI capability"
        );

        // Deprecated non-model runtime tool IDs (`node`, `ffmpeg`, `chrome-headless-shell`, etc.)
        // must NEVER treat `input_path` or `custom_coreai_bundle` as a `.mlmodelc` bundle.
        if spec.capability == CoreAiCapability::NativeSystemRuntime {
            if req.custom_coreai_bundle.is_some() || req.input_path.is_some() {
                bail!(
                    "'{}' is a deprecated non-model runtime entry, not a CoreAI model bundle; \
                     use one of the canonical native operators: {}",
                    spec.id,
                    PRIMARY_NATIVE_OPERATOR_IDS.join(", ")
                );
            }
            let status = query_coreai_hardware_status()?;
            return Ok(CoreAiExecutionOutput::HardwareStatus {
                model_id: spec.id.clone(),
                status,
            });
        }

        // If the caller explicitly provided a `.mlmodelc` / `.mlpackage` / CoreAI asset bundle,
        // verify SHA-256 & specialize it via CoreAIRuntime with cached metadata!
        if let Some(ref bundle_path) = req.custom_coreai_bundle {
            let record = Self::asset_registry().inspect_and_specialize_cached(
                &spec.id,
                Some(bundle_path),
                None,
            )?;
            return Ok(CoreAiExecutionOutput::CoreAiSpecialized {
                model_id: spec.id.clone(),
                inspection: record.inspection,
            });
        }

        match spec.capability {
            CoreAiCapability::Transcribe | CoreAiCapability::WordAlignment => {
                let path = req.input_path.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("{} requires input_path (audio/video)", spec.id)
                })?;
                let transcript = run_transcribe_or_align(
                    &spec.id,
                    path,
                    req.language.as_deref(),
                    req.text_prompt.as_deref(),
                )?;
                Ok(CoreAiExecutionOutput::Transcript {
                    model_id: spec.id.clone(),
                    transcript,
                })
            }
            CoreAiCapability::VoiceActivity => {
                let path = req.input_path.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} (VoiceActivity) requires input_path (audio/video)",
                        spec.id
                    )
                })?;
                let audio = load_audio_any_container(path)?;
                let duration_sec = round3(audio.duration_sec());
                let segments = run_silero_vad(&audio);
                Ok(CoreAiExecutionOutput::VoiceActivity {
                    model_id: spec.id.clone(),
                    duration_sec,
                    segments,
                })
            }
            CoreAiCapability::SpeakerDiarization => {
                let path = req.input_path.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} (SpeakerDiarization) requires input_path (audio/video)",
                        spec.id
                    )
                })?;
                let audio = load_audio_any_container(path)?;
                let duration_sec = round3(audio.duration_sec());
                let turns = run_speaker_diarization(&audio, 6);
                let unique_speakers: HashSet<&str> =
                    turns.iter().map(|t| t.speaker_id.as_str()).collect();
                Ok(CoreAiExecutionOutput::SpeakerDiarization {
                    model_id: spec.id.clone(),
                    duration_sec,
                    speaker_count: unique_speakers.len(),
                    turns,
                })
            }
            CoreAiCapability::SpeechDenoise => {
                let path = req.input_path.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} (SpeechDenoise) requires input_path (audio/video)",
                        spec.id
                    )
                })?;
                let wants_split = spec.id == "audio_clean"
                    && req.text_prompt.as_deref().is_some_and(|p| {
                        matches!(
                            p.trim().to_ascii_lowercase().as_str(),
                            "vocal_split" | "vocal-split" | "stems" | "separate" | "split"
                        )
                    });
                if wants_split {
                    let res = run_vocal_separation(path, req.output_path.as_deref())?;
                    return Ok(CoreAiExecutionOutput::VocalSeparated {
                        model_id: spec.id.clone(),
                        vocals_wav: res.vocals_wav,
                        instrumental_wav: res.instrumental_wav,
                        sample_rate: res.sample_rate,
                        duration_sec: res.duration_sec,
                        vocal_energy_ratio: res.vocal_energy_ratio,
                    });
                }
                let out_path = req.output_path.clone().unwrap_or_else(|| {
                    let parent = path
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .map(Path::to_path_buf)
                        .unwrap_or_else(std::env::temp_dir);
                    let stem = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("audio");
                    parent.join(format!("{stem}_denoised_48k.wav"))
                });
                let res = run_speech_denoise_48k(path, &out_path)?;
                Ok(CoreAiExecutionOutput::SpeechDenoised {
                    model_id: spec.id.clone(),
                    input_path: res.input_path,
                    output_wav: res.output_wav,
                    sample_rate: res.sample_rate,
                    channels: res.channels,
                    duration_sec: res.duration_sec,
                    estimated_noise_floor_db: res.estimated_noise_floor_db,
                    snr_improvement_db: res.snr_improvement_db,
                })
            }
            CoreAiCapability::VocalSeparation => {
                let path = req.input_path.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} (VocalSeparation) requires input_path (audio/video)",
                        spec.id
                    )
                })?;
                let res = run_vocal_separation(path, req.output_path.as_deref())?;
                Ok(CoreAiExecutionOutput::VocalSeparated {
                    model_id: spec.id.clone(),
                    vocals_wav: res.vocals_wav,
                    instrumental_wav: res.instrumental_wav,
                    sample_rate: res.sample_rate,
                    duration_sec: res.duration_sec,
                    vocal_energy_ratio: res.vocal_energy_ratio,
                })
            }
            CoreAiCapability::BeatTracking => {
                let path = req.input_path.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} (BeatTracking) requires input_path (audio/video)",
                        spec.id
                    )
                })?;
                let audio = load_audio_any_container(path)?;
                let res = run_beat_tracking(&audio);
                Ok(CoreAiExecutionOutput::BeatAnalysis {
                    model_id: spec.id.clone(),
                    estimated_bpm: res.estimated_bpm,
                    beats_sec: res.beats_sec,
                    downbeats_sec: res.downbeats_sec,
                })
            }
            CoreAiCapability::AudioUnderstanding | CoreAiCapability::MusicTagging => {
                let path = req
                    .input_path
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("SoundAnalysis requires input_path"))?;
                let tags = sound_classify_audio(path)?;
                Ok(CoreAiExecutionOutput::SoundTags {
                    model_id: spec.id.clone(),
                    tags,
                })
            }
            CoreAiCapability::SpeechSynthesis => {
                let text = req
                    .text_prompt
                    .as_deref()
                    .unwrap_or("欢迎使用 Viva 纯原生 Apple CoreAI 草稿配音。");
                let lang = req.language.as_deref().unwrap_or("zh-CN");
                let out = req
                    .output_path
                    .clone()
                    .unwrap_or_else(|| std::env::temp_dir().join("viva-scratch-tts-out.wav"));
                if spec.id == "scratch_tts"
                    && let Some(ref_wav) = req.input_path.as_deref()
                {
                    let reference_profile = analyze_reference_voice(ref_wav)?;
                    let _ = tts_synthesize_to_wav(text, lang, &out)?;
                    let transferred_frames =
                        apply_voice_clone_timbre_transfer(&out, &reference_profile)?;
                    return Ok(CoreAiExecutionOutput::VoiceCloned {
                        model_id: spec.id.clone(),
                        output_wav: out,
                        frames_written: transferred_frames,
                        reference_profile,
                    });
                }
                let frames = tts_synthesize_to_wav(text, lang, &out)?;
                Ok(CoreAiExecutionOutput::SpeechSynthesized {
                    model_id: spec.id.clone(),
                    output_wav: out,
                    frames_written: frames,
                })
            }
            CoreAiCapability::VoiceCloning => {
                let text = req
                    .text_prompt
                    .as_deref()
                    .unwrap_or("欢迎使用 Viva 纯原生 Apple CoreAI 草稿参考音色旁白。");
                let lang = req.language.as_deref().unwrap_or("zh-CN");
                let out = req
                    .output_path
                    .clone()
                    .unwrap_or_else(|| std::env::temp_dir().join("viva-voice-clone-out.wav"));
                let ref_profile = match req.input_path.as_deref() {
                    Some(ref_wav) => Some(analyze_reference_voice(ref_wav)?),
                    None => None,
                };
                let frames = tts_synthesize_to_wav(text, lang, &out)?;
                match ref_profile {
                    Some(reference_profile) => {
                        let transferred_frames =
                            apply_voice_clone_timbre_transfer(&out, &reference_profile)?;
                        Ok(CoreAiExecutionOutput::VoiceCloned {
                            model_id: spec.id.clone(),
                            output_wav: out,
                            frames_written: transferred_frames,
                            reference_profile,
                        })
                    }
                    None => Ok(CoreAiExecutionOutput::SpeechSynthesized {
                        model_id: spec.id.clone(),
                        output_wav: out,
                        frames_written: frames,
                    }),
                }
            }
            CoreAiCapability::Ocr => {
                let path = req
                    .input_path
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("OCR requires input_path"))?;
                let observations = if is_video_file_path(path) {
                    let (_dur, keyframes) = decode_video_keyframes(path, 4, 1920, 1080)?;
                    let mut all_obs = Vec::new();
                    for kf in &keyframes {
                        all_obs.extend(vision_recognize_text(&kf.png_path)?);
                    }
                    all_obs
                } else {
                    vision_recognize_text(path)?
                };
                Ok(CoreAiExecutionOutput::OcrResults {
                    model_id: spec.id.clone(),
                    observations,
                })
            }
            CoreAiCapability::FaceDetection => {
                let path = req
                    .input_path
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("Face detection requires input_path"))?;
                let faces = if is_video_file_path(path) {
                    let (_dur, keyframes) = decode_video_keyframes(path, 4, 1920, 1080)?;
                    let mut all_faces = Vec::new();
                    for kf in &keyframes {
                        all_faces.extend(vision_detect_faces(&kf.png_path)?);
                    }
                    all_faces
                } else {
                    vision_detect_faces(path)?
                };
                Ok(CoreAiExecutionOutput::FaceResults {
                    model_id: spec.id.clone(),
                    faces,
                })
            }
            CoreAiCapability::FaceRecognition => {
                let path = req.input_path.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("{} (FaceRecognition) requires input_path", spec.id)
                })?;
                let recognized_faces = if is_video_file_path(path) {
                    let (_dur, keyframes) = decode_video_keyframes(path, 4, 1920, 1080)?;
                    let mut all_rec = Vec::new();
                    for kf in &keyframes {
                        all_rec.extend(run_sface_recognition_in_project(
                            &kf.png_path,
                            project_root,
                        )?);
                    }
                    all_rec
                } else {
                    run_sface_recognition_in_project(path, project_root)?
                };
                Ok(CoreAiExecutionOutput::FaceRecognition {
                    model_id: spec.id.clone(),
                    recognized_faces,
                })
            }
            CoreAiCapability::ImageTextEmbedding => {
                if let Some(ref img_path) = req.input_path {
                    let vec = if is_video_file_path(img_path) {
                        let kf = decode_video_frame_to_temp_png(img_path, 0.0, 1920, 1080)?;
                        vision_image_feature_print(&kf.png_path)?
                    } else {
                        vision_image_feature_print(img_path)?
                    };
                    let dim = vec.len();
                    return Ok(CoreAiExecutionOutput::ImageEmbedding {
                        model_id: spec.id.clone(),
                        vector_space: format!("apple.vision.feature_print.{dim}"),
                        dimension: dim,
                        vector: vec.clone(),
                        vector_preview: vec,
                    });
                }
                if let Some(ref text) = req.text_prompt {
                    let lang = req.language.as_deref().unwrap_or("zh-CN");
                    let vec = nl_sentence_embedding(text, lang)?;
                    let dim = vec.len();
                    return Ok(CoreAiExecutionOutput::TextEmbedding {
                        model_id: spec.id.clone(),
                        vector_space: format!("apple.nl.sentence_embedding.{dim}"),
                        dimension: dim,
                        vector: vec.clone(),
                        vector_preview: vec,
                    });
                }
                bail!("Embedding requires either input_path (image/video) or text_prompt (text)");
            }
            CoreAiCapability::Matting => {
                let path = req
                    .input_path
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("Matting requires input_path"))?;
                let bytes = if is_video_file_path(path) {
                    let frame = decode_video_frame_rgba(path, 0.0, 0, 0)?;
                    let rgba_img = RgbaImage::from_raw(frame.width, frame.height, frame.rgba)
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "Decoded video frame buffer size mismatch ({}x{})",
                                frame.width,
                                frame.height
                            )
                        })?;
                    encode_rgba_png_bytes(&rgba_img)?
                } else {
                    std::fs::read(path)?
                };
                // Try person segmentation first; when 0 people are present, Swift returns Err
                // triggering automatic fallback to Vision foreground subject instance-mask.
                let png = vision_person_segmentation_png(&bytes)
                    .or_else(|_| vision_foreground_subject_mask_png(&bytes))?;
                if let Some(ref out) = req.output_path {
                    if let Some(parent) = out.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(out, &png)?;
                }
                Ok(CoreAiExecutionOutput::MattingMask {
                    model_id: spec.id.clone(),
                    png_bytes_len: png.len(),
                    saved_path: req.output_path.clone(),
                })
            }
            CoreAiCapability::SuperResolution => {
                let path = req.input_path.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("{} (SuperResolution) requires input_path", spec.id)
                })?;
                let res = if is_video_file_path(path) {
                    let frame = decode_video_frame_rgba(path, 0.0, 0, 0)?;
                    let rgba_img = RgbaImage::from_raw(frame.width, frame.height, frame.rgba)
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "Decoded video frame buffer size mismatch ({}x{})",
                                frame.width,
                                frame.height
                            )
                        })?;
                    run_super_resolution_x4_rgba(
                        &spec.id,
                        &rgba_img,
                        path,
                        req.output_path.as_deref(),
                    )?
                } else {
                    run_super_resolution_x4(&spec.id, path, req.output_path.as_deref())?
                };
                Ok(CoreAiExecutionOutput::SuperResolution {
                    model_id: spec.id.clone(),
                    input_width: res.input_width,
                    input_height: res.input_height,
                    output_width: res.output_width,
                    output_height: res.output_height,
                    output_path: res.output_path,
                })
            }
            CoreAiCapability::VisualDecision | CoreAiCapability::VisualDescription => {
                if let Some(ref img_path) = req.input_path {
                    let is_desc = spec.capability == CoreAiCapability::VisualDescription;
                    let report = if is_video_file_path(img_path) {
                        let kf = decode_video_frame_to_temp_png(img_path, 0.0, 1920, 1080)?;
                        run_visual_analysis_on_image(
                            &spec.id,
                            &kf.png_path,
                            req.text_prompt.as_deref(),
                            is_desc,
                        )?
                    } else {
                        run_visual_analysis_on_image(
                            &spec.id,
                            img_path,
                            req.text_prompt.as_deref(),
                            is_desc,
                        )?
                    };
                    return Ok(CoreAiExecutionOutput::VisualReport {
                        model_id: spec.id.clone(),
                        reply: report.reply,
                        telemetry: report.telemetry,
                        quality_score: report.quality_score,
                        decision: report.decision,
                        grounded_report: report.grounded_report,
                    });
                }
                let prompt = req
                    .text_prompt
                    .as_deref()
                    .unwrap_or("用一句中文描述这个视频镜头的主体与动作，只写客观事实。");
                let reply = foundation_model_respond(
                    "You are Viva's on-device CoreAI editorial assistant.",
                    prompt,
                )?;
                Ok(CoreAiExecutionOutput::VisualDecision {
                    model_id: spec.id.clone(),
                    reply,
                })
            }
            CoreAiCapability::NativeSystemRuntime => unreachable!("handled above"),
        }
    }

    /// Executes a CoreAI analysis on an existing `MediaAssetEntry` inside `media_map`, resolving
    /// `@external/<abs>` and `@project/<rel>` / relative paths against `project_root` (or CWD),
    /// decoding video keyframes automatically for visual operators, recording exact non-continuous
    /// frame windows on multi-second videos, and idempotently upserting observations & spans.
    pub fn execute_into_media_map_with_root(
        media_map: &mut MediaMap,
        asset_id: &str,
        req: &CoreAiExecutionRequest,
        project_root: Option<&Path>,
    ) -> Result<CoreAiExecutionOutput> {
        let (asset_media_path, asset_duration) = media_map
            .assets
            .get(asset_id)
            .map(|a| (a.media_path.clone(), a.duration_sec))
            .ok_or_else(|| anyhow::anyhow!("Unknown asset '{asset_id}' in MediaMap"))?;

        let catalog = global_model_catalog();
        let Some(spec) = catalog.get(&req.model_id) else {
            bail!("Unknown CoreAI model ID '{}'", req.model_id);
        };

        let mut effective_req = req.clone();
        if let Some(ref explicit_in) = effective_req.input_path {
            let raw = explicit_in.to_string_lossy();
            if raw.starts_with("@project/")
                || raw.starts_with("@external/")
                || (!explicit_in.is_absolute() && project_root.is_some())
            {
                effective_req.input_path = resolve_media_path_for_coreai(&raw, project_root);
            }
        } else {
            effective_req.input_path =
                resolve_media_path_for_coreai(&asset_media_path, project_root);
        }

        let input_is_video = effective_req
            .input_path
            .as_deref()
            .is_some_and(is_video_file_path);

        // Multi-keyframe visual perception on video inputs: decode keyframes via AVAssetImageGenerator
        // (`decode_video_frame_rgba`) and record each sampled frame's exact `[t, t+0.04]` window
        // with `continuous: false` so uninspected video spans stay `TruthValue::Unknown`.
        if input_is_video
            && req.custom_coreai_bundle.is_none()
            && matches!(
                spec.capability,
                CoreAiCapability::Ocr
                    | CoreAiCapability::FaceDetection
                    | CoreAiCapability::FaceRecognition
                    | CoreAiCapability::VisualDecision
                    | CoreAiCapability::VisualDescription
            )
            && let Some(video_path) = effective_req.input_path.clone()
        {
            return execute_video_keyframes_into_media_map(
                media_map,
                asset_id,
                spec,
                &video_path,
                &effective_req,
                project_root,
            );
        }

        let asset_is_still_image = !input_is_video
            && (is_still_image_path_str(&asset_media_path)
                || (asset_media_path.is_empty()
                    && asset_duration <= 0.1
                    && effective_req
                        .input_path
                        .as_deref()
                        .is_some_and(|p| is_still_image_path_str(&p.to_string_lossy()))));

        let output = Self::execute_with_project_root(&effective_req, project_root)?;

        let visual_span = if asset_is_still_image {
            VisualSpanHint {
                start_sec: 0.0,
                end_sec: asset_duration.max(0.04),
                continuous: true,
            }
        } else {
            let (st, en) = frame_window_for_timestamp(0.0, asset_duration);
            VisualSpanHint {
                start_sec: st,
                end_sec: en,
                continuous: false,
            }
        };

        ingest_output_into_media_map(media_map, asset_id, &output, visual_span)?;
        Ok(output)
    }

    /// Executes a CoreAI analysis on an existing `MediaAssetEntry` inside `media_map` and
    /// automatically records `AnalyzedSpan`, `MediaObservation` (with authentic viewing receipt
    /// for `visual.*` analyses), and `WordTimestamp` entries into `media_map`.
    ///
    /// Resolves `@external/<abs>` to `/<abs>` and `@project/<rel>` / relative paths against CWD.
    /// Prefer `execute_into_media_map_with_root` when an explicit project workspace root is known.
    pub fn execute_into_media_map(
        media_map: &mut MediaMap,
        asset_id: &str,
        req: &CoreAiExecutionRequest,
    ) -> Result<CoreAiExecutionOutput> {
        Self::execute_into_media_map_with_root(media_map, asset_id, req, None)
    }

    /// Registers `asset` in `media_map` (if absent) and executes `req` into `media_map` with `project_root`.
    pub fn analyze_asset_into_media_map_with_root(
        media_map: &mut MediaMap,
        asset: MediaAssetEntry,
        req: &CoreAiExecutionRequest,
        project_root: Option<&Path>,
    ) -> Result<CoreAiExecutionOutput> {
        let asset_id = asset.asset_id.clone();
        media_map.assets.entry(asset_id.clone()).or_insert(asset);
        Self::execute_into_media_map_with_root(media_map, &asset_id, req, project_root)
    }

    /// Registers `asset` in `media_map` (if absent) and executes `req` into `media_map`.
    pub fn analyze_asset_into_media_map(
        media_map: &mut MediaMap,
        asset: MediaAssetEntry,
        req: &CoreAiExecutionRequest,
    ) -> Result<CoreAiExecutionOutput> {
        Self::analyze_asset_into_media_map_with_root(media_map, asset, req, None)
    }
}

fn execute_video_keyframes_into_media_map(
    media_map: &mut MediaMap,
    asset_id: &str,
    spec: &CoreAiModelSpec,
    video_path: &Path,
    req: &CoreAiExecutionRequest,
    project_root: Option<&Path>,
) -> Result<CoreAiExecutionOutput> {
    let (probe_dur, keyframes) = decode_video_keyframes(video_path, 4, 1920, 1080)?;
    if let Some(asset) = media_map.assets.get_mut(asset_id) {
        if probe_dur > asset.duration_sec {
            asset.duration_sec = probe_dur;
        }
        if let Some(first) = keyframes.first() {
            if asset.width.is_none() {
                asset.width = Some(first.width);
            }
            if asset.height.is_none() {
                asset.height = Some(first.height);
            }
        }
    }
    let effective_dur = media_map
        .assets
        .get(asset_id)
        .map(|a| a.duration_sec)
        .unwrap_or(probe_dur);

    match spec.capability {
        CoreAiCapability::Ocr => {
            let mut all_obs = Vec::new();
            for kf in &keyframes {
                let frame_obs = vision_recognize_text(&kf.png_path)?;
                let (st, en) = frame_window_for_timestamp(kf.actual_time_sec, effective_dur);
                let out = CoreAiExecutionOutput::OcrResults {
                    model_id: spec.id.clone(),
                    observations: frame_obs.clone(),
                };
                ingest_output_into_media_map(
                    media_map,
                    asset_id,
                    &out,
                    VisualSpanHint {
                        start_sec: st,
                        end_sec: en,
                        continuous: false,
                    },
                )?;
                all_obs.extend(frame_obs);
            }
            Ok(CoreAiExecutionOutput::OcrResults {
                model_id: spec.id.clone(),
                observations: all_obs,
            })
        }
        CoreAiCapability::FaceDetection => {
            let mut all_faces = Vec::new();
            for kf in &keyframes {
                let frame_faces = vision_detect_faces(&kf.png_path)?;
                let (st, en) = frame_window_for_timestamp(kf.actual_time_sec, effective_dur);
                let out = CoreAiExecutionOutput::FaceResults {
                    model_id: spec.id.clone(),
                    faces: frame_faces.clone(),
                };
                ingest_output_into_media_map(
                    media_map,
                    asset_id,
                    &out,
                    VisualSpanHint {
                        start_sec: st,
                        end_sec: en,
                        continuous: false,
                    },
                )?;
                all_faces.extend(frame_faces);
            }
            Ok(CoreAiExecutionOutput::FaceResults {
                model_id: spec.id.clone(),
                faces: all_faces,
            })
        }
        CoreAiCapability::FaceRecognition => {
            let mut all_recognized = Vec::new();
            for kf in &keyframes {
                let frame_rec = run_sface_recognition_in_project(&kf.png_path, project_root)?;
                let (st, en) = frame_window_for_timestamp(kf.actual_time_sec, effective_dur);
                let out = CoreAiExecutionOutput::FaceRecognition {
                    model_id: spec.id.clone(),
                    recognized_faces: frame_rec.clone(),
                };
                ingest_output_into_media_map(
                    media_map,
                    asset_id,
                    &out,
                    VisualSpanHint {
                        start_sec: st,
                        end_sec: en,
                        continuous: false,
                    },
                )?;
                all_recognized.extend(frame_rec);
            }
            Ok(CoreAiExecutionOutput::FaceRecognition {
                model_id: spec.id.clone(),
                recognized_faces: all_recognized,
            })
        }
        CoreAiCapability::VisualDecision | CoreAiCapability::VisualDescription => {
            let is_desc = spec.capability == CoreAiCapability::VisualDescription;
            let mut primary_out: Option<CoreAiExecutionOutput> = None;
            for kf in &keyframes {
                let report = run_visual_analysis_on_image(
                    &spec.id,
                    &kf.png_path,
                    req.text_prompt.as_deref(),
                    is_desc,
                )?;
                let (st, en) = frame_window_for_timestamp(kf.actual_time_sec, effective_dur);
                let out = CoreAiExecutionOutput::VisualReport {
                    model_id: spec.id.clone(),
                    reply: report.reply,
                    telemetry: report.telemetry,
                    quality_score: report.quality_score,
                    decision: report.decision,
                    grounded_report: report.grounded_report,
                };
                ingest_output_into_media_map(
                    media_map,
                    asset_id,
                    &out,
                    VisualSpanHint {
                        start_sec: st,
                        end_sec: en,
                        continuous: false,
                    },
                )?;
                if primary_out.is_none() {
                    primary_out = Some(out);
                }
            }
            primary_out.ok_or_else(|| anyhow::anyhow!("No keyframes decoded for visual analysis"))
        }
        _ => unreachable!("filtered by capability match"),
    }
}

fn push_analyzed_span(
    media_map: &mut MediaMap,
    asset_id: &str,
    analysis_key: &str,
    model_id: &str,
    start_sec: f64,
    end_sec: f64,
    continuous: bool,
) {
    let span_start = start_sec.max(0.0);
    let span_end = end_sec.max(span_start);
    media_map.upsert_analyzed_span(
        asset_id,
        AnalyzedSpan {
            analysis_key: analysis_key.to_string(),
            model_id: model_id.to_string(),
            start_sec: span_start,
            end_sec: span_end,
            continuous,
        },
    );
}

fn next_obs_id(media_map: &MediaMap, prefix: &str) -> String {
    format!("obs_{prefix}_{:04}", media_map.observations.len() + 1)
}

fn ingest_output_into_media_map(
    media_map: &mut MediaMap,
    asset_id: &str,
    output: &CoreAiExecutionOutput,
    visual_span: VisualSpanHint,
) -> Result<()> {
    let base_duration = media_map
        .assets
        .get(asset_id)
        .map(|a| a.duration_sec)
        .unwrap_or(0.0);

    match output {
        CoreAiExecutionOutput::Transcript {
            model_id,
            transcript,
        } => {
            let cap = global_model_catalog()
                .get(model_id)
                .map(|m| m.capability)
                .unwrap_or(CoreAiCapability::Transcribe);
            let key = if cap == CoreAiCapability::WordAlignment {
                "speech.alignment"
            } else {
                "speech.transcript"
            };
            let max_end = transcript
                .segments
                .iter()
                .map(|s| s.end_sec)
                .chain(transcript.words.iter().map(|w| w.end_sec))
                .fold(base_duration, f64::max);

            if let Some(asset) = media_map.assets.get_mut(asset_id) {
                asset.words = transcript.words.clone();
            }
            media_map.clear_observations_for_key(asset_id, key, None);
            push_analyzed_span(media_map, asset_id, key, model_id, 0.0, max_end, true);
            if cap == CoreAiCapability::WordAlignment {
                // Alignment also guarantees speech.transcript coverage when words were aligned.
                push_analyzed_span(
                    media_map,
                    asset_id,
                    "speech.transcript",
                    model_id,
                    0.0,
                    max_end,
                    true,
                );
            }

            for seg in &transcript.segments {
                let obs = MediaObservation {
                    id: next_obs_id(media_map, "asr"),
                    asset_id: asset_id.to_string(),
                    analysis_key: key.to_string(),
                    start_sec: seg.start_sec,
                    end_sec: seg.end_sec,
                    text: seg.text.clone(),
                    speaker: seg.speaker.clone(),
                    receipt_id: None,
                };
                media_map.upsert_observation(obs)?;
            }
        }
        CoreAiExecutionOutput::VoiceActivity {
            model_id,
            duration_sec,
            segments,
        } => {
            let span_end = base_duration.max(*duration_sec);
            media_map.clear_observations_for_key(asset_id, "audio.vad", None);
            push_analyzed_span(
                media_map,
                asset_id,
                "audio.vad",
                model_id,
                0.0,
                span_end,
                true,
            );
            for seg in segments {
                let obs = MediaObservation {
                    id: next_obs_id(media_map, "vad"),
                    asset_id: asset_id.to_string(),
                    analysis_key: "audio.vad".to_string(),
                    start_sec: seg.start_sec,
                    end_sec: seg.end_sec,
                    text: format!("speech_active (p={:.2})", seg.probability),
                    speaker: None,
                    receipt_id: None,
                };
                media_map.upsert_observation(obs)?;
            }
        }
        CoreAiExecutionOutput::SpeakerDiarization {
            model_id,
            duration_sec,
            turns,
            ..
        } => {
            let span_end = base_duration.max(*duration_sec);
            media_map.clear_observations_for_key(asset_id, "speech.diarization", None);
            push_analyzed_span(
                media_map,
                asset_id,
                "speech.diarization",
                model_id,
                0.0,
                span_end,
                true,
            );
            for turn in turns {
                let obs = MediaObservation {
                    id: next_obs_id(media_map, "spk"),
                    asset_id: asset_id.to_string(),
                    analysis_key: "speech.diarization".to_string(),
                    start_sec: turn.start_sec,
                    end_sec: turn.end_sec,
                    text: format!(
                        "{} (F0={:.0}Hz, centroid={:.0}Hz, conf={:.2})",
                        turn.speaker_id,
                        turn.mean_pitch_hz,
                        turn.spectral_centroid_hz,
                        turn.confidence
                    ),
                    speaker: Some(turn.speaker_id.clone()),
                    receipt_id: None,
                };
                media_map.upsert_observation(obs)?;
            }
        }
        CoreAiExecutionOutput::SpeechDenoised {
            model_id,
            output_wav,
            sample_rate,
            duration_sec,
            snr_improvement_db,
            ..
        } => {
            let span_end = base_duration.max(*duration_sec);
            push_analyzed_span(
                media_map,
                asset_id,
                "audio.denoise",
                model_id,
                0.0,
                span_end,
                true,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "denoise"),
                asset_id: asset_id.to_string(),
                analysis_key: "audio.denoise".to_string(),
                start_sec: 0.0,
                end_sec: span_end,
                text: format!(
                    "denoised {}Hz -> {} (+{:.1}dB SNR)",
                    sample_rate,
                    output_wav.display(),
                    snr_improvement_db
                ),
                speaker: None,
                receipt_id: None,
            };
            media_map.upsert_observation(obs)?;
        }
        CoreAiExecutionOutput::VocalSeparated {
            model_id,
            vocals_wav,
            instrumental_wav,
            duration_sec,
            vocal_energy_ratio,
            ..
        } => {
            let span_end = base_duration.max(*duration_sec);
            push_analyzed_span(
                media_map,
                asset_id,
                "audio.stems",
                model_id,
                0.0,
                span_end,
                true,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "stems"),
                asset_id: asset_id.to_string(),
                analysis_key: "audio.stems".to_string(),
                start_sec: 0.0,
                end_sec: span_end,
                text: format!(
                    "vocals={}, instrumental={}, vocal_ratio={:.2}",
                    vocals_wav.display(),
                    instrumental_wav.display(),
                    vocal_energy_ratio
                ),
                speaker: None,
                receipt_id: None,
            };
            media_map.upsert_observation(obs)?;
        }
        CoreAiExecutionOutput::BeatAnalysis {
            model_id,
            estimated_bpm,
            beats_sec,
            downbeats_sec,
        } => {
            let span_end = beats_sec.last().copied().unwrap_or(0.0).max(base_duration);
            push_analyzed_span(
                media_map,
                asset_id,
                "audio.beats",
                model_id,
                0.0,
                span_end,
                true,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "beat"),
                asset_id: asset_id.to_string(),
                analysis_key: "audio.beats".to_string(),
                start_sec: 0.0,
                end_sec: span_end,
                text: format!(
                    "bpm={estimated_bpm:.1}, beats={}, downbeats={}",
                    beats_sec.len(),
                    downbeats_sec.len()
                ),
                speaker: None,
                receipt_id: None,
            };
            media_map.upsert_observation(obs)?;
        }
        CoreAiExecutionOutput::SoundTags { model_id, tags } => {
            let key = if model_id == "clap-music" {
                "audio.music"
            } else {
                "audio.events"
            };
            let max_end = tags
                .iter()
                .map(|t| t.start + t.duration)
                .fold(base_duration, f64::max);
            media_map.clear_observations_for_key(asset_id, key, None);
            push_analyzed_span(media_map, asset_id, key, model_id, 0.0, max_end, true);
            let mut grouped: BTreeMap<(i64, i64), (f64, f64, Vec<String>)> = BTreeMap::new();
            for tag in tags {
                let st = round3(tag.start.max(0.0));
                let en = round3((tag.start + tag.duration).max(st));
                let ms_key = ((st * 1000.0).round() as i64, (en * 1000.0).round() as i64);
                grouped
                    .entry(ms_key)
                    .or_insert_with(|| (st, en, Vec::new()))
                    .2
                    .push(format!("{} (conf={:.2})", tag.identifier, tag.confidence));
            }
            for (_, (st, en, labels)) in grouped {
                let obs = MediaObservation {
                    id: next_obs_id(media_map, "snd"),
                    asset_id: asset_id.to_string(),
                    analysis_key: key.to_string(),
                    start_sec: st,
                    end_sec: en,
                    text: labels.join("; "),
                    speaker: None,
                    receipt_id: None,
                };
                media_map.upsert_observation(obs)?;
            }
        }
        CoreAiExecutionOutput::OcrResults {
            model_id,
            observations,
        } => {
            let rcpt = media_map.issue_viewing_receipt(asset_id, &format!("coreai:{model_id}"));
            push_analyzed_span(
                media_map,
                asset_id,
                "visual.ocr",
                model_id,
                visual_span.start_sec,
                visual_span.end_sec,
                visual_span.continuous,
            );
            let lines: Vec<&str> = observations
                .iter()
                .map(|o| o.text.trim())
                .filter(|t| !t.is_empty())
                .collect();
            if lines.is_empty() {
                media_map.clear_observations_for_key(
                    asset_id,
                    "visual.ocr",
                    Some((visual_span.start_sec, visual_span.end_sec)),
                );
            } else {
                let obs = MediaObservation {
                    id: next_obs_id(media_map, "ocr"),
                    asset_id: asset_id.to_string(),
                    analysis_key: "visual.ocr".to_string(),
                    start_sec: visual_span.start_sec,
                    end_sec: visual_span.end_sec,
                    text: lines.join("\n"),
                    speaker: None,
                    receipt_id: rcpt,
                };
                media_map.upsert_observation(obs)?;
            }
        }
        CoreAiExecutionOutput::FaceResults { model_id, faces } => {
            let rcpt = media_map.issue_viewing_receipt(asset_id, &format!("coreai:{model_id}"));
            push_analyzed_span(
                media_map,
                asset_id,
                "visual.faces",
                model_id,
                visual_span.start_sec,
                visual_span.end_sec,
                visual_span.continuous,
            );
            if faces.is_empty() {
                media_map.clear_observations_for_key(
                    asset_id,
                    "visual.faces",
                    Some((visual_span.start_sec, visual_span.end_sec)),
                );
            } else {
                let summary: Vec<String> = faces
                    .iter()
                    .enumerate()
                    .map(|(idx, face)| {
                        format!(
                            "face_{} conf={:.2} box=({:.2},{:.2},{:.2},{:.2}) landmarks={}",
                            idx + 1,
                            face.confidence,
                            face.x,
                            face.y,
                            face.width,
                            face.height,
                            face.landmark_points
                        )
                    })
                    .collect();
                let obs = MediaObservation {
                    id: next_obs_id(media_map, "face"),
                    asset_id: asset_id.to_string(),
                    analysis_key: "visual.faces".to_string(),
                    start_sec: visual_span.start_sec,
                    end_sec: visual_span.end_sec,
                    text: summary.join("; "),
                    speaker: None,
                    receipt_id: rcpt,
                };
                media_map.upsert_observation(obs)?;
            }
        }
        CoreAiExecutionOutput::FaceRecognition {
            model_id,
            recognized_faces,
        } => {
            let rcpt = media_map.issue_viewing_receipt(asset_id, &format!("coreai:{model_id}"));
            push_analyzed_span(
                media_map,
                asset_id,
                "visual.identity",
                model_id,
                visual_span.start_sec,
                visual_span.end_sec,
                visual_span.continuous,
            );
            if recognized_faces.is_empty() {
                media_map.clear_observations_for_key(
                    asset_id,
                    "visual.identity",
                    Some((visual_span.start_sec, visual_span.end_sec)),
                );
            } else {
                let summary: Vec<String> = recognized_faces
                    .iter()
                    .map(|rf| {
                        format!(
                            "{} (sim={:.2}, dim={})",
                            rf.entity_id, rf.similarity, rf.embedding_dim
                        )
                    })
                    .collect();
                let primary_speaker = if recognized_faces.len() == 1 {
                    Some(recognized_faces[0].entity_id.clone())
                } else {
                    Some(
                        recognized_faces
                            .iter()
                            .map(|rf| rf.entity_id.as_str())
                            .collect::<Vec<_>>()
                            .join(", "),
                    )
                };
                let obs = MediaObservation {
                    id: next_obs_id(media_map, "id"),
                    asset_id: asset_id.to_string(),
                    analysis_key: "visual.identity".to_string(),
                    start_sec: visual_span.start_sec,
                    end_sec: visual_span.end_sec,
                    text: summary.join("; "),
                    speaker: primary_speaker,
                    receipt_id: rcpt,
                };
                media_map.upsert_observation(obs)?;
            }
        }
        CoreAiExecutionOutput::VisualReport {
            model_id,
            telemetry,
            grounded_report,
            reply,
            ..
        } => {
            let cap = global_model_catalog()
                .get(model_id)
                .map(|m| m.capability)
                .unwrap_or(CoreAiCapability::VisualDecision);
            let key = if cap == CoreAiCapability::VisualDescription {
                "visual.description"
            } else {
                "visual.decision"
            };
            if let Some(asset) = media_map.assets.get_mut(asset_id) {
                asset.width = Some(telemetry.width);
                asset.height = Some(telemetry.height);
            }
            let rcpt = media_map.issue_viewing_receipt(asset_id, &format!("coreai:{model_id}"));
            push_analyzed_span(
                media_map,
                asset_id,
                key,
                model_id,
                visual_span.start_sec,
                visual_span.end_sec,
                visual_span.continuous,
            );
            let text = reply
                .text
                .clone()
                .filter(|t| !t.trim().is_empty())
                .unwrap_or_else(|| grounded_report.clone());
            let obs = MediaObservation {
                id: next_obs_id(media_map, "vis"),
                asset_id: asset_id.to_string(),
                analysis_key: key.to_string(),
                start_sec: visual_span.start_sec,
                end_sec: visual_span.end_sec,
                text,
                speaker: None,
                receipt_id: rcpt,
            };
            media_map.upsert_observation(obs)?;
        }
        CoreAiExecutionOutput::VisualDecision { model_id, reply } => {
            let rcpt = media_map.issue_viewing_receipt(asset_id, &format!("coreai:{model_id}"));
            push_analyzed_span(
                media_map,
                asset_id,
                "visual.decision",
                model_id,
                visual_span.start_sec,
                visual_span.end_sec,
                visual_span.continuous,
            );
            let text = reply
                .text
                .clone()
                .or_else(|| reply.reason.clone())
                .unwrap_or_else(|| reply.engine.clone());
            let obs = MediaObservation {
                id: next_obs_id(media_map, "vdec"),
                asset_id: asset_id.to_string(),
                analysis_key: "visual.decision".to_string(),
                start_sec: visual_span.start_sec,
                end_sec: visual_span.end_sec,
                text,
                speaker: None,
                receipt_id: rcpt,
            };
            media_map.upsert_observation(obs)?;
        }
        CoreAiExecutionOutput::SuperResolution {
            model_id,
            input_width,
            input_height,
            output_width,
            output_height,
            output_path,
        } => {
            let rcpt = media_map.issue_viewing_receipt(asset_id, &format!("coreai:{model_id}"));
            push_analyzed_span(
                media_map,
                asset_id,
                "visual.upscale",
                model_id,
                visual_span.start_sec,
                visual_span.end_sec,
                visual_span.continuous,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "sr"),
                asset_id: asset_id.to_string(),
                analysis_key: "visual.upscale".to_string(),
                start_sec: visual_span.start_sec,
                end_sec: visual_span.end_sec,
                text: format!(
                    "{input_width}x{input_height} -> {output_width}x{output_height} ({})",
                    output_path.display()
                ),
                speaker: None,
                receipt_id: rcpt,
            };
            media_map.upsert_observation(obs)?;
        }
        CoreAiExecutionOutput::MattingMask {
            model_id,
            png_bytes_len,
            saved_path,
        } => {
            let rcpt = media_map.issue_viewing_receipt(asset_id, &format!("coreai:{model_id}"));
            push_analyzed_span(
                media_map,
                asset_id,
                "visual.matting",
                model_id,
                visual_span.start_sec,
                visual_span.end_sec,
                visual_span.continuous,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "mat"),
                asset_id: asset_id.to_string(),
                analysis_key: "visual.matting".to_string(),
                start_sec: visual_span.start_sec,
                end_sec: visual_span.end_sec,
                text: format!(
                    "matting mask ({png_bytes_len} bytes, path={:?})",
                    saved_path.as_ref().map(|p| p.display().to_string())
                ),
                speaker: None,
                receipt_id: rcpt,
            };
            media_map.upsert_observation(obs)?;
        }
        CoreAiExecutionOutput::ImageEmbedding {
            model_id,
            vector_space,
            dimension,
            ..
        } => {
            let rcpt = media_map.issue_viewing_receipt(asset_id, &format!("coreai:{model_id}"));
            push_analyzed_span(
                media_map,
                asset_id,
                "visual.embedding",
                model_id,
                visual_span.start_sec,
                visual_span.end_sec,
                visual_span.continuous,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "iemb"),
                asset_id: asset_id.to_string(),
                analysis_key: "visual.embedding".to_string(),
                start_sec: visual_span.start_sec,
                end_sec: visual_span.end_sec,
                text: format!("image_feature_print space={vector_space} dim={dimension}"),
                speaker: None,
                receipt_id: rcpt,
            };
            media_map.upsert_observation(obs)?;
        }
        CoreAiExecutionOutput::TextEmbedding {
            model_id,
            vector_space,
            dimension,
            ..
        } => {
            push_analyzed_span(
                media_map,
                asset_id,
                "text.embedding",
                model_id,
                0.0,
                base_duration,
                true,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "temb"),
                asset_id: asset_id.to_string(),
                analysis_key: "text.embedding".to_string(),
                start_sec: 0.0,
                end_sec: base_duration,
                text: format!("text_embedding space={vector_space} dim={dimension}"),
                speaker: None,
                receipt_id: None,
            };
            media_map.upsert_observation(obs)?;
        }
        CoreAiExecutionOutput::SpeechSynthesized {
            model_id,
            output_wav,
            frames_written,
        }
        | CoreAiExecutionOutput::VoiceCloned {
            model_id,
            output_wav,
            frames_written,
            ..
        } => {
            push_analyzed_span(
                media_map,
                asset_id,
                "audio.tts",
                model_id,
                0.0,
                base_duration,
                true,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "tts"),
                asset_id: asset_id.to_string(),
                analysis_key: "audio.tts".to_string(),
                start_sec: 0.0,
                end_sec: base_duration,
                text: format!(
                    "synthesized {} ({frames_written} frames)",
                    output_wav.display()
                ),
                speaker: None,
                receipt_id: None,
            };
            media_map.upsert_observation(obs)?;
        }
        CoreAiExecutionOutput::CoreAiSpecialized {
            model_id,
            inspection,
        } => {
            push_analyzed_span(
                media_map,
                asset_id,
                "coreai.specialized",
                model_id,
                0.0,
                base_duration,
                true,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "spec"),
                asset_id: asset_id.to_string(),
                analysis_key: "coreai.specialized".to_string(),
                start_sec: 0.0,
                end_sec: base_duration,
                text: format!(
                    "bundle={} valid={} specialized={}",
                    inspection.path, inspection.valid_coreai_asset, inspection.specialized
                ),
                speaker: None,
                receipt_id: None,
            };
            media_map.upsert_observation(obs)?;
        }
        CoreAiExecutionOutput::HardwareStatus { model_id, status } => {
            push_analyzed_span(
                media_map,
                asset_id,
                "coreai.runtime",
                model_id,
                0.0,
                base_duration,
                true,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "hw"),
                asset_id: asset_id.to_string(),
                analysis_key: "coreai.runtime".to_string(),
                start_sec: 0.0,
                end_sec: base_duration,
                text: format!(
                    "device={} coreai_stream_ready={}",
                    status.metal_device, status.coreai_compute_stream_ready
                ),
                speaker: None,
                receipt_id: None,
            };
            media_map.upsert_observation(obs)?;
        }
    }

    Ok(())
}
