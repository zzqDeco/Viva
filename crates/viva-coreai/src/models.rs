//! Complete catalog & native Apple Silicon execution dispatcher for all **46** CoreAI models & runtimes.

use crate::asset_registry::{CachedSpecializationRecord, CoreAiAssetRegistry};
use crate::dsp_audio::{
    SpeakerTurn, SpeechSegment, TranscriptResult, VoiceReferenceProfile, analyze_reference_voice,
    apply_voice_clone_timbre_transfer, load_audio_any_container, run_beat_tracking, run_silero_vad,
    run_speaker_diarization, run_speech_denoise_48k, run_transcribe_or_align, run_vocal_separation,
};
use crate::media_map::{AnalyzedSpan, MediaAssetEntry, MediaMap, MediaObservation};
use crate::vision_upscale::{
    RecognizedFace, VisualImageTelemetry, run_sface_recognition, run_super_resolution_x4,
    run_visual_analysis_on_image,
};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use viva_apple_sys::{
    CoreAiAssetInspection, CoreAiHardwareStatus, FoundationModelReply, SoundClassificationTag,
    VisionFaceObservation, VisionOcrObservation, foundation_model_respond, nl_sentence_embedding,
    query_coreai_hardware_status, sound_classify_audio, tts_synthesize_to_wav, vision_detect_faces,
    vision_foreground_subject_mask_png, vision_image_feature_print, vision_person_segmentation_png,
    vision_recognize_text,
};

/// Exact sorted list of all 46 runtime & model capabilities migrated to Apple native CoreAI.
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
}

pub struct CoreAiModelCatalog {
    ordered: Vec<CoreAiModelSpec>,
    by_id: HashMap<String, CoreAiModelSpec>,
}

static MODEL_CATALOG: OnceLock<CoreAiModelCatalog> = OnceLock::new();

pub fn global_model_catalog() -> &'static CoreAiModelCatalog {
    MODEL_CATALOG.get_or_init(CoreAiModelCatalog::build)
}

impl CoreAiModelCatalog {
    pub fn build() -> Self {
        let mut ordered = Vec::with_capacity(ALL_46_MODEL_IDS.len());
        let mut by_id = HashMap::with_capacity(ALL_46_MODEL_IDS.len());
        for &id in ALL_46_MODEL_IDS {
            let spec = build_model_spec(id);
            by_id.insert(id.to_string(), spec.clone());
            ordered.push(spec);
        }
        Self { ordered, by_id }
    }

    pub fn len(&self) -> usize {
        self.ordered.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ordered.is_empty()
    }

    pub fn all(&self) -> &[CoreAiModelSpec] {
        &self.ordered
    }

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
        supports_custom_coreai_bundle: true,
        summary_zh: summary_zh.to_string(),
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
            "Apple Vision FeaturePrint + NLEmbedding 精准图文向量检索",
            ImageTextEmbedding,
            VisionNeuralEngine,
            "Vision.framework (VNGenerateImageFeaturePrintRequest) + NaturalLanguage.framework",
            &["ANE"],
            "原生 L2 归一化视觉特征指纹与中英文语义向量索引，支持用自然语言搜画面",
        ),
        "siglip2-base-mlx8" | "siglip2-base-onnx" => spec(
            id,
            "Apple Vision 极速图文向量索引 (Fast FeaturePrint)",
            ImageTextEmbedding,
            VisionNeuralEngine,
            "Vision.framework (VNGenerateImageFeaturePrintRequest)",
            &["ANE"],
            "毫秒级单帧硬件特征提取，适合海量素材库极速建索引",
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
    ImageEmbedding {
        model_id: String,
        dimension: usize,
        vector_preview: Vec<f32>,
    },
    TextEmbedding {
        model_id: String,
        dimension: usize,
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

    /// Executes any of the 46 registered CoreAI models/capabilities natively via `viva-apple-sys`,
    /// real Audio DSP (`dsp_audio`), and Vision / Super-Resolution (`vision_upscale`).
    pub fn execute(req: &CoreAiExecutionRequest) -> Result<CoreAiExecutionOutput> {
        let catalog = global_model_catalog();
        let Some(spec) = catalog.get(&req.model_id) else {
            bail!("Unknown CoreAI model ID '{}'", req.model_id);
        };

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
                    anyhow::anyhow!("{} requires input_path (WAV audio)", spec.id)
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
                let duration_sec = (audio.duration_sec() * 1000.0).round() / 1000.0;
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
                let duration_sec = (audio.duration_sec() * 1000.0).round() / 1000.0;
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
                    anyhow::anyhow!("{} (SpeechDenoise) requires input_path (WAV)", spec.id)
                })?;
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
                    anyhow::anyhow!("{} (VocalSeparation) requires input_path (WAV)", spec.id)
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
                    .unwrap_or("欢迎使用 Viva 纯原生 Apple CoreAI 视频工作台。");
                let lang = req.language.as_deref().unwrap_or("zh-CN");
                let out = req
                    .output_path
                    .clone()
                    .unwrap_or_else(|| std::env::temp_dir().join("viva-tts-out.wav"));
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
                    .unwrap_or("欢迎使用 Viva 纯原生 Apple CoreAI 音色克隆旁白。");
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
                let observations = vision_recognize_text(path)?;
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
                let faces = vision_detect_faces(path)?;
                Ok(CoreAiExecutionOutput::FaceResults {
                    model_id: spec.id.clone(),
                    faces,
                })
            }
            CoreAiCapability::FaceRecognition => {
                let path = req.input_path.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("{} (FaceRecognition) requires input_path", spec.id)
                })?;
                let recognized_faces = run_sface_recognition(path)?;
                Ok(CoreAiExecutionOutput::FaceRecognition {
                    model_id: spec.id.clone(),
                    recognized_faces,
                })
            }
            CoreAiCapability::ImageTextEmbedding => {
                if let Some(ref img_path) = req.input_path {
                    let vec = vision_image_feature_print(img_path)?;
                    let dim = vec.len();
                    return Ok(CoreAiExecutionOutput::ImageEmbedding {
                        model_id: spec.id.clone(),
                        dimension: dim,
                        vector_preview: vec.into_iter().take(16).collect(),
                    });
                }
                if let Some(ref text) = req.text_prompt {
                    let lang = req.language.as_deref().unwrap_or("zh-CN");
                    let vec = nl_sentence_embedding(text, lang)?;
                    let dim = vec.len();
                    return Ok(CoreAiExecutionOutput::TextEmbedding {
                        model_id: spec.id.clone(),
                        dimension: dim,
                        vector_preview: vec.into_iter().take(16).collect(),
                    });
                }
                bail!("Embedding requires either input_path (image) or text_prompt (text)");
            }
            CoreAiCapability::Matting => {
                let path = req
                    .input_path
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("Matting requires input_path"))?;
                let bytes = std::fs::read(path)?;
                let png = if spec.id == "mediapipe-selfie" {
                    vision_person_segmentation_png(&bytes)
                        .or_else(|_| vision_foreground_subject_mask_png(&bytes))?
                } else {
                    vision_foreground_subject_mask_png(&bytes)?
                };
                if let Some(ref out) = req.output_path {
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
                let res = run_super_resolution_x4(&spec.id, path, req.output_path.as_deref())?;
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
                    let report = run_visual_analysis_on_image(
                        &spec.id,
                        img_path,
                        req.text_prompt.as_deref(),
                        is_desc,
                    )?;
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
            CoreAiCapability::NativeSystemRuntime => {
                let registry = Self::asset_registry();
                if let Some(ref candidate) = req.input_path {
                    let record =
                        registry.inspect_and_specialize_cached(&spec.id, Some(candidate), None)?;
                    return Ok(CoreAiExecutionOutput::CoreAiSpecialized {
                        model_id: spec.id.clone(),
                        inspection: record.inspection,
                    });
                }
                if let Ok(Some(local_bundle)) = registry.locate_bundle(&spec.id) {
                    let record = registry.inspect_and_specialize_cached(
                        &spec.id,
                        Some(&local_bundle),
                        None,
                    )?;
                    return Ok(CoreAiExecutionOutput::CoreAiSpecialized {
                        model_id: spec.id.clone(),
                        inspection: record.inspection,
                    });
                }
                let status = query_coreai_hardware_status()?;
                Ok(CoreAiExecutionOutput::HardwareStatus {
                    model_id: spec.id.clone(),
                    status,
                })
            }
        }
    }

    /// Executes a CoreAI analysis on an existing `MediaAssetEntry` inside `media_map` and
    /// automatically records `AnalyzedSpan`, `MediaObservation` (with authentic viewing receipt
    /// for `visual.*` analyses), and `WordTimestamp` entries into `media_map`.
    pub fn execute_into_media_map(
        media_map: &mut MediaMap,
        asset_id: &str,
        req: &CoreAiExecutionRequest,
    ) -> Result<CoreAiExecutionOutput> {
        let asset_media_path = media_map
            .assets
            .get(asset_id)
            .map(|a| a.media_path.clone())
            .ok_or_else(|| anyhow::anyhow!("Unknown asset '{asset_id}' in MediaMap"))?;

        let mut effective_req = req.clone();
        if effective_req.input_path.is_none()
            && !asset_media_path.is_empty()
            && !asset_media_path.starts_with('@')
        {
            effective_req.input_path = Some(PathBuf::from(&asset_media_path));
        }

        let output = Self::execute(&effective_req)?;
        ingest_output_into_media_map(media_map, asset_id, &output)?;
        Ok(output)
    }

    /// Registers `asset` in `media_map` (if absent) and executes `req` into `media_map`.
    pub fn analyze_asset_into_media_map(
        media_map: &mut MediaMap,
        asset: MediaAssetEntry,
        req: &CoreAiExecutionRequest,
    ) -> Result<CoreAiExecutionOutput> {
        let asset_id = asset.asset_id.clone();
        media_map.assets.entry(asset_id.clone()).or_insert(asset);
        Self::execute_into_media_map(media_map, &asset_id, req)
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
    if let Some(asset) = media_map.assets.get_mut(asset_id) {
        if end_sec > asset.duration_sec {
            asset.duration_sec = end_sec;
        }
        let span_end = asset.duration_sec.max(end_sec).max(start_sec);
        let exists = asset.analyzed_spans.iter().any(|s| {
            s.analysis_key == analysis_key
                && s.model_id == model_id
                && (s.start_sec - start_sec).abs() < 1e-3
                && (s.end_sec - span_end).abs() < 1e-3
                && s.continuous == continuous
        });
        if !exists {
            asset.analyzed_spans.push(AnalyzedSpan {
                analysis_key: analysis_key.to_string(),
                model_id: model_id.to_string(),
                start_sec,
                end_sec: span_end,
                continuous,
            });
        }
    }
}

fn next_obs_id(media_map: &MediaMap, prefix: &str) -> String {
    format!("obs_{prefix}_{:04}", media_map.observations.len() + 1)
}

fn ingest_output_into_media_map(
    media_map: &mut MediaMap,
    asset_id: &str,
    output: &CoreAiExecutionOutput,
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
                media_map.record_receipt_observation(obs)?;
            }
        }
        CoreAiExecutionOutput::VoiceActivity {
            model_id,
            duration_sec,
            segments,
        } => {
            let span_end = base_duration.max(*duration_sec);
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
                media_map.record_receipt_observation(obs)?;
            }
        }
        CoreAiExecutionOutput::SpeakerDiarization {
            model_id,
            duration_sec,
            turns,
            ..
        } => {
            let span_end = base_duration.max(*duration_sec);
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
                media_map.record_receipt_observation(obs)?;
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
            media_map.record_receipt_observation(obs)?;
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
            media_map.record_receipt_observation(obs)?;
        }
        CoreAiExecutionOutput::BeatAnalysis {
            model_id,
            estimated_bpm,
            beats_sec,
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
                text: format!("bpm={estimated_bpm:.1}, beats={}", beats_sec.len()),
                speaker: None,
                receipt_id: None,
            };
            media_map.record_receipt_observation(obs)?;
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
            push_analyzed_span(media_map, asset_id, key, model_id, 0.0, max_end, true);
            for tag in tags {
                let obs = MediaObservation {
                    id: next_obs_id(media_map, "snd"),
                    asset_id: asset_id.to_string(),
                    analysis_key: key.to_string(),
                    start_sec: tag.start,
                    end_sec: tag.start + tag.duration,
                    text: format!("{} (conf={:.2})", tag.identifier, tag.confidence),
                    speaker: None,
                    receipt_id: None,
                };
                media_map.record_receipt_observation(obs)?;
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
                0.0,
                base_duration,
                true,
            );
            for item in observations {
                let obs = MediaObservation {
                    id: next_obs_id(media_map, "ocr"),
                    asset_id: asset_id.to_string(),
                    analysis_key: "visual.ocr".to_string(),
                    start_sec: 0.0,
                    end_sec: base_duration,
                    text: item.text.clone(),
                    speaker: None,
                    receipt_id: rcpt.clone(),
                };
                media_map.record_receipt_observation(obs)?;
            }
        }
        CoreAiExecutionOutput::FaceResults { model_id, faces } => {
            let rcpt = media_map.issue_viewing_receipt(asset_id, &format!("coreai:{model_id}"));
            push_analyzed_span(
                media_map,
                asset_id,
                "visual.faces",
                model_id,
                0.0,
                base_duration,
                true,
            );
            for (idx, face) in faces.iter().enumerate() {
                let obs = MediaObservation {
                    id: next_obs_id(media_map, "face"),
                    asset_id: asset_id.to_string(),
                    analysis_key: "visual.faces".to_string(),
                    start_sec: 0.0,
                    end_sec: base_duration,
                    text: format!(
                        "face_{} conf={:.2} box=({:.2},{:.2},{:.2},{:.2}) landmarks={}",
                        idx + 1,
                        face.confidence,
                        face.x,
                        face.y,
                        face.width,
                        face.height,
                        face.landmark_points
                    ),
                    speaker: None,
                    receipt_id: rcpt.clone(),
                };
                media_map.record_receipt_observation(obs)?;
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
                0.0,
                base_duration,
                true,
            );
            for rf in recognized_faces {
                let obs = MediaObservation {
                    id: next_obs_id(media_map, "id"),
                    asset_id: asset_id.to_string(),
                    analysis_key: "visual.identity".to_string(),
                    start_sec: 0.0,
                    end_sec: base_duration,
                    text: format!(
                        "{} (sim={:.2}, dim={})",
                        rf.entity_id, rf.similarity, rf.embedding_dim
                    ),
                    speaker: Some(rf.entity_id.clone()),
                    receipt_id: rcpt.clone(),
                };
                media_map.record_receipt_observation(obs)?;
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
            push_analyzed_span(media_map, asset_id, key, model_id, 0.0, base_duration, true);
            let text = reply
                .text
                .clone()
                .filter(|t| !t.trim().is_empty())
                .unwrap_or_else(|| grounded_report.clone());
            let obs = MediaObservation {
                id: next_obs_id(media_map, "vis"),
                asset_id: asset_id.to_string(),
                analysis_key: key.to_string(),
                start_sec: 0.0,
                end_sec: base_duration,
                text,
                speaker: None,
                receipt_id: rcpt,
            };
            media_map.record_receipt_observation(obs)?;
        }
        CoreAiExecutionOutput::VisualDecision { model_id, reply } => {
            let rcpt = media_map.issue_viewing_receipt(asset_id, &format!("coreai:{model_id}"));
            push_analyzed_span(
                media_map,
                asset_id,
                "visual.decision",
                model_id,
                0.0,
                base_duration,
                true,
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
                start_sec: 0.0,
                end_sec: base_duration,
                text,
                speaker: None,
                receipt_id: rcpt,
            };
            media_map.record_receipt_observation(obs)?;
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
                0.0,
                base_duration,
                true,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "sr"),
                asset_id: asset_id.to_string(),
                analysis_key: "visual.upscale".to_string(),
                start_sec: 0.0,
                end_sec: base_duration,
                text: format!(
                    "{input_width}x{input_height} -> {output_width}x{output_height} ({})",
                    output_path.display()
                ),
                speaker: None,
                receipt_id: rcpt,
            };
            media_map.record_receipt_observation(obs)?;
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
                0.0,
                base_duration,
                true,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "mat"),
                asset_id: asset_id.to_string(),
                analysis_key: "visual.matting".to_string(),
                start_sec: 0.0,
                end_sec: base_duration,
                text: format!(
                    "matting mask ({png_bytes_len} bytes, path={:?})",
                    saved_path.as_ref().map(|p| p.display().to_string())
                ),
                speaker: None,
                receipt_id: rcpt,
            };
            media_map.record_receipt_observation(obs)?;
        }
        CoreAiExecutionOutput::ImageEmbedding {
            model_id,
            dimension,
            ..
        } => {
            let rcpt = media_map.issue_viewing_receipt(asset_id, &format!("coreai:{model_id}"));
            push_analyzed_span(
                media_map,
                asset_id,
                "visual.embedding",
                model_id,
                0.0,
                base_duration,
                true,
            );
            let obs = MediaObservation {
                id: next_obs_id(media_map, "iemb"),
                asset_id: asset_id.to_string(),
                analysis_key: "visual.embedding".to_string(),
                start_sec: 0.0,
                end_sec: base_duration,
                text: format!("image_feature_print dim={dimension}"),
                speaker: None,
                receipt_id: rcpt,
            };
            media_map.record_receipt_observation(obs)?;
        }
        CoreAiExecutionOutput::TextEmbedding {
            model_id,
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
                text: format!("text_embedding dim={dimension}"),
                speaker: None,
                receipt_id: None,
            };
            media_map.record_receipt_observation(obs)?;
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
            media_map.record_receipt_observation(obs)?;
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
            media_map.record_receipt_observation(obs)?;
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
            media_map.record_receipt_observation(obs)?;
        }
    }

    Ok(())
}
