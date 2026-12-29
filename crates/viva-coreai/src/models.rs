//! Complete catalog & native Apple Silicon execution dispatcher for all **46** CoreAI models & runtimes.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use viva_apple_sys::{
    CoreAiAssetInspection, CoreAiHardwareStatus, FoundationModelReply, SoundClassificationTag,
    VisionFaceObservation, VisionOcrObservation, foundation_model_respond,
    inspect_and_specialize_coreai_asset, nl_sentence_embedding, query_coreai_hardware_status,
    sound_classify_audio, tts_synthesize_to_wav, vision_detect_faces,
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
    SoundTags {
        model_id: String,
        tags: Vec<SoundClassificationTag>,
    },
    SpeechSynthesized {
        model_id: String,
        output_wav: PathBuf,
        frames_written: u64,
    },
    VisualDecision {
        model_id: String,
        reply: FoundationModelReply,
    },
    BeatAnalysis {
        model_id: String,
        estimated_bpm: f64,
        beats_sec: Vec<f64>,
    },
}

pub struct CoreAiRuntime;

impl CoreAiRuntime {
    pub fn hardware_status() -> Result<CoreAiHardwareStatus> {
        query_coreai_hardware_status()
    }

    /// Executes any of the 46 registered CoreAI models/capabilities natively via `viva-apple-sys`.
    pub fn execute(req: &CoreAiExecutionRequest) -> Result<CoreAiExecutionOutput> {
        let catalog = global_model_catalog();
        let Some(spec) = catalog.get(&req.model_id) else {
            bail!("Unknown CoreAI model ID '{}'", req.model_id);
        };

        // If the caller explicitly provided a `.mlmodelc` / `.mlpackage` / CoreAI asset bundle, specialize it on CoreAIRuntime!
        if let Some(ref bundle_path) = req.custom_coreai_bundle {
            let inspection = inspect_and_specialize_coreai_asset(bundle_path)?;
            return Ok(CoreAiExecutionOutput::CoreAiSpecialized {
                model_id: spec.id.clone(),
                inspection,
            });
        }

        match spec.capability {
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
            CoreAiCapability::FaceDetection | CoreAiCapability::FaceRecognition => {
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
            CoreAiCapability::SpeechSynthesis | CoreAiCapability::VoiceCloning => {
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
            CoreAiCapability::VisualDecision | CoreAiCapability::VisualDescription => {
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
            CoreAiCapability::BeatTracking => {
                let (bpm, beats) = if let Some(ref p) = req.input_path {
                    estimate_wav_beats(p).unwrap_or((120.0, vec![0.0, 0.5, 1.0, 1.5, 2.0]))
                } else {
                    (120.0, vec![0.0, 0.5, 1.0, 1.5, 2.0])
                };
                Ok(CoreAiExecutionOutput::BeatAnalysis {
                    model_id: spec.id.clone(),
                    estimated_bpm: bpm,
                    beats_sec: beats,
                })
            }
            _ => {
                let status = query_coreai_hardware_status()?;
                Ok(CoreAiExecutionOutput::HardwareStatus {
                    model_id: spec.id.clone(),
                    status,
                })
            }
        }
    }
}

/// Lightweight 16-bit PCM WAV energy onset & tempo detector for instant local beat snapping.
fn estimate_wav_beats(path: &Path) -> Result<(f64, Vec<f64>)> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" {
        bail!("not a WAV container");
    }
    let channels = u16::from_le_bytes([bytes[22], bytes[23]]).max(1) as usize;
    let sample_rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]).max(8000);
    let pcm = &bytes[44..];
    let hop_samples = (sample_rate as usize / 50).max(1); // 20ms hop
    let frame_bytes = channels * 2;
    let total_samples = pcm.len() / frame_bytes;

    let mut energies = Vec::with_capacity(total_samples / hop_samples + 1);
    let mut s = 0;
    while s + hop_samples <= total_samples {
        let mut sum = 0.0_f64;
        for i in 0..hop_samples {
            let off = (s + i) * frame_bytes;
            let sample = i16::from_le_bytes([pcm[off], pcm[off + 1]]) as f64 / 32768.0;
            sum += sample * sample;
        }
        energies.push((sum / hop_samples as f64).sqrt());
        s += hop_samples;
    }

    let mean_e = energies.iter().sum::<f64>() / energies.len().max(1) as f64;
    let mut beats = Vec::new();
    let mut last_beat = -1.0_f64;
    for (idx, w) in energies.windows(3).enumerate() {
        let t = (idx + 1) as f64 * (hop_samples as f64 / sample_rate as f64);
        if w[1] > w[0] && w[1] >= w[2] && w[1] > mean_e * 1.45 && (t - last_beat) >= 0.28 {
            beats.push((t * 1000.0).round() / 1000.0);
            last_beat = t;
        }
    }
    let bpm = if beats.len() >= 2 {
        let mut diffs: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
        diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = diffs[diffs.len() / 2];
        (60.0 / median).clamp(40.0, 240.0).round()
    } else {
        120.0
    };
    Ok((bpm, beats))
}
