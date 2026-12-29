//! `viva-coreai` — All 46 Media & AI Models Encapsulated on Apple macOS 27 Native `CoreAI`
//! (`CoreAIRuntime`, `FoundationModels`, `MediaIntelligence`, `Speech`, `Vision`, `SoundAnalysis`,
//! `MetalFX`, `AVFAudio`, `Accelerate`) + Three-Valued Logic (`True` / `False` / `Unknown`) Media Map.

pub mod media_map;
pub mod models;
pub use image;

pub use media_map::{
    AnalyzedSpan, MediaAssetEntry, MediaMap, MediaMapQuery, MediaMapQueryResult, MediaObservation,
    TruthValue, WordTimestamp,
};
pub use models::{
    ALL_46_MODEL_IDS, AppleCoreAiDriver, CoreAiCapability, CoreAiExecutionOutput,
    CoreAiExecutionRequest, CoreAiModelCatalog, CoreAiModelSpec, CoreAiRuntime,
    global_model_catalog,
};
