//! `viva-effects` — Complete 328 AE-Grade `builtin.*@1` Effect & Transition Engine for macOS.
//!
//! Includes:
//! - `catalog`: All 328 versioned `builtin.<name>@1` manifests with typed parameter schemas, bounds, and defaults.
//! - `luts`: 18 built-in Camera Log transfer curves (Apple Log 1/2, S-Log3, C-Log 2/3, D-Log/D-Log M, F-Log 1/2, V-Log, ACES) + `.cube` 3D tetrahedral LUT evaluator.
//! - `processor`: Deterministic RGBA pixel shader pipeline, two-clip transition blender, and 15-node biquad/dynamics Audio DSP processor.

pub mod catalog;
pub mod luts;
pub mod processor;
pub use rayon;

pub use catalog::{
    ALL_328_EFFECT_IDS, EffectCatalog, EffectCategory, EffectManifest, EffectParamKind,
    EffectParamSpec, EffectStage, global_catalog,
};
pub use luts::{CameraLogPreset, CubeLut3D};
pub use processor::{RgbaFrame, apply_audio_effect, apply_effect_chain, apply_transition};
