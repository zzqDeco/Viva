//! `viva-effects` — Complete 328 AE-Grade `builtin.*@1` Effect & Transition Engine for macOS.
//!
//! Includes:
//! - `catalog`: All 328 versioned `builtin.<name>@1` manifests with typed parameter schemas, bounds, and defaults.
//! - `luts`: 18 built-in Camera Log transfer curves (Apple Log 1/2, S-Log3, C-Log 2/3, D-Log/D-Log M, F-Log 1/2, V-Log, ACES) + `.cube` 3D tetrahedral LUT evaluator.
//! - `metal_kernels`: Embedded Apple Silicon Metal Shading Language (MSL 3.x) compute kernel source library.
//! - `processor`, `transitions`, `audio_dsp`, and modular rayon-parallel shader engines executing all 328 nodes.

pub mod audio_dsp;
pub mod catalog;
pub mod luts;
pub mod metal_kernels;
pub mod processor;
mod shaders_color;
mod shaders_key_channel;
mod shaders_sim_vr_time;
mod shaders_spatial;
mod shaders_stylize_gen;
pub mod transitions;

pub use rayon;

pub use catalog::{
    ALL_328_EFFECT_IDS, EffectCatalog, EffectCategory, EffectManifest, EffectParamKind,
    EffectParamSpec, EffectStage, global_catalog,
};
pub use luts::{CameraLogPreset, CubeLut3D};
pub use metal_kernels::{
    METAL_COMMON_HEADER, METAL_EFFECT_SHADERS, MetalKernelEntry, combined_metal_library_source,
    metal_kernel_for_effect,
};
pub use processor::{RgbaFrame, apply_audio_effect, apply_effect_chain, apply_transition};
