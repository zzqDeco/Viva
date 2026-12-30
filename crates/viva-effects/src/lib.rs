//! `viva-effects` — Complete 328 AE-Grade `builtin.*@1` Effect & Transition Engine for macOS.
//!
//! Includes:
//! - `catalog`: All 328 versioned `builtin.<name>@1` manifests with typed parameter schemas, bounds, and defaults.
//! - `luts`: 20 built-in Camera Log & SDR/Linear LUTs (Apple Log 1/2, S-Log3/Cine, C-Log 2/3, D-Log/D-Log M, F-Log 1/2, V-Log, I-Log, Legal/sRGB/Linear) + `.cube` 3D tetrahedral/trilinear LUT evaluator.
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

pub use audio_dsp::{AudioDspState, process_audio_block_no_alloc};
pub use catalog::{
    ALL_328_EFFECT_IDS, EffectCatalog, EffectCategory, EffectManifest, EffectParamKind,
    EffectParamSpec, EffectStage, global_catalog,
};
pub use luts::{
    CameraLogPreset, CubeLut3D, arri_logc3_to_linear, arri_logc4_to_linear,
    bmd_film_gen5_to_linear, red_log3g10_to_linear,
};
pub use metal_kernels::{
    ColorGradeUniforms, DistortWarpUniforms, KeyingChannelUniforms, METAL_COMMON_HEADER,
    METAL_EFFECT_SHADERS, MetalKernelEntry, SpatialBlurUniforms, Stylize3DGenUniforms,
    TransitionUniforms, Vr360SimUniforms, build_metal_gpu_pass, combined_metal_library_source,
    dispatch_all_7_metal_kernels_self_test, metal_kernel_for_effect, try_apply_metal_gpu_effect,
    try_apply_metal_gpu_transition,
};
pub use processor::{
    EffectChainContext, RgbaFrame, apply_audio_effect, apply_effect_chain,
    apply_effect_chain_with_context, apply_effect_chain_with_temporal, apply_transition,
    is_temporal_effect,
};
