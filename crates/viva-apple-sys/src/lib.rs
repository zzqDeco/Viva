//! Safe Rust bindings to Viva's macOS 27 Apple Silicon Swift bridge (`CoreAI`, `FoundationModels`,
//! `MediaIntelligence`, `Vision`, `Speech`, `SoundAnalysis`, `AVFAudio`, `NaturalLanguage`,
//! `Metal` / `MetalFX`, and `WebKit` Route-C deterministic offscreen HTML component renderer).

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::ptr;

unsafe extern "C" {
    fn viva_apple_free_buffer(ptr: *mut u8, len: usize);
    fn viva_apple_coreai_status_json(out_ptr: *mut *mut u8, out_len: *mut usize) -> i32;
    fn viva_apple_coreai_inspect_asset_json(
        path_ptr: *const u8,
        path_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_foundation_model_prompt_json(
        inst_ptr: *const u8,
        inst_len: usize,
        prompt_ptr: *const u8,
        prompt_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_vision_foreground_mask_png(
        img_ptr: *const u8,
        img_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_vision_person_mask_png(
        img_ptr: *const u8,
        img_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_vision_ocr_json(
        path_ptr: *const u8,
        path_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_vision_faces_json(
        path_ptr: *const u8,
        path_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_vision_feature_print_json(
        path_ptr: *const u8,
        path_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_sound_classify_json(
        path_ptr: *const u8,
        path_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_tts_synthesize_wav(
        text_ptr: *const u8,
        text_len: usize,
        lang_ptr: *const u8,
        lang_len: usize,
        out_path_ptr: *const u8,
        out_path_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_nl_sentence_embedding_json(
        text_ptr: *const u8,
        text_len: usize,
        lang_ptr: *const u8,
        lang_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_webkit_render_rgba(
        html_ptr: *const u8,
        html_len: usize,
        props_ptr: *const u8,
        props_len: usize,
        time_sec: f64,
        width: i32,
        height: i32,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
}

fn call_ffi<F: FnOnce(*mut *mut u8, *mut usize) -> i32>(f: F) -> (Vec<u8>, i32) {
    let mut ptr: *mut u8 = ptr::null_mut();
    let mut len: usize = 0;
    let code = f(&mut ptr, &mut len);
    if ptr.is_null() || len == 0 {
        return (Vec::new(), code);
    }
    let vec = unsafe { std::slice::from_raw_parts(ptr, len).to_vec() };
    unsafe { viva_apple_free_buffer(ptr, len) };
    (vec, code)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoreAiHardwareStatus {
    pub platform: String,
    pub sdk: String,
    pub metal_device: String,
    pub unified_memory: bool,
    pub recommended_max_working_set_bytes: u64,
    pub coreai_compute_stream_ready: bool,
    pub coreai_model_cache_ready: bool,
    pub foundation_models_on_device_available: bool,
    pub private_cloud_compute_available: bool,
    pub media_intelligence_available: bool,
    pub speech_analyzer_on_device: bool,
    pub vision_neural_engine_ready: bool,
    pub sound_analysis_ready: bool,
    pub metalfx_spatial_scaler_supported: bool,
    pub webkit_route_c_ready: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoreAiFunctionInfo {
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub states: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoreAiAssetInspection {
    pub path: String,
    #[serde(default)]
    pub valid_coreai_asset: bool,
    #[serde(default)]
    pub specialized: bool,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub functions: Vec<CoreAiFunctionInfo>,
    #[serde(default)]
    pub specialization_note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoundationModelReply {
    pub available: bool,
    pub engine: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionOcrObservation {
    pub text: String,
    pub confidence: f32,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionFaceObservation {
    pub confidence: f32,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub roll: f64,
    pub yaw: f64,
    pub landmark_points: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoundClassificationTag {
    pub identifier: String,
    pub confidence: f64,
    pub start: f64,
    pub duration: f64,
}

pub fn query_coreai_hardware_status() -> Result<CoreAiHardwareStatus> {
    let (bytes, _) = call_ffi(|p, l| unsafe { viva_apple_coreai_status_json(p, l) });
    Ok(serde_json::from_slice(&bytes)?)
}

pub fn inspect_and_specialize_coreai_asset(path: &Path) -> Result<CoreAiAssetInspection> {
    let s = path.to_string_lossy();
    let (bytes, _) =
        call_ffi(|p, l| unsafe { viva_apple_coreai_inspect_asset_json(s.as_ptr(), s.len(), p, l) });
    Ok(serde_json::from_slice(&bytes)?)
}

pub fn foundation_model_respond(instructions: &str, prompt: &str) -> Result<FoundationModelReply> {
    let (bytes, _) = call_ffi(|p, l| unsafe {
        viva_apple_foundation_model_prompt_json(
            instructions.as_ptr(),
            instructions.len(),
            prompt.as_ptr(),
            prompt.len(),
            p,
            l,
        )
    });
    Ok(serde_json::from_slice(&bytes)?)
}

pub fn vision_foreground_subject_mask_png(image_bytes: &[u8]) -> Result<Vec<u8>> {
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_vision_foreground_mask_png(image_bytes.as_ptr(), image_bytes.len(), p, l)
    });
    if code < 0 {
        bail!(
            "Vision foreground mask error ({code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    Ok(bytes)
}

pub fn vision_person_segmentation_png(image_bytes: &[u8]) -> Result<Vec<u8>> {
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_vision_person_mask_png(image_bytes.as_ptr(), image_bytes.len(), p, l)
    });
    if code < 0 {
        bail!(
            "Vision person segmentation error ({code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    Ok(bytes)
}

pub fn vision_recognize_text(image_path: &Path) -> Result<Vec<VisionOcrObservation>> {
    #[derive(Deserialize)]
    struct Wrap {
        #[serde(default)]
        items: Vec<VisionOcrObservation>,
        error: Option<String>,
    }
    let s = image_path.to_string_lossy();
    let (bytes, code) =
        call_ffi(|p, l| unsafe { viva_apple_vision_ocr_json(s.as_ptr(), s.len(), p, l) });
    let w: Wrap = serde_json::from_slice(&bytes)?;
    if code < 0 {
        bail!("Vision OCR failed: {}", w.error.unwrap_or_default());
    }
    Ok(w.items)
}

pub fn vision_detect_faces(image_path: &Path) -> Result<Vec<VisionFaceObservation>> {
    #[derive(Deserialize)]
    struct Wrap {
        #[serde(default)]
        faces: Vec<VisionFaceObservation>,
        error: Option<String>,
    }
    let s = image_path.to_string_lossy();
    let (bytes, code) =
        call_ffi(|p, l| unsafe { viva_apple_vision_faces_json(s.as_ptr(), s.len(), p, l) });
    let w: Wrap = serde_json::from_slice(&bytes)?;
    if code < 0 {
        bail!(
            "Vision face detection failed: {}",
            w.error.unwrap_or_default()
        );
    }
    Ok(w.faces)
}

pub fn vision_image_feature_print(image_path: &Path) -> Result<Vec<f32>> {
    #[derive(Deserialize)]
    struct Wrap {
        #[serde(default)]
        vector: Vec<f32>,
        error: Option<String>,
    }
    let s = image_path.to_string_lossy();
    let (bytes, code) =
        call_ffi(|p, l| unsafe { viva_apple_vision_feature_print_json(s.as_ptr(), s.len(), p, l) });
    let w: Wrap = serde_json::from_slice(&bytes)?;
    if code < 0 {
        bail!(
            "Vision feature print failed: {}",
            w.error.unwrap_or_default()
        );
    }
    Ok(w.vector)
}

pub fn sound_classify_audio(audio_path: &Path) -> Result<Vec<SoundClassificationTag>> {
    #[derive(Deserialize)]
    struct Wrap {
        #[serde(default)]
        tags: Vec<SoundClassificationTag>,
        error: Option<String>,
    }
    let s = audio_path.to_string_lossy();
    let (bytes, code) =
        call_ffi(|p, l| unsafe { viva_apple_sound_classify_json(s.as_ptr(), s.len(), p, l) });
    let w: Wrap = serde_json::from_slice(&bytes)?;
    if code < 0 {
        bail!("SoundAnalysis failed: {}", w.error.unwrap_or_default());
    }
    Ok(w.tags)
}

pub fn tts_synthesize_to_wav(text: &str, language: &str, output_wav: &Path) -> Result<u64> {
    #[derive(Deserialize)]
    struct Wrap {
        ok: bool,
        #[serde(default)]
        frames_written: u64,
        error: Option<String>,
    }
    let out = output_wav.to_string_lossy();
    let (bytes, _) = call_ffi(|p, l| unsafe {
        viva_apple_tts_synthesize_wav(
            text.as_ptr(),
            text.len(),
            language.as_ptr(),
            language.len(),
            out.as_ptr(),
            out.len(),
            p,
            l,
        )
    });
    let w: Wrap = serde_json::from_slice(&bytes)?;
    if !w.ok {
        bail!(
            "AVSpeechSynthesizer failed: {}",
            w.error.unwrap_or_default()
        );
    }
    Ok(w.frames_written)
}

pub fn nl_sentence_embedding(text: &str, language: &str) -> Result<Vec<f64>> {
    #[derive(Deserialize)]
    struct Wrap {
        #[serde(default)]
        vector: Vec<f64>,
    }
    let (bytes, _) = call_ffi(|p, l| unsafe {
        viva_apple_nl_sentence_embedding_json(
            text.as_ptr(),
            text.len(),
            language.as_ptr(),
            language.len(),
            p,
            l,
        )
    });
    let w: Wrap = serde_json::from_slice(&bytes)?;
    Ok(w.vector)
}

/// Route-C: Renders an HTML/CSS/Canvas motion-graphics component at deterministic timestamp `time_sec`
/// using macOS's system `WKWebView` (zero Electron, zero bundled Chromium), returning raw RGBA8 pixels.
pub fn webkit_render_html_component_rgba(
    html: &str,
    props_json: &str,
    time_sec: f64,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_webkit_render_rgba(
            html.as_ptr(),
            html.len(),
            props_json.as_ptr(),
            props_json.len(),
            time_sec,
            width as i32,
            height as i32,
            p,
            l,
        )
    });
    if code != 0 || bytes.len() != (width as usize * height as usize * 4) {
        bail!(
            "WKWebView Route-C offscreen capture failed (code {code}, len {})",
            bytes.len()
        );
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coreai_hardware_probe_runs_on_apple_silicon() {
        let status = query_coreai_hardware_status().expect("CoreAI probe failed");
        println!("Apple Silicon CoreAI Status: {status:#?}");
        assert_eq!(status.platform, "macos-arm64");
        assert!(
            status.coreai_compute_stream_ready,
            "CoreAI ComputeStream must be ready"
        );
        assert!(
            !status.metal_device.is_empty(),
            "Metal device name must not be empty"
        );
    }
}
