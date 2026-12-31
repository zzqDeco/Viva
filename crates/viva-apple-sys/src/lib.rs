//! Safe Rust bindings to Viva's macOS 27 Apple Silicon Swift bridge (`CoreAI`, `FoundationModels`,
//! `MediaIntelligence`, `Vision`, `Speech`, `SoundAnalysis`, `AVFAudio`, `NaturalLanguage`,
//! `Metal` / `MetalFX`, and `WebKit` Route-C deterministic offscreen HTML component renderer).

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::ptr;

unsafe extern "C" {
    fn viva_apple_free_buffer(ptr: *mut u8, len: usize);
    fn viva_apple_system_accent_rgba(
        out_r: *mut f32,
        out_g: *mut f32,
        out_b: *mut f32,
        out_a: *mut f32,
    ) -> i32;
    fn viva_apple_reduce_motion_enabled() -> i32;
    fn viva_apple_preferred_languages_json(out_ptr: *mut *mut u8, out_len: *mut usize) -> i32;
    fn viva_apple_set_app_appearance(mode: i32);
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
    fn viva_apple_vision_ocr_ext_json(
        path_ptr: *const u8,
        path_len: usize,
        langs_ptr: *const u8,
        langs_len: usize,
        fast_mode: i32,
        language_correction: i32,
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
    fn viva_apple_webkit_render_rgba_ext(
        html_ptr: *const u8,
        html_len: usize,
        props_ptr: *const u8,
        props_len: usize,
        base_dir_ptr: *const u8,
        base_dir_len: usize,
        time_sec: f64,
        width: i32,
        height: i32,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_probe_media_json(
        path_ptr: *const u8,
        path_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_decode_video_frame_rgba_cb(
        path_ptr: *const u8,
        path_len: usize,
        time_sec: f64,
        max_width: i32,
        max_height: i32,
        out_width: *mut u32,
        out_height: *mut u32,
        out_actual_time: *mut f64,
        cb_ctx: *mut std::ffi::c_void,
        on_bytes: extern "C" fn(*mut std::ffi::c_void, *const u8, usize),
    ) -> i32;
    fn viva_apple_read_raw_video_frame_bgra_attachment(
        path_ptr: *const u8,
        path_len: usize,
        time_sec: f64,
        out_width: *mut u32,
        out_height: *mut u32,
        out_is_premultiplied: *mut i32,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_audio_waveform_loudness_json(
        path_ptr: *const u8,
        path_len: usize,
        bucket_count: i32,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_metalfx_upscale_rgba(
        rgba_ptr: *const u8,
        rgba_len: usize,
        src_w: i32,
        src_h: i32,
        dst_w: i32,
        dst_h: i32,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_speech_transcribe_json(
        path_ptr: *const u8,
        path_len: usize,
        lang_ptr: *const u8,
        lang_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_vad_spans_json(
        path_ptr: *const u8,
        path_len: usize,
        threshold_db: f64,
        min_silence_sec: f64,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_extract_audio_wav_json(
        in_path_ptr: *const u8,
        in_path_len: usize,
        out_path_ptr: *const u8,
        out_path_len: usize,
        target_sample_rate: f64,
        max_channels: i32,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_metal_compute_rgba(
        msl_ptr: *const u8,
        msl_len: usize,
        entry_ptr: *const u8,
        entry_len: usize,
        in_rgba_ptr: *const u8,
        in_rgba_len: usize,
        width: i32,
        height: i32,
        uniform_ptr: *const u8,
        uniform_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_metal_transition_rgba(
        msl_ptr: *const u8,
        msl_len: usize,
        entry_ptr: *const u8,
        entry_len: usize,
        rgba_a_ptr: *const u8,
        rgba_a_len: usize,
        rgba_b_ptr: *const u8,
        rgba_b_len: usize,
        width: i32,
        height: i32,
        uniform_ptr: *const u8,
        uniform_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_metal_compute_chain_rgba(
        in_rgba_ptr: *const u8,
        in_rgba_len: usize,
        width: i32,
        height: i32,
        pass_count: usize,
        msl_ptrs: *const *const u8,
        msl_lens: *const usize,
        entry_ptrs: *const *const u8,
        entry_lens: *const usize,
        uniform_ptrs: *const *const u8,
        uniform_lens: *const usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_audio_player_play_json(
        path_ptr: *const u8,
        path_len: usize,
        start_sec: f64,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_audio_player_stop_json(out_ptr: *mut *mut u8, out_len: *mut usize) -> i32;
    fn viva_apple_audio_player_status_json(out_ptr: *mut *mut u8, out_len: *mut usize) -> i32;
    fn viva_apple_coretext_caption_rgba(
        text_ptr: *const u8,
        text_len: usize,
        width: i32,
        height: i32,
        center_x: f32,
        center_y: f32,
        font_px: f32,
        fg_r: u8,
        fg_g: u8,
        fg_b: u8,
        fg_a: u8,
        bg_r: u8,
        bg_g: u8,
        bg_b: u8,
        bg_a: u8,
        has_bg: i32,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_coretext_caption_ex_rgba(
        text_ptr: *const u8,
        text_len: usize,
        width: i32,
        height: i32,
        center_x: f32,
        center_y: f32,
        base_font_px: f32,
        geom_scale: f32,
        fg_r: u8,
        fg_g: u8,
        fg_b: u8,
        fg_a: u8,
        hl_r: u8,
        hl_g: u8,
        hl_b: u8,
        hl_a: u8,
        has_hl: i32,
        hl_progress: f32,
        bg_r: u8,
        bg_g: u8,
        bg_b: u8,
        bg_a: u8,
        has_bg: i32,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_asset_writer_begin(
        out_path_ptr: *const u8,
        out_path_len: usize,
        codec_id: i32,
        width: i32,
        height: i32,
        fps: i32,
        has_audio: i32,
        out_session_id: *mut u64,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_asset_writer_append_frame_rgba(
        session_id: u64,
        rgba_ptr: *const u8,
        rgba_len: usize,
        frame_index: i64,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_asset_writer_append_audio_f32(
        session_id: u64,
        pcm_ptr: *const f32,
        float_count: usize,
        start_sample_frame: i64,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_asset_writer_finish(
        session_id: u64,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_asset_writer_cancel(session_id: u64) -> i32;
    fn viva_apple_decode_audio_pcm_f32(
        path_ptr: *const u8,
        path_len: usize,
        target_sample_rate: u32,
        channels: u32,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_trim_media_lossless_json(
        in_path_ptr: *const u8,
        in_path_len: usize,
        out_path_ptr: *const u8,
        out_path_len: usize,
        start_sec: f64,
        end_sec: f64,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    #[cfg(test)]
    fn viva_apple_write_test_mp4_json(
        out_path_ptr: *const u8,
        out_path_len: usize,
        width: i32,
        height: i32,
        fps: i32,
        frame_count: i32,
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
    let (bytes, code) = call_ffi(|p, l| unsafe { viva_apple_coreai_status_json(p, l) });
    if code != 0 {
        bail!(
            "CoreAI hardware status query failed (code {code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    Ok(serde_json::from_slice(&bytes)?)
}

pub fn inspect_and_specialize_coreai_asset(path: &Path) -> Result<CoreAiAssetInspection> {
    let s = path.to_string_lossy();
    let (bytes, code) =
        call_ffi(|p, l| unsafe { viva_apple_coreai_inspect_asset_json(s.as_ptr(), s.len(), p, l) });
    if code < 0 {
        bail!(
            "CoreAI asset inspection failed (code {code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    Ok(serde_json::from_slice(&bytes)?)
}

pub fn foundation_model_respond(instructions: &str, prompt: &str) -> Result<FoundationModelReply> {
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_foundation_model_prompt_json(
            instructions.as_ptr(),
            instructions.len(),
            prompt.as_ptr(),
            prompt.len(),
            p,
            l,
        )
    });
    if code < 0 {
        bail!(
            "FoundationModels prompt failed (code {code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    Ok(serde_json::from_slice(&bytes)?)
}

pub fn vision_foreground_subject_mask_png(image_bytes: &[u8]) -> Result<Vec<u8>> {
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_vision_foreground_mask_png(image_bytes.as_ptr(), image_bytes.len(), p, l)
    });
    if code != 0 || bytes.is_empty() {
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
    if code != 0 || bytes.is_empty() {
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
    if code != 0 || w.error.is_some() {
        bail!(
            "Vision OCR failed (code {code}): {}",
            w.error.unwrap_or_default()
        );
    }
    Ok(w.items)
}

/// Extended Apple Vision text recognition allowing callers to customize target BCP-47 `languages`,
/// select `.fast` (`fast_mode = true`, ~25 ms) vs `.accurate`, and toggle dictionary
/// `language_correction`.
pub fn vision_recognize_text_ext(
    image_path: &Path,
    languages: &[&str],
    fast_mode: bool,
    language_correction: bool,
) -> Result<Vec<VisionOcrObservation>> {
    #[derive(Deserialize)]
    struct Wrap {
        #[serde(default)]
        items: Vec<VisionOcrObservation>,
        error: Option<String>,
    }
    let s = image_path.to_string_lossy();
    let langs = languages
        .iter()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(",");
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_vision_ocr_ext_json(
            s.as_ptr(),
            s.len(),
            langs.as_ptr(),
            langs.len(),
            i32::from(fast_mode),
            i32::from(language_correction),
            p,
            l,
        )
    });
    let w: Wrap = serde_json::from_slice(&bytes)?;
    if code != 0 || w.error.is_some() {
        bail!(
            "Vision OCR ext failed (code {code}): {}",
            w.error.unwrap_or_default()
        );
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
    if code != 0 || w.error.is_some() {
        bail!(
            "Vision face detection failed (code {code}): {}",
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
    if code != 0 || w.error.is_some() || w.vector.is_empty() {
        bail!(
            "Vision feature print failed (code {code}): {}",
            w.error
                .unwrap_or_else(|| "empty_feature_print_vector".to_string())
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
    if code != 0 || w.error.is_some() {
        bail!(
            "SoundAnalysis failed (code {code}): {}",
            w.error.unwrap_or_default()
        );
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
    let (bytes, code) = call_ffi(|p, l| unsafe {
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
    if code != 0 || !w.ok {
        bail!(
            "AVSpeechSynthesizer failed (code {code}): {}",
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
        error: Option<String>,
    }
    let (bytes, code) = call_ffi(|p, l| unsafe {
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
    if code != 0 || w.vector.is_empty() {
        bail!(
            "NLEmbedding sentence embedding failed (code {code}): {}",
            w.error
                .unwrap_or_else(|| "empty_embedding_vector".to_string())
        );
    }
    Ok(w.vector)
}

/// Route-C: Renders an HTML/CSS/Canvas motion-graphics component at deterministic timestamp `time_sec`
/// using macOS's system `WKWebView` (zero Electron, zero bundled Chromium), returning straight RGBA8 pixels.
pub fn webkit_render_html_component_rgba(
    html: &str,
    props_json: &str,
    time_sec: f64,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    webkit_render_html_component_rgba_with_base_dir(html, props_json, time_sec, width, height, None)
}

/// Route-C extended variant accepting an optional local `base_dir` (passed as `baseURL` to
/// `WKWebView.loadHTMLString(_:baseURL:)`), reusing a bounded main-thread `WKWebView` pool and
/// returning straight RGBA8 pixels. Returns a clean error immediately instead of deadlocking when
/// invoked off the main thread in a headless process without an active `NSApplication` RunLoop.
pub fn webkit_render_html_component_rgba_with_base_dir(
    html: &str,
    props_json: &str,
    time_sec: f64,
    width: u32,
    height: u32,
    base_dir: Option<&Path>,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        bail!("Invalid WKWebView render dimensions: {width}x{height}");
    }
    let base_str = base_dir.map(|p| p.to_string_lossy()).unwrap_or_default();
    let (bytes, code) = call_ffi(|p, l| unsafe {
        if base_dir.is_none() {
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
        } else {
            viva_apple_webkit_render_rgba_ext(
                html.as_ptr(),
                html.len(),
                props_json.as_ptr(),
                props_json.len(),
                base_str.as_ptr(),
                base_str.len(),
                time_sec,
                width as i32,
                height as i32,
                p,
                l,
            )
        }
    });
    let expected = width as usize * height as usize * 4;
    if code != 0 {
        bail!(
            "WKWebView Route-C offscreen capture failed (code {code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    if bytes.len() != expected {
        bail!(
            "WKWebView Route-C offscreen capture size mismatch (expected {expected}, got {})",
            bytes.len()
        );
    }
    Ok(bytes)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaProbeInfo {
    pub duration_sec: f64,
    pub width: u32,
    pub height: u32,
    pub nominal_fps: f64,
    pub has_video: bool,
    pub has_audio: bool,
    pub audio_sample_rate: f64,
    pub audio_channels: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodedVideoFrame {
    pub width: u32,
    pub height: u32,
    pub actual_time_sec: f64,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioTimeSpan {
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration_sec: f64,
    pub avg_db: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioWaveformBucket {
    pub start_sec: f64,
    pub end_sec: f64,
    pub peak: f32,
    pub rms: f32,
    pub peak_norm: f32,
    pub rms_norm: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioWaveformLoudness {
    pub duration_sec: f64,
    pub sample_rate: f64,
    pub channels: u32,
    pub rms_dbfs: f64,
    pub true_peak_dbfs: f64,
    pub integrated_lufs: f64,
    #[serde(default)]
    pub buckets: Vec<AudioWaveformBucket>,
    #[serde(default)]
    pub silence_spans: Vec<AudioTimeSpan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetalFxUpscaleBackend {
    MetalFxSpatialScaler,
    CoreImageLanczos,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetalFxUpscaleResult {
    pub width: u32,
    pub height: u32,
    pub backend: MetalFxUpscaleBackend,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechWordSegment {
    pub word_id: String,
    pub text: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechTranscriptionResult {
    pub available: bool,
    pub authorized: bool,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub locale: Option<String>,
    #[serde(default)]
    pub full_text: Option<String>,
    #[serde(default)]
    pub segments: Vec<SpeechWordSegment>,
    #[serde(default)]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedAudioWavInfo {
    pub output_wav: String,
    pub sample_rate: f64,
    pub channels: u32,
    pub duration_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioPlayerStatus {
    #[serde(default)]
    pub ok: bool,
    pub is_playing: bool,
    #[serde(default)]
    pub current_time_sec: f64,
    #[serde(default)]
    pub duration_sec: f64,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceActivitySpan {
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration_sec: f64,
    pub avg_db: f64,
    pub peak_db: f64,
    pub avg_zcr: f64,
}

/// Probes video and audio track metadata from a local media file using macOS `AVURLAsset`.
pub fn probe_media_file(path: &Path) -> Result<MediaProbeInfo> {
    #[derive(Deserialize)]
    struct ErrorWrap {
        error: Option<String>,
    }
    let s = path.to_string_lossy();
    let (bytes, code) =
        call_ffi(|p, l| unsafe { viva_apple_probe_media_json(s.as_ptr(), s.len(), p, l) });
    if code != 0 {
        let msg = serde_json::from_slice::<ErrorWrap>(&bytes)
            .ok()
            .and_then(|w| w.error)
            .unwrap_or_else(|| String::from_utf8_lossy(&bytes).into_owned());
        bail!("AVURLAsset media probe failed (code {code}): {msg}");
    }
    Ok(serde_json::from_slice(&bytes)?)
}

/// Decodes an exact video frame at `time_sec` from a local `.mp4` / `.mov` / `.m4v` file into
/// raw RGBA8 pixels using hardware-accelerated `AVAssetImageGenerator` and `CGContext`.
///
/// Passing `max_width == 0 && max_height == 0` decodes at the track's native display resolution;
/// otherwise `AVAssetImageGenerator.maximumSize` bounds the output while preserving aspect ratio.
pub fn decode_video_frame_rgba(
    video_path: &Path,
    time_sec: f64,
    max_width: u32,
    max_height: u32,
) -> Result<DecodedVideoFrame> {
    extern "C" fn copy_bytes_to_vec(ctx: *mut std::ffi::c_void, data: *const u8, len: usize) {
        if ctx.is_null() || data.is_null() || len == 0 {
            return;
        }
        let out = unsafe { &mut *ctx.cast::<Vec<u8>>() };
        out.clear();
        out.reserve_exact(len);
        unsafe {
            ptr::copy_nonoverlapping(data, out.as_mut_ptr(), len);
            out.set_len(len);
        }
    }

    let s = video_path.to_string_lossy();
    let mut out_w: u32 = 0;
    let mut out_h: u32 = 0;
    let mut actual_time: f64 = 0.0;
    let mut bytes: Vec<u8> = Vec::new();
    let code = unsafe {
        viva_apple_decode_video_frame_rgba_cb(
            s.as_ptr(),
            s.len(),
            time_sec,
            max_width as i32,
            max_height as i32,
            &mut out_w,
            &mut out_h,
            &mut actual_time,
            (&raw mut bytes).cast::<std::ffi::c_void>(),
            copy_bytes_to_vec,
        )
    };
    if code != 0 {
        bail!(
            "AVAssetImageGenerator frame decode failed (code {code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    let expected = out_w as usize * out_h as usize * 4;
    if out_w == 0 || out_h == 0 || bytes.len() != expected {
        bail!(
            "AVAssetImageGenerator frame decode size mismatch: {}x{} expected {expected} bytes, got {}",
            out_w,
            out_h,
            bytes.len()
        );
    }
    Ok(DecodedVideoFrame {
        width: out_w,
        height: out_h,
        actual_time_sec: actual_time,
        rgba: bytes,
    })
}

/// Reads a single raw decoded frame at `time_sec` via `AVAssetReader` + `AVAssetReaderTrackOutput`
/// (`kCVPixelFormatType_32BGRA`), returning `(width, height, is_premultiplied_attachment, raw_rgba)`
/// **without** un-premultiplying RGB channels so callers and tests can inspect exact encoded RGB
/// values and `kCVImageBufferAlphaChannelModeKey` attachments inside ProRes 4444 `.mov` files.
pub fn read_raw_video_frame_bgra_attachment(
    video_path: &Path,
    time_sec: f64,
) -> Result<(u32, u32, bool, Vec<u8>)> {
    let s = video_path.to_string_lossy();
    let mut out_w: u32 = 0;
    let mut out_h: u32 = 0;
    let mut out_is_premul: i32 = 0;
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_read_raw_video_frame_bgra_attachment(
            s.as_ptr(),
            s.len(),
            time_sec,
            &mut out_w,
            &mut out_h,
            &mut out_is_premul,
            p,
            l,
        )
    });
    if code != 0 {
        bail!(
            "AVAssetReader raw BGRA frame attachment read failed (code {code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    let expected = out_w as usize * out_h as usize * 4;
    if out_w == 0 || out_h == 0 || bytes.len() != expected {
        bail!(
            "AVAssetReader raw BGRA frame size mismatch: {}x{} expected {expected} bytes, got {}",
            out_w,
            out_h,
            bytes.len()
        );
    }
    Ok((out_w, out_h, out_is_premul != 0, bytes))
}

/// Decodes audio via `AVAssetReader` to 32-bit float PCM and uses `Accelerate` (`vDSP`) to compute
/// peak/RMS waveform buckets, overall RMS dBFS, 4x oversampled True Peak dBFS, ITU-R BS.1770
/// K-weighted integrated LUFS, and silence spans.
pub fn extract_audio_waveform_and_loudness(
    path: &Path,
    bucket_count: usize,
) -> Result<AudioWaveformLoudness> {
    #[derive(Deserialize)]
    struct ErrorWrap {
        error: Option<String>,
    }
    let s = path.to_string_lossy();
    let buckets_i32 = bucket_count.clamp(1, 16_384) as i32;
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_audio_waveform_loudness_json(s.as_ptr(), s.len(), buckets_i32, p, l)
    });
    if code != 0 {
        let msg = serde_json::from_slice::<ErrorWrap>(&bytes)
            .ok()
            .and_then(|w| w.error)
            .unwrap_or_else(|| String::from_utf8_lossy(&bytes).into_owned());
        bail!("Audio waveform/loudness extraction failed (code {code}): {msg}");
    }
    Ok(serde_json::from_slice(&bytes)?)
}

/// Upscales (or resamples) an RGBA8 image buffer `(src_w, src_h) -> (dst_w, dst_h)` on Apple GPU,
/// using `MetalFX` (`MTLFXSpatialScaler`) when supported and within MetalFX scale/aspect bounds,
/// and automatically falling back to `CoreImage` `CILanczosScaleTransform` on `CIContext(mtlDevice:)`.
pub fn metalfx_upscale_rgba_with_info(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<MetalFxUpscaleResult> {
    let expected_in = src_w as usize * src_h as usize * 4;
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        bail!("Invalid MetalFX upscale dimensions: {src_w}x{src_h} -> {dst_w}x{dst_h}");
    }
    if rgba.len() != expected_in {
        bail!(
            "Invalid RGBA input length: expected {expected_in} bytes for {src_w}x{src_h}, got {}",
            rgba.len()
        );
    }
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_metalfx_upscale_rgba(
            rgba.as_ptr(),
            rgba.len(),
            src_w as i32,
            src_h as i32,
            dst_w as i32,
            dst_h as i32,
            p,
            l,
        )
    });
    if code < 0 {
        bail!(
            "MetalFX/CoreImage upscale failed (code {code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    let expected_out = dst_w as usize * dst_h as usize * 4;
    if bytes.len() != expected_out {
        bail!(
            "MetalFX/CoreImage upscale output size mismatch: expected {expected_out}, got {}",
            bytes.len()
        );
    }
    let backend = if code == 0 {
        MetalFxUpscaleBackend::MetalFxSpatialScaler
    } else {
        MetalFxUpscaleBackend::CoreImageLanczos
    };
    Ok(MetalFxUpscaleResult {
        width: dst_w,
        height: dst_h,
        backend,
        rgba: bytes,
    })
}

/// Upscales an RGBA8 image buffer `(src_w, src_h) -> (dst_w, dst_h)` via `MetalFX` Spatial Scaler
/// with automatic `CoreImage` `CILanczosScaleTransform` GPU fallback.
pub fn metalfx_upscale_rgba(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>> {
    Ok(metalfx_upscale_rgba_with_info(rgba, src_w, src_h, dst_w, dst_h)?.rgba)
}

/// Transcribes an audio file with word-level timestamps using macOS `SFSpeechRecognizer` and
/// `SFSpeechURLRecognitionRequest`. Degrades gracefully without crashing when running in headless
/// or unauthorized environments (returning `{ available, authorized, segments, reason }`).
pub fn speech_transcribe_audio_file(
    audio_path: &Path,
    language: &str,
) -> Result<SpeechTranscriptionResult> {
    let s = audio_path.to_string_lossy();
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_speech_transcribe_json(
            s.as_ptr(),
            s.len(),
            language.as_ptr(),
            language.len(),
            p,
            l,
        )
    });
    if code != 0 {
        bail!(
            "Speech transcription FFI failed (code {code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    Ok(serde_json::from_slice(&bytes)?)
}

/// Detects voice-activity spans 100% offline with zero TCC prompts using `AVAssetReader` +
/// `Accelerate` (`vDSP`) short-time RMS energy and zero-crossing rate (`vDSP_nzcros`).
pub fn detect_voice_activity_spans(
    path: &Path,
    threshold_db: f64,
    min_silence_sec: f64,
) -> Result<Vec<VoiceActivitySpan>> {
    #[derive(Deserialize)]
    struct Wrap {
        #[serde(default)]
        spans: Vec<VoiceActivitySpan>,
        error: Option<String>,
    }
    let s = path.to_string_lossy();
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_vad_spans_json(s.as_ptr(), s.len(), threshold_db, min_silence_sec, p, l)
    });
    let w: Wrap = serde_json::from_slice(&bytes)?;
    if code != 0 || w.error.is_some() {
        bail!(
            "Accelerate VAD failed (code {code}): {}",
            w.error.unwrap_or_default()
        );
    }
    Ok(w.spans)
}

/// Extracts and resamples the audio track from any local video or audio container (`.mp4`, `.mov`,
/// `.m4a`, `.mp3`, `.aiff`, `.wav`) into a standard 16-bit PCM `.wav` file using macOS `AVAssetReader`.
pub fn extract_audio_to_wav(
    input_media_path: &Path,
    output_wav_path: &Path,
    target_sample_rate: f64,
    max_channels: u32,
) -> Result<ExtractedAudioWavInfo> {
    #[derive(Deserialize)]
    struct Wrap {
        ok: bool,
        #[serde(default)]
        output_wav: String,
        #[serde(default)]
        sample_rate: f64,
        #[serde(default)]
        channels: u32,
        #[serde(default)]
        duration_sec: f64,
        error: Option<String>,
    }
    let inp = input_media_path.to_string_lossy();
    let out = output_wav_path.to_string_lossy();
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_extract_audio_wav_json(
            inp.as_ptr(),
            inp.len(),
            out.as_ptr(),
            out.len(),
            target_sample_rate,
            max_channels.clamp(1, 2) as i32,
            p,
            l,
        )
    });
    let w: Wrap = serde_json::from_slice(&bytes)?;
    if code != 0 || !w.ok {
        bail!(
            "AVAssetReader audio extraction failed: {}",
            w.error.unwrap_or_default()
        );
    }
    Ok(ExtractedAudioWavInfo {
        output_wav: w.output_wav,
        sample_rate: w.sample_rate,
        channels: w.channels,
        duration_sec: w.duration_sec,
    })
}

/// Compiles (with cached `MTLComputePipelineState`) and executes a single-input RGBA8 Metal
/// compute shader (`[[texture(0)]]` in -> `[[texture(1)]]` out, `[[buffer(0)]]` uniform bytes)
/// directly on the Apple Silicon GPU.
pub fn metal_dispatch_rgba_kernel(
    msl_source: &str,
    entry_point: &str,
    in_rgba: &[u8],
    width: u32,
    height: u32,
    uniform_bytes: &[u8],
) -> Result<Vec<u8>> {
    let expected = width as usize * height as usize * 4;
    if width == 0 || height == 0 || in_rgba.len() != expected {
        bail!(
            "Invalid RGBA buffer for Metal kernel '{entry_point}': {}x{} expected {expected} bytes, got {}",
            width,
            height,
            in_rgba.len()
        );
    }
    let u_ptr = if uniform_bytes.is_empty() {
        ptr::null()
    } else {
        uniform_bytes.as_ptr()
    };
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_metal_compute_rgba(
            msl_source.as_ptr(),
            msl_source.len(),
            entry_point.as_ptr(),
            entry_point.len(),
            in_rgba.as_ptr(),
            in_rgba.len(),
            width as i32,
            height as i32,
            u_ptr,
            uniform_bytes.len(),
            p,
            l,
        )
    });
    if code != 0 || bytes.len() != expected {
        bail!(
            "Metal compute kernel '{entry_point}' failed (code {code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    Ok(bytes)
}

/// Compiles (with cached `MTLComputePipelineState`) and executes a two-input RGBA8 Metal transition
/// compute shader (`[[texture(0)]]` A, `[[texture(1)]]` B -> `[[texture(2)]]` out, `[[buffer(0)]]`).
pub fn metal_dispatch_rgba_transition_kernel(
    msl_source: &str,
    entry_point: &str,
    rgba_a: &[u8],
    rgba_b: &[u8],
    width: u32,
    height: u32,
    uniform_bytes: &[u8],
) -> Result<Vec<u8>> {
    let expected = width as usize * height as usize * 4;
    if width == 0 || height == 0 || rgba_a.len() != expected || rgba_b.len() != expected {
        bail!("Invalid transition RGBA buffers for Metal kernel '{entry_point}'");
    }
    let u_ptr = if uniform_bytes.is_empty() {
        ptr::null()
    } else {
        uniform_bytes.as_ptr()
    };
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_metal_transition_rgba(
            msl_source.as_ptr(),
            msl_source.len(),
            entry_point.as_ptr(),
            entry_point.len(),
            rgba_a.as_ptr(),
            rgba_a.len(),
            rgba_b.as_ptr(),
            rgba_b.len(),
            width as i32,
            height as i32,
            u_ptr,
            uniform_bytes.len(),
            p,
            l,
        )
    });
    if code != 0 || bytes.len() != expected {
        bail!(
            "Metal transition kernel '{entry_point}' failed (code {code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    Ok(bytes)
}

/// Descriptor for a single GPU compute shader pass within [`metal_dispatch_rgba_chain`].
#[derive(Debug, Clone, Copy)]
pub struct MetalPassSpec<'a> {
    pub msl_source: &'a str,
    pub entry_point: &'a str,
    pub uniform_bytes: &'a [u8],
}

/// Executes a multi-pass RGBA8 Metal compute shader chain inside **one** `MTLCommandBuffer`:
/// allocates two shared GPU textures (`texA`, `texB`), uploads `in_rgba` once, encodes all passes
/// sequentially ping-ponging `texA <-> texB`, commits/waits once, and reads back `out_rgba` once.
pub fn metal_dispatch_rgba_chain(
    in_rgba: &[u8],
    width: u32,
    height: u32,
    passes: &[MetalPassSpec<'_>],
) -> Result<Vec<u8>> {
    let expected = width as usize * height as usize * 4;
    if width == 0 || height == 0 || in_rgba.len() != expected {
        bail!(
            "Invalid RGBA buffer for Metal compute chain: {}x{} expected {expected} bytes, got {}",
            width,
            height,
            in_rgba.len()
        );
    }
    if passes.is_empty() {
        return Ok(in_rgba.to_vec());
    }

    let mut msl_ptrs = Vec::with_capacity(passes.len());
    let mut msl_lens = Vec::with_capacity(passes.len());
    let mut entry_ptrs = Vec::with_capacity(passes.len());
    let mut entry_lens = Vec::with_capacity(passes.len());
    let mut uniform_ptrs = Vec::with_capacity(passes.len());
    let mut uniform_lens = Vec::with_capacity(passes.len());

    for pass in passes {
        msl_ptrs.push(pass.msl_source.as_ptr());
        msl_lens.push(pass.msl_source.len());
        entry_ptrs.push(pass.entry_point.as_ptr());
        entry_lens.push(pass.entry_point.len());
        uniform_ptrs.push(if pass.uniform_bytes.is_empty() {
            ptr::null()
        } else {
            pass.uniform_bytes.as_ptr()
        });
        uniform_lens.push(pass.uniform_bytes.len());
    }

    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_metal_compute_chain_rgba(
            in_rgba.as_ptr(),
            in_rgba.len(),
            width as i32,
            height as i32,
            passes.len(),
            msl_ptrs.as_ptr(),
            msl_lens.as_ptr(),
            entry_ptrs.as_ptr(),
            entry_lens.as_ptr(),
            uniform_ptrs.as_ptr(),
            uniform_lens.as_ptr(),
            p,
            l,
        )
    });
    if code != 0 || bytes.len() != expected {
        bail!(
            "Metal compute chain ({} passes) failed (code {code}): {}",
            passes.len(),
            String::from_utf8_lossy(&bytes)
        );
    }
    Ok(bytes)
}

/// Starts non-blocking realtime playback of a mixed `.wav` file from `start_time_sec` using macOS
/// `AVAudioPlayer`. Degrades gracefully without panicking on headless hosts lacking audio devices.
pub fn audio_player_play_wav(wav_path: &Path, start_time_sec: f64) -> Result<AudioPlayerStatus> {
    let s = wav_path.to_string_lossy();
    let (bytes, _) = call_ffi(|p, l| unsafe {
        viva_apple_audio_player_play_json(s.as_ptr(), s.len(), start_time_sec, p, l)
    });
    Ok(serde_json::from_slice(&bytes)?)
}

/// Stops active `AVAudioPlayer` playback immediately.
pub fn audio_player_stop() -> Result<()> {
    let _ = call_ffi(|p, l| unsafe { viva_apple_audio_player_stop_json(p, l) });
    Ok(())
}

/// Queries current `AVAudioPlayer` realtime playback state and playhead position.
pub fn audio_player_status() -> Result<AudioPlayerStatus> {
    let (bytes, _) = call_ffi(|p, l| unsafe { viva_apple_audio_player_status_json(p, l) });
    Ok(serde_json::from_slice(&bytes)?)
}

/// Renders an ADR-095 multilingual (CJK / Latin / Emoji) caption layer onto a straight-RGBA8
/// transparent `width × height` buffer using macOS native `CoreText` (`PingFang SC` + system cascade).
#[allow(clippy::too_many_arguments)]
pub fn coretext_render_caption_rgba(
    text: &str,
    width: u32,
    height: u32,
    center_x: f32,
    center_y: f32,
    font_px: f32,
    fg_rgba: [u8; 4],
    bg_rgba: Option<[u8; 4]>,
) -> Result<Vec<u8>> {
    let expected = width as usize * height as usize * 4;
    if width == 0 || height == 0 {
        bail!("Invalid CoreText caption canvas dimensions {width}x{height}");
    }
    let (bg, has_bg) = match bg_rgba {
        Some(c) if c[3] > 0 => (c, 1_i32),
        _ => ([0, 0, 0, 0], 0_i32),
    };
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_coretext_caption_rgba(
            text.as_ptr(),
            text.len(),
            width as i32,
            height as i32,
            center_x,
            center_y,
            font_px,
            fg_rgba[0],
            fg_rgba[1],
            fg_rgba[2],
            fg_rgba[3],
            bg[0],
            bg[1],
            bg[2],
            bg[3],
            has_bg,
            p,
            l,
        )
    });
    if code != 0 || bytes.len() != expected {
        bail!(
            "CoreText caption render failed (code {code}, len {} vs {expected})",
            bytes.len()
        );
    }
    Ok(bytes)
}

/// Extended CoreText vector caption renderer with O(L) `CTTypesetterSuggestLineBreak` word-boundary
/// wrapping at `base_font_px`, geometric `Pop` scaling (`geom_scale`) around `(center_x, center_y)`
/// without mid-animation text re-wrapping, and smooth karaoke horizontal sweep highlighting
/// (`highlight_rgba`, `highlight_progress` in `0.0..=1.0`). Returns straight RGBA8 pixels.
#[allow(clippy::too_many_arguments)]
pub fn coretext_render_caption_ex_rgba(
    text: &str,
    width: u32,
    height: u32,
    center_x: f32,
    center_y: f32,
    base_font_px: f32,
    geom_scale: f32,
    fg_rgba: [u8; 4],
    highlight_rgba: Option<[u8; 4]>,
    highlight_progress: f32,
    bg_rgba: Option<[u8; 4]>,
) -> Result<Vec<u8>> {
    let expected = width as usize * height as usize * 4;
    if width == 0 || height == 0 {
        bail!("Invalid CoreText caption canvas dimensions {width}x{height}");
    }
    let (hl, has_hl) = match highlight_rgba {
        Some(c) if c[3] > 0 => (c, 1_i32),
        _ => ([0, 0, 0, 0], 0_i32),
    };
    let (bg, has_bg) = match bg_rgba {
        Some(c) if c[3] > 0 => (c, 1_i32),
        _ => ([0, 0, 0, 0], 0_i32),
    };
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_coretext_caption_ex_rgba(
            text.as_ptr(),
            text.len(),
            width as i32,
            height as i32,
            center_x,
            center_y,
            base_font_px,
            geom_scale,
            fg_rgba[0],
            fg_rgba[1],
            fg_rgba[2],
            fg_rgba[3],
            hl[0],
            hl[1],
            hl[2],
            hl[3],
            has_hl,
            highlight_progress,
            bg[0],
            bg[1],
            bg[2],
            bg[3],
            has_bg,
            p,
            l,
        )
    });
    if code != 0 || bytes.len() != expected {
        bail!(
            "CoreText extended caption render failed (code {code}, len {} vs {expected}): {}",
            bytes.len(),
            if code != 0 {
                String::from_utf8_lossy(&bytes)
            } else {
                std::borrow::Cow::Borrowed("")
            }
        );
    }
    Ok(bytes)
}

/// Hardware-accelerated native macOS `AVAssetWriter` video codecs (zero `ffmpeg`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NativeVideoCodec {
    H264,
    Hevc,
    ProRes422,
    /// Apple ProRes 4444 with premultiplied alpha: expects **straight** RGBA8 input, premultiplies
    /// RGB once in Swift, and tags `kCVImageBufferAlphaChannelMode_PremultipliedAlpha`.
    ProRes4444Alpha,
    /// Apple ProRes 4444 with straight alpha: expects **straight** RGBA8 input, writes straight
    /// un-premultiplied BGRA8 without multiplying by `a/255`, and tags
    /// `kCVImageBufferAlphaChannelMode_StraightAlpha`.
    ProRes4444StraightAlpha,
}

impl NativeVideoCodec {
    fn ffi_id(self) -> i32 {
        match self {
            Self::H264 => 0,
            Self::Hevc => 1,
            Self::ProRes422 => 2,
            Self::ProRes4444Alpha => 3,
            Self::ProRes4444StraightAlpha => 4,
        }
    }
}

struct AssetWriterSessionGuard {
    session_id: u64,
    finished: bool,
}

impl Drop for AssetWriterSessionGuard {
    fn drop(&mut self) {
        if !self.finished && self.session_id != 0 {
            unsafe {
                let _ = viva_apple_asset_writer_cancel(self.session_id);
            }
        }
    }
}

/// Encodes a video + optional 48 kHz stereo audio track directly via macOS native `AVAssetWriter`
/// and `VideoToolbox` (zero `ffmpeg`). Supports H.264 / HEVC (`.mp4` + 48 kHz stereo AAC) and
/// Apple ProRes 422 / ProRes 4444 Alpha (`.mov` + 48 kHz stereo 32-bit float Linear PCM).
///
/// `render_frame_rgba` receives each 0-based frame index and must return straight RGBA8 pixels
/// (`width * height * 4` bytes). `stereo_48k_interleaved` contains interleaved stereo `[L, R, ...]`
/// 48 kHz `f32` samples (pass `&[]` for video-only output).
#[allow(clippy::too_many_arguments)]
pub fn encode_video_avassetwriter(
    output_path: &Path,
    codec: NativeVideoCodec,
    width: u32,
    height: u32,
    fps: u32,
    total_frames: usize,
    stereo_48k_interleaved: &[f32],
    render_frame_rgba: &mut dyn FnMut(usize) -> Vec<u8>,
) -> Result<()> {
    if width < 16 || height < 16 || fps == 0 || total_frames == 0 {
        bail!(
            "Invalid AVAssetWriter encode parameters: {width}x{height} @ {fps}fps, {total_frames} frames"
        );
    }
    if !stereo_48k_interleaved.len().is_multiple_of(2) {
        bail!(
            "stereo_48k_interleaved must have even length (L/R pairs), got {}",
            stereo_48k_interleaved.len()
        );
    }

    let out_str = output_path.to_string_lossy();
    let has_audio = !stereo_48k_interleaved.is_empty();
    let mut session_id: u64 = 0;
    let (err_bytes, begin_code) = call_ffi(|p, l| unsafe {
        viva_apple_asset_writer_begin(
            out_str.as_ptr(),
            out_str.len(),
            codec.ffi_id(),
            width as i32,
            height as i32,
            fps as i32,
            i32::from(has_audio),
            &mut session_id,
            p,
            l,
        )
    });
    if begin_code != 0 || session_id == 0 {
        bail!(
            "AVAssetWriter begin failed (code {begin_code}): {}",
            String::from_utf8_lossy(&err_bytes)
        );
    }

    let mut guard = AssetWriterSessionGuard {
        session_id,
        finished: false,
    };

    let expected_frame_bytes = width as usize * height as usize * 4;

    // Start the dedicated asynchronous `AVAssetWriter` audio pump BEFORE appending video frames
    // so `audioInput` can feed samples on demand whenever Apple's `AVAssetWriter` interleaver
    // pauses `videoInput` past ~1.2s (eliminating 2-track interleaving deadlocks).
    if has_audio {
        let (a_err, a_code) = call_ffi(|p, l| unsafe {
            viva_apple_asset_writer_append_audio_f32(
                session_id,
                stereo_48k_interleaved.as_ptr(),
                stereo_48k_interleaved.len(),
                0,
                p,
                l,
            )
        });
        if a_code != 0 {
            bail!(
                "AVAssetWriter start audio pump failed (code {a_code}): {}",
                String::from_utf8_lossy(&a_err)
            );
        }
    }

    for frame_idx in 0..total_frames {
        let rgba = render_frame_rgba(frame_idx);
        if rgba.len() != expected_frame_bytes {
            bail!(
                "AVAssetWriter frame {frame_idx} RGBA length mismatch: expected {expected_frame_bytes}, got {}",
                rgba.len()
            );
        }
        let (f_err, f_code) = call_ffi(|p, l| unsafe {
            viva_apple_asset_writer_append_frame_rgba(
                session_id,
                rgba.as_ptr(),
                rgba.len(),
                frame_idx as i64,
                p,
                l,
            )
        });
        if f_code != 0 {
            bail!(
                "AVAssetWriter append video frame {frame_idx} failed (code {f_code}): {}",
                String::from_utf8_lossy(&f_err)
            );
        }
    }

    guard.finished = true;
    let (fin_err, fin_code) =
        call_ffi(|p, l| unsafe { viva_apple_asset_writer_finish(session_id, p, l) });
    if fin_code != 0 {
        bail!(
            "AVAssetWriter finish failed (code {fin_code}): {}",
            String::from_utf8_lossy(&fin_err)
        );
    }
    Ok(())
}

/// Decodes an audio track directly to interleaved `f32` PCM samples at `target_sample_rate` and
/// `channels` using macOS `AVAssetReader` (zero temporary files, zero `ffmpeg`).
pub fn decode_audio_pcm_f32(
    media_path: &Path,
    target_sample_rate: u32,
    channels: u32,
) -> Result<Vec<f32>> {
    if target_sample_rate < 8_000 || channels == 0 || channels > 8 {
        bail!("Invalid audio PCM decode parameters: sr={target_sample_rate}, channels={channels}");
    }
    let s = media_path.to_string_lossy();
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_decode_audio_pcm_f32(s.as_ptr(), s.len(), target_sample_rate, channels, p, l)
    });
    if code != 0 {
        bail!(
            "AVAssetReader direct f32 PCM decode failed (code {code}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    if !bytes.len().is_multiple_of(4) {
        bail!(
            "AVAssetReader f32 PCM byte length {} is not a multiple of 4",
            bytes.len()
        );
    }
    let samples = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    Ok(samples)
}

/// Losslessly trims a local media file to `[start_sec, end_sec]` using macOS `AVAssetExportSession`
/// passthrough (with automatic `AVAssetReader` + `AVAssetWriter` passthrough fallback, zero `ffmpeg`).
pub fn trim_media_lossless_avfoundation(
    input_path: &Path,
    output_path: &Path,
    start_sec: f64,
    end_sec: f64,
) -> Result<()> {
    #[derive(Deserialize)]
    struct Wrap {
        ok: bool,
        error: Option<String>,
    }
    if !start_sec.is_finite() || !end_sec.is_finite() || start_sec < 0.0 || end_sec <= start_sec {
        bail!("Invalid lossless trim range: [{start_sec}, {end_sec}]");
    }
    let inp = input_path.to_string_lossy();
    let out = output_path.to_string_lossy();
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_trim_media_lossless_json(
            inp.as_ptr(),
            inp.len(),
            out.as_ptr(),
            out.len(),
            start_sec,
            end_sec,
            p,
            l,
        )
    });
    let w: Wrap = serde_json::from_slice(&bytes)?;
    if code != 0 || !w.ok {
        bail!(
            "AVFoundation lossless trim failed (code {code}): {}",
            w.error.unwrap_or_default()
        );
    }
    Ok(())
}

/// Query macOS `NSColor.controlAccentColor` converted to sRGB RGBA `[r, g, b, a]` in `0.0..=1.0`.
/// Returns `None` if unavailable on this system/color space.
pub fn system_accent_color_rgba() -> Option<[f32; 4]> {
    let mut r = 0.0f32;
    let mut g = 0.0f32;
    let mut b = 0.0f32;
    let mut a = 1.0f32;
    let rc = unsafe { viva_apple_system_accent_rgba(&mut r, &mut g, &mut b, &mut a) };
    if rc == 0 && r.is_finite() && g.is_finite() && b.is_finite() && a.is_finite() {
        Some([
            r.clamp(0.0, 1.0),
            g.clamp(0.0, 1.0),
            b.clamp(0.0, 1.0),
            a.clamp(0.0, 1.0),
        ])
    } else {
        None
    }
}

/// Query macOS `NSWorkspace.shared.accessibilityDisplayShouldReduceMotion`.
pub fn reduce_motion_enabled() -> bool {
    unsafe { viva_apple_reduce_motion_enabled() != 0 }
}

/// Query macOS preferred UI languages via `Locale.preferredLanguages` (`CFLocaleCopyPreferredLanguages`)
/// without spawning any external subprocess.
pub fn preferred_languages() -> Vec<String> {
    #[derive(Deserialize)]
    struct Wrap {
        #[serde(default)]
        languages: Vec<String>,
    }
    let (bytes, code) = call_ffi(|p, l| unsafe { viva_apple_preferred_languages_json(p, l) });
    if code != 0 || bytes.is_empty() {
        return Vec::new();
    }
    serde_json::from_slice::<Wrap>(&bytes)
        .map(|w| w.languages)
        .unwrap_or_default()
}

/// Set the macOS `NSApplication.appearance` so native window chrome, vibrancy,
/// menus, and dialogs match the active in-app theme mode.
/// `None` restores following the system appearance (`NSApp.appearance = nil`).
pub fn set_app_appearance(dark: Option<bool>) {
    let mode = match dark {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    unsafe { viva_apple_set_app_appearance(mode) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempFileGuard {
        path: PathBuf,
    }

    impl TempFileGuard {
        fn new(name: &str, ext: &str) -> Self {
            let pid = std::process::id();
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("viva_apple_sys_{name}_{pid}_{seq}.{ext}"));
            Self { path }
        }
    }

    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn write_test_mp4(
        path: &Path,
        width: u32,
        height: u32,
        fps: u32,
        frame_count: u32,
    ) -> Result<()> {
        #[derive(Deserialize)]
        struct Wrap {
            ok: bool,
            error: Option<String>,
        }
        let s = path.to_string_lossy();
        let (bytes, code) = call_ffi(|p, l| unsafe {
            viva_apple_write_test_mp4_json(
                s.as_ptr(),
                s.len(),
                width as i32,
                height as i32,
                fps as i32,
                frame_count as i32,
                p,
                l,
            )
        });
        let w: Wrap = serde_json::from_slice(&bytes)?;
        if code != 0 || !w.ok {
            bail!(
                "AVAssetWriter test MP4 failed (code {code}): {}",
                w.error.unwrap_or_default()
            );
        }
        Ok(())
    }

    fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let idx = ((y as usize) * (width as usize) + (x as usize)) * 4;
        [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
    }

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

    #[test]
    fn test_tts_wav_probe_waveform_loudness_vad_and_speech_bridge() {
        let wav = TempFileGuard::new("tts_speech", "wav");
        let frames = tts_synthesize_to_wav(
            "Hello Viva. Apple Silicon media intelligence test.",
            "en-US",
            &wav.path,
        )
        .expect("tts_synthesize_to_wav failed");
        assert!(
            frames > 1_000,
            "expected synthesized PCM frames, got {frames}"
        );

        // 1. Real audio media probing
        let probe = probe_media_file(&wav.path).expect("probe_media_file on TTS wav failed");
        assert!(probe.has_audio, "TTS wav must report has_audio=true");
        assert!(!probe.has_video, "TTS wav must report has_video=false");
        assert!(
            probe.duration_sec > 0.3,
            "expected duration > 0.3s, got {}",
            probe.duration_sec
        );
        assert!(
            probe.audio_sample_rate >= 8_000.0,
            "expected valid sample rate, got {}",
            probe.audio_sample_rate
        );
        assert!(probe.audio_channels >= 1);

        // 2. Real waveform, RMS, True Peak, BS.1770 LUFS extraction
        let wf = extract_audio_waveform_and_loudness(&wav.path, 64)
            .expect("extract_audio_waveform_and_loudness on TTS wav failed");
        assert_eq!(wf.buckets.len(), 64);
        assert!(wf.duration_sec > 0.3);
        let max_bucket_peak = wf.buckets.iter().map(|b| b.peak).fold(0.0_f32, f32::max);
        let max_bucket_norm = wf
            .buckets
            .iter()
            .map(|b| b.peak_norm)
            .fold(0.0_f32, f32::max);
        assert!(
            max_bucket_peak > 0.01,
            "expected non-silent waveform peak, got {max_bucket_peak}"
        );
        assert!(
            (max_bucket_norm - 1.0).abs() < 0.05,
            "expected peak_norm max ~1.0, got {max_bucket_norm}"
        );
        assert!(
            wf.rms_dbfs > -60.0 && wf.rms_dbfs <= 0.5,
            "unexpected rms_dbfs: {}",
            wf.rms_dbfs
        );
        assert!(
            wf.true_peak_dbfs >= wf.rms_dbfs - 0.5 && wf.true_peak_dbfs <= 3.0,
            "unexpected true_peak_dbfs: {} vs rms_dbfs: {}",
            wf.true_peak_dbfs,
            wf.rms_dbfs
        );
        assert!(
            wf.integrated_lufs > -65.0 && wf.integrated_lufs <= 3.0,
            "unexpected integrated_lufs: {}",
            wf.integrated_lufs
        );

        // 3. Offline Accelerate vDSP energy+ZCR VAD (zero TCC prompts)
        let spans = detect_voice_activity_spans(&wav.path, -45.0, 0.25)
            .expect("detect_voice_activity_spans on TTS wav failed");
        assert!(
            !spans.is_empty(),
            "expected at least one voice activity span in TTS speech wav"
        );
        for sp in &spans {
            assert!(sp.end_sec > sp.start_sec);
            assert!(sp.duration_sec > 0.0);
            assert!(sp.avg_db > -60.0);
            assert!(sp.avg_zcr > 0.0 && sp.avg_zcr <= 1.0);
        }

        // 4. SFSpeechRecognizer bridge handles headless/unauthorized gracefully without crashing
        let speech = speech_transcribe_audio_file(&wav.path, "en-US")
            .expect("speech_transcribe_audio_file must not error/crash in headless CI");
        if speech.authorized && speech.available {
            assert!(
                !speech.segments.is_empty() || speech.reason.is_some(),
                "authorized speech recognition should yield segments or a diagnostic reason"
            );
        } else {
            assert!(
                speech.reason.as_deref().is_some_and(|r| !r.is_empty()),
                "unauthorized/unavailable speech recognition must explain reason"
            );
        }
    }

    #[test]
    fn test_mp4_probe_frame_decode_audio_loudness_and_vad() {
        let mp4 = TempFileGuard::new("avwriter_fixture", "mp4");
        write_test_mp4(&mp4.path, 320, 180, 30, 45).expect("write_test_mp4 failed");

        // 1. Video + Audio probing
        let probe = probe_media_file(&mp4.path).expect("probe_media_file on mp4 failed");
        assert!(probe.has_video);
        assert!(probe.has_audio);
        assert_eq!(probe.width, 320);
        assert_eq!(probe.height, 180);
        assert!(
            (probe.nominal_fps - 30.0).abs() < 1.0,
            "expected ~30 fps, got {}",
            probe.nominal_fps
        );
        assert!(
            (probe.duration_sec - 1.5).abs() < 0.2,
            "expected ~1.5s duration, got {}",
            probe.duration_sec
        );
        assert!(
            (probe.audio_sample_rate - 48_000.0).abs() < 1.0,
            "expected 48kHz audio, got {}",
            probe.audio_sample_rate
        );
        assert_eq!(probe.audio_channels, 2);

        // 2. Exact native frame decoding at t=0.0
        let frame0 = decode_video_frame_rgba(&mp4.path, 0.0, 0, 0)
            .expect("decode_video_frame_rgba native failed");
        assert_eq!(frame0.width, 320);
        assert_eq!(frame0.height, 180);
        assert_eq!(frame0.rgba.len(), 320 * 180 * 4);

        let tl0 = pixel_at(&frame0.rgba, frame0.width, 40, 40);
        let tr0 = pixel_at(&frame0.rgba, frame0.width, 280, 40);
        let bl0 = pixel_at(&frame0.rgba, frame0.width, 40, 140);
        assert!(
            tl0[0] > 170 && tl0[2] < 90,
            "expected red top-left, got {tl0:?}"
        );
        assert!(
            tr0[1] > 170 && tr0[2] < 90,
            "expected green top-right, got {tr0:?}"
        );
        assert!(
            bl0[2] > 170 && bl0[1] < 100,
            "expected blue bottom-left, got {bl0:?}"
        );

        // 3. Scaled aspect-preserving decode at t=0.8s (different frame index -> shifted color)
        let frame_mid = decode_video_frame_rgba(&mp4.path, 0.8, 160, 160)
            .expect("decode_video_frame_rgba scaled failed");
        assert_eq!(frame_mid.width, 160);
        assert_eq!(frame_mid.height, 90);
        assert_eq!(frame_mid.rgba.len(), 160 * 90 * 4);
        let tl_mid = pixel_at(&frame_mid.rgba, frame_mid.width, 20, 20);
        assert!(
            tl_mid[1] > tl0[1].saturating_add(40),
            "expected green shift at t=0.8s vs t=0.0s: tl0={tl0:?}, tl_mid={tl_mid:?}"
        );

        // 4. Audio waveform, loudness, and middle silence span detection on MP4 AAC track
        let wf = extract_audio_waveform_and_loudness(&mp4.path, 48)
            .expect("extract_audio_waveform_and_loudness on mp4 failed");
        assert_eq!(wf.buckets.len(), 48);
        assert!(wf.rms_dbfs > -25.0 && wf.rms_dbfs < -3.0);
        assert!(wf.true_peak_dbfs > -12.0 && wf.true_peak_dbfs < 1.0);
        assert!(wf.integrated_lufs > -22.0 && wf.integrated_lufs < -1.0);
        assert!(
            !wf.silence_spans.is_empty(),
            "expected middle silence span in MP4 fixture"
        );

        // 5. Offline VAD detects both tone bursts around the middle silence
        let vad = detect_voice_activity_spans(&mp4.path, -35.0, 0.25)
            .expect("detect_voice_activity_spans on mp4 failed");
        assert!(
            vad.len() >= 2,
            "expected >= 2 active spans around middle silence, got {vad:?}"
        );
    }

    #[test]
    fn test_metalfx_spatial_upscale_and_coreimage_fallback() {
        let src_w = 128u32;
        let src_h = 128u32;
        let mut src = vec![0u8; (src_w * src_h * 4) as usize];
        for y in 0..src_h {
            for x in 0..src_w {
                let idx = ((y * src_w + x) * 4) as usize;
                if y < src_h / 2 {
                    // Top half: bright red
                    src[idx] = 240;
                    src[idx + 1] = 20;
                    src[idx + 2] = 20;
                    src[idx + 3] = 255;
                } else {
                    // Bottom half: bright blue
                    src[idx] = 20;
                    src[idx + 1] = 40;
                    src[idx + 2] = 240;
                    src[idx + 3] = 255;
                }
            }
        }

        // 1. 2x uniform upscale via hardware MetalFX Spatial Scaler
        let up2x = metalfx_upscale_rgba_with_info(&src, src_w, src_h, 256, 256)
            .expect("metalfx_upscale_rgba_with_info 2x failed");
        assert_eq!(up2x.width, 256);
        assert_eq!(up2x.height, 256);
        assert_eq!(up2x.rgba.len(), 256 * 256 * 4);
        let status = query_coreai_hardware_status().expect("status probe");
        if status.metalfx_spatial_scaler_supported {
            assert_eq!(
                up2x.backend,
                MetalFxUpscaleBackend::MetalFxSpatialScaler,
                "expected hardware MetalFX Spatial Scaler on Apple Silicon"
            );
        }
        let top_px = pixel_at(&up2x.rgba, 256, 128, 32);
        let bot_px = pixel_at(&up2x.rgba, 256, 128, 224);
        assert!(
            top_px[0] > 180 && top_px[2] < 80,
            "MetalFX top half should stay red (no vertical flip), got {top_px:?}"
        );
        assert!(
            bot_px[2] > 180 && bot_px[0] < 80,
            "MetalFX bottom half should stay blue (no vertical flip), got {bot_px:?}"
        );

        // 2. Non-uniform aspect ratio -> automatic CoreImage CILanczosScaleTransform GPU fallback
        let stretched = metalfx_upscale_rgba_with_info(&src, src_w, src_h, 320, 160)
            .expect("metalfx_upscale_rgba_with_info fallback failed");
        assert_eq!(stretched.backend, MetalFxUpscaleBackend::CoreImageLanczos);
        assert_eq!(stretched.rgba.len(), 320 * 160 * 4);
        let top_ci = pixel_at(&stretched.rgba, 320, 160, 20);
        let bot_ci = pixel_at(&stretched.rgba, 320, 160, 140);
        assert!(
            top_ci[0] > 180 && top_ci[2] < 80,
            "CoreImage fallback top half should stay red (no vertical flip), got {top_ci:?}"
        );
        assert!(
            bot_ci[2] > 180 && bot_ci[0] < 80,
            "CoreImage fallback bottom half should stay blue (no vertical flip), got {bot_ci:?}"
        );

        // 3. Direct Vec<u8> convenience API
        let raw = metalfx_upscale_rgba(&src, src_w, src_h, 192, 192)
            .expect("metalfx_upscale_rgba 1.5x failed");
        assert_eq!(raw.len(), 192 * 192 * 4);
    }

    #[test]
    fn test_speech27_mandarin_ane_metal_compute_kernel_and_audio_extract() {
        // 1. Synthesize Mandarin speech & transcribe via macOS 27 SpeechAnalyzer.SpeechTranscriber ANE!
        let zh_wav = TempFileGuard::new("mandarin_ane", "wav");
        let frames = tts_synthesize_to_wav("欢迎使用纯原生视频剪辑工作台", "zh-CN", &zh_wav.path)
            .expect("Mandarin TTS synthesis failed");
        assert!(frames > 1000);

        let tr = speech_transcribe_audio_file(&zh_wav.path, "zh-CN")
            .expect("speech_transcribe_audio_file zh-CN failed");
        if tr.backend.as_deref() == Some("SpeechAnalyzer.SpeechTranscriber") {
            let text = tr.full_text.unwrap_or_default();
            assert!(
                text.contains("欢迎") || text.contains("视频") || text.contains("剪辑"),
                "expected real Mandarin words from SpeechTranscriber ANE, got '{text}' (segments={:?})",
                tr.segments
            );
            assert!(
                tr.segments.len() >= 4,
                "expected character/word timestamps from SpeechTranscriber, got {:?}",
                tr.segments
            );
        }

        // 2. Real Metal GPU compute shader execution on Apple Silicon
        let msl = r#"
        #include <metal_stdlib>
        using namespace metal;
        struct GainUniform { float gain_r; float gain_b; };
        kernel void test_invert_rb(
            texture2d<float, access::read> in_tex [[texture(0)]],
            texture2d<float, access::write> out_tex [[texture(1)]],
            constant GainUniform& u [[buffer(0)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            if (gid.x >= out_tex.get_width() || gid.y >= out_tex.get_height()) return;
            float4 px = in_tex.read(gid);
            out_tex.write(float4(clamp(px.b * u.gain_r, 0.0f, 1.0f), px.g, clamp(px.r * u.gain_b, 0.0f, 1.0f), px.a), gid);
        }
        "#;
        #[repr(C)]
        struct GainU {
            gain_r: f32,
            gain_b: f32,
        }
        let u = GainU {
            gain_r: 1.0,
            gain_b: 0.5,
        };
        let u_bytes = unsafe {
            std::slice::from_raw_parts((&raw const u).cast::<u8>(), std::mem::size_of::<GainU>())
        };
        let mut img = vec![0u8; 32 * 32 * 4];
        for px in img.as_chunks_mut::<4>().0 {
            *px = [200, 100, 240, 255];
        }
        let gpu_out = metal_dispatch_rgba_kernel(msl, "test_invert_rb", &img, 32, 32, u_bytes)
            .expect("Metal GPU compute kernel execution failed");
        let p0 = pixel_at(&gpu_out, 32, 10, 10);
        assert!(
            (p0[0] as i32 - 240).abs() <= 2
                && (p0[1] as i32 - 100).abs() <= 2
                && (p0[2] as i32 - 100).abs() <= 2,
            "expected GPU swapped/scaled RGBA ~[240, 100, 100, 255], got {p0:?}"
        );

        // 3. Extract audio from MP4 to WAV + verify AVAudioPlayer start/status/stop transport
        let mp4 = TempFileGuard::new("extract_src", "mp4");
        let out_wav = TempFileGuard::new("extracted_pcm", "wav");
        write_test_mp4(&mp4.path, 160, 90, 30, 30).expect("write_test_mp4 failed");
        let ext = extract_audio_to_wav(&mp4.path, &out_wav.path, 16_000.0, 1)
            .expect("extract_audio_to_wav failed");
        assert_eq!(ext.channels, 1);
        assert!((ext.sample_rate - 16_000.0).abs() < 1.0);
        assert!(out_wav.path.exists());

        let _ = audio_player_play_wav(&out_wav.path, 0.1).expect("audio_player_play_wav");
        let _ = audio_player_status().expect("audio_player_status");
        audio_player_stop().expect("audio_player_stop");
    }

    fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
        assert_eq!(rgba.len(), width as usize * height as usize * 4);
        fn crc32(data: &[u8]) -> u32 {
            let mut crc: u32 = 0xFFFF_FFFF;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            !crc
        }
        fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
            out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            let start = out.len();
            out.extend_from_slice(tag);
            out.extend_from_slice(payload);
            let crc = crc32(&out[start..]);
            out.extend_from_slice(&crc.to_be_bytes());
        }
        let row_bytes = width as usize * 4;
        let mut raw = Vec::with_capacity(height as usize * (1 + row_bytes));
        for y in 0..height as usize {
            raw.push(0u8); // filter type 0 (None)
            raw.extend_from_slice(&rgba[y * row_bytes..(y + 1) * row_bytes]);
        }
        let mut adler_a: u32 = 1;
        let mut adler_b: u32 = 0;
        for &b in &raw {
            adler_a = (adler_a + u32::from(b)) % 65_521;
            adler_b = (adler_b + adler_a) % 65_521;
        }
        let adler = (adler_b << 16) | adler_a;

        let mut zlib = Vec::with_capacity(raw.len() + 64);
        zlib.push(0x78);
        zlib.push(0x01);
        let mut offset = 0usize;
        while offset < raw.len() {
            let chunk_len = (raw.len() - offset).min(65_535);
            let is_final = offset + chunk_len >= raw.len();
            zlib.push(u8::from(is_final));
            let len_u16 = chunk_len as u16;
            zlib.extend_from_slice(&len_u16.to_le_bytes());
            zlib.extend_from_slice(&(!len_u16).to_le_bytes());
            zlib.extend_from_slice(&raw[offset..offset + chunk_len]);
            offset += chunk_len;
        }
        zlib.extend_from_slice(&adler.to_be_bytes());

        let mut png = Vec::new();
        png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);
        png
    }

    fn encode_solid_rgba_png(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(width as usize * height as usize * 4);
        for _ in 0..(width as usize * height as usize) {
            buf.extend_from_slice(&rgba);
        }
        encode_rgba_png(width, height, &buf)
    }

    #[test]
    fn test_vision_person_segmentation_blank_image_returns_err_not_empty_png() {
        let blank_png = encode_solid_rgba_png(96, 96, [120, 125, 130, 255]);
        let person_res = vision_person_segmentation_png(&blank_png);
        assert!(
            person_res.is_err(),
            "vision_person_segmentation_png on blank solid-color image MUST return Err, got Ok({} bytes)",
            person_res.as_ref().map_or(0, Vec::len)
        );
        let fg_res = vision_foreground_subject_mask_png(&blank_png);
        assert!(
            fg_res.is_err(),
            "vision_foreground_subject_mask_png on blank solid-color image MUST return Err, got Ok({} bytes)",
            fg_res.as_ref().map_or(0, Vec::len)
        );

        // Blank valid PNG file should yield Ok(vec![]) for OCR & faces, while missing path yields Err
        let blank_file = TempFileGuard::new("blank_vision", "png");
        std::fs::write(&blank_file.path, &blank_png).expect("write blank png");
        let ocr_empty = vision_recognize_text(&blank_file.path).expect("blank png OCR");
        assert!(ocr_empty.is_empty());
        let faces_empty = vision_detect_faces(&blank_file.path).expect("blank png faces");
        assert!(faces_empty.is_empty());

        let missing = Path::new("/tmp/viva_definitely_missing_vision_image_999999.png");
        assert!(vision_recognize_text(missing).is_err());
        assert!(vision_detect_faces(missing).is_err());
        assert!(vision_image_feature_print(missing).is_err());
        assert!(sound_classify_audio(missing).is_err());

        // Unsupported NLEmbedding language code must return Err (never Ok(vec![]))
        assert!(
            nl_sentence_embedding("hello", "xx-INVALID").is_err(),
            "invalid NLEmbedding language must return Err"
        );
    }

    #[test]
    fn test_webkit_headless_worker_thread_returns_err_immediately_without_deadlock() {
        let handle = std::thread::spawn(|| {
            let start = std::time::Instant::now();
            let r1 = webkit_render_html_component_rgba(
                "<html><body><h1>Hello</h1></body></html>",
                r#"{"title":"Viva"}"#,
                0.0,
                128,
                72,
            );
            let r2 = webkit_render_html_component_rgba_with_base_dir(
                "<html><body><h1>Hello</h1></body></html>",
                r#"{"title":"Viva"}"#,
                0.25,
                128,
                72,
                Some(Path::new("/tmp")),
            );
            (r1, r2, start.elapsed())
        });
        let (r1, r2, elapsed) = handle.join().expect("worker thread panicked");
        assert!(
            elapsed.as_secs_f64() < 3.0,
            "headless webkit call must return immediately without deadlocking, took {:?}",
            elapsed
        );
        let e1 = r1.expect_err("headless worker webkit render must return Err");
        let e2 = r2.expect_err("headless worker webkit ext render must return Err");
        assert!(
            e1.to_string()
                .contains("webkit_offscreen_requires_active_main_runloop"),
            "unexpected webkit error: {e1}"
        );
        assert!(
            e2.to_string()
                .contains("webkit_offscreen_requires_active_main_runloop"),
            "unexpected webkit ext error: {e2}"
        );
    }

    #[test]
    fn test_metal_dispatch_rgba_chain_single_command_buffer_3_passes() {
        let msl = r#"
        #include <metal_stdlib>
        using namespace metal;
        struct PassU { float factor; };
        kernel void pass_scale_r(
            texture2d<float, access::read> in_tex [[texture(0)]],
            texture2d<float, access::write> out_tex [[texture(1)]],
            constant PassU& u [[buffer(0)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            if (gid.x >= out_tex.get_width() || gid.y >= out_tex.get_height()) return;
            float4 px = in_tex.read(gid);
            out_tex.write(float4(clamp(px.r * u.factor, 0.0f, 1.0f), px.g, px.b, px.a), gid);
        }
        kernel void pass_swap_rb(
            texture2d<float, access::read> in_tex [[texture(0)]],
            texture2d<float, access::write> out_tex [[texture(1)]],
            constant PassU& u [[buffer(0)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            if (gid.x >= out_tex.get_width() || gid.y >= out_tex.get_height()) return;
            float4 px = in_tex.read(gid);
            out_tex.write(float4(px.b, px.g, px.r, px.a), gid);
        }
        kernel void pass_add_g(
            texture2d<float, access::read> in_tex [[texture(0)]],
            texture2d<float, access::write> out_tex [[texture(1)]],
            constant PassU& u [[buffer(0)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            if (gid.x >= out_tex.get_width() || gid.y >= out_tex.get_height()) return;
            float4 px = in_tex.read(gid);
            out_tex.write(float4(px.r, clamp(px.g + u.factor, 0.0f, 1.0f), px.b, px.a), gid);
        }
        "#;

        let u1 = 0.5_f32.to_ne_bytes();
        let u2 = 0.0_f32.to_ne_bytes();
        let u3 = 0.25_f32.to_ne_bytes();

        let mut img = vec![0u8; 32 * 32 * 4];
        for px in img.as_chunks_mut::<4>().0 {
            *px = [200, 100, 240, 255];
        }

        // Empty chain returns identity
        let id = metal_dispatch_rgba_chain(&img, 32, 32, &[]).expect("empty chain failed");
        assert_eq!(id, img);

        // 3-pass chain in ONE MTLCommandBuffer:
        // [200, 100, 240, 255] -> scale R * 0.5 -> [100, 100, 240, 255]
        //                      -> swap R/B      -> [240, 100, 100, 255]
        //                      -> add G +0.25   -> [240, 164, 100, 255]
        let passes = [
            MetalPassSpec {
                msl_source: msl,
                entry_point: "pass_scale_r",
                uniform_bytes: &u1,
            },
            MetalPassSpec {
                msl_source: msl,
                entry_point: "pass_swap_rb",
                uniform_bytes: &u2,
            },
            MetalPassSpec {
                msl_source: msl,
                entry_point: "pass_add_g",
                uniform_bytes: &u3,
            },
        ];
        let out = metal_dispatch_rgba_chain(&img, 32, 32, &passes)
            .expect("3-pass Metal compute chain failed");
        let p = pixel_at(&out, 32, 16, 16);
        assert!(
            (i32::from(p[0]) - 240).abs() <= 3
                && (i32::from(p[1]) - 164).abs() <= 3
                && (i32::from(p[2]) - 100).abs() <= 3
                && p[3] == 255,
            "expected 3-pass chain RGBA ~[240, 164, 100, 255], got {p:?}"
        );

        // Concurrent threads hammering VivaMetalPipelineCache to verify thread safety
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let img_c = img.clone();
                std::thread::spawn(move || {
                    let u1 = 0.5_f32.to_ne_bytes();
                    let u2 = 0.0_f32.to_ne_bytes();
                    let u3 = 0.25_f32.to_ne_bytes();
                    let ps = [
                        MetalPassSpec {
                            msl_source: msl,
                            entry_point: "pass_scale_r",
                            uniform_bytes: &u1,
                        },
                        MetalPassSpec {
                            msl_source: msl,
                            entry_point: "pass_swap_rb",
                            uniform_bytes: &u2,
                        },
                        MetalPassSpec {
                            msl_source: msl,
                            entry_point: "pass_add_g",
                            uniform_bytes: &u3,
                        },
                    ];
                    metal_dispatch_rgba_chain(&img_c, 32, 32, &ps)
                })
            })
            .collect();
        for h in handles {
            let res = h
                .join()
                .expect("metal worker panicked")
                .expect("concurrent metal chain failed");
            assert_eq!(res.len(), 32 * 32 * 4);
        }
    }

    #[test]
    fn test_coretext_caption_ex_word_wrap_pop_scale_and_karaoke_highlight() {
        let w = 480u32;
        let h = 240u32;
        let text = "Extraordinary Apple Silicon Video Editing";

        fn ink_bbox(rgba: &[u8], w: u32, h: u32) -> (u32, u32, u32, u32) {
            let mut min_x = w;
            let mut max_x = 0u32;
            let mut min_y = h;
            let mut max_y = 0u32;
            for y in 0..h {
                for x in 0..w {
                    let px = pixel_at(rgba, w, x, y);
                    if px[3] > 20 {
                        min_x = min_x.min(x);
                        max_x = max_x.max(x);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                    }
                }
            }
            (min_x, min_y, max_x, max_y)
        }

        // 1. Word-boundary wrapping + Pop geom_scale comparison (1.0 vs 1.3)
        let normal = coretext_render_caption_ex_rgba(
            text,
            w,
            h,
            240.0,
            120.0,
            30.0,
            1.0,
            [255, 255, 255, 255],
            None,
            0.0,
            None,
        )
        .expect("coretext normal render failed");
        let popped = coretext_render_caption_ex_rgba(
            text,
            w,
            h,
            240.0,
            120.0,
            30.0,
            1.3,
            [255, 255, 255, 255],
            None,
            0.0,
            None,
        )
        .expect("coretext pop scale render failed");

        let bb_norm = ink_bbox(&normal, w, h);
        let bb_pop = ink_bbox(&popped, w, h);
        let norm_w = bb_norm.2.saturating_sub(bb_norm.0);
        let norm_h = bb_norm.3.saturating_sub(bb_norm.1);
        let pop_w = bb_pop.2.saturating_sub(bb_pop.0);
        let pop_h = bb_pop.3.saturating_sub(bb_pop.1);
        assert!(
            norm_w > 60 && norm_h > 40,
            "unexpected normal bbox: {bb_norm:?}"
        );
        assert!(
            pop_w > norm_w + 15 && pop_h > norm_h + 10,
            "Pop geom_scale=1.3 must expand text bounds proportionally: norm=({norm_w}x{norm_h}) vs pop=({pop_w}x{pop_h})"
        );

        // 2. Smooth karaoke highlight sweep on single-line English phrase
        let single_line = "Hello Apple Silicon";
        let hl_col = [255, 220, 40, 255]; // vivid warm gold
        let fg_col = [245, 245, 255, 255]; // crisp cool white

        let kar0 = coretext_render_caption_ex_rgba(
            single_line,
            w,
            h,
            240.0,
            120.0,
            32.0,
            1.0,
            fg_col,
            Some(hl_col),
            0.0,
            None,
        )
        .expect("karaoke progress=0.0 failed");
        let kar50 = coretext_render_caption_ex_rgba(
            single_line,
            w,
            h,
            240.0,
            120.0,
            32.0,
            1.0,
            fg_col,
            Some(hl_col),
            0.5,
            None,
        )
        .expect("karaoke progress=0.5 failed");
        let kar100 = coretext_render_caption_ex_rgba(
            single_line,
            w,
            h,
            240.0,
            120.0,
            32.0,
            1.0,
            fg_col,
            Some(hl_col),
            1.0,
            None,
        )
        .expect("karaoke progress=1.0 failed");

        let count_gold_and_white = |rgba: &[u8], x0: u32, x1: u32| -> (usize, usize) {
            let mut gold = 0usize;
            let mut white = 0usize;
            for y in 0..h {
                for x in x0..x1 {
                    let px = pixel_at(rgba, w, x, y);
                    if px[3] > 200 {
                        if px[0] > 200 && px[1] > 160 && px[2] < 100 {
                            gold += 1;
                        } else if px[0] > 200 && px[1] > 200 && px[2] > 200 {
                            white += 1;
                        }
                    }
                }
            }
            (gold, white)
        };

        let (gold0, white0) = count_gold_and_white(&kar0, 0, w);
        let (gold50_left, _) = count_gold_and_white(&kar50, 0, w / 2);
        let (gold50_right, white50_right) = count_gold_and_white(&kar50, w / 2, w);
        let (gold100, white100) = count_gold_and_white(&kar100, 0, w);

        assert_eq!(gold0, 0, "progress=0.0 must have zero highlight pixels");
        assert!(white0 > 50, "progress=0.0 must have foreground glyphs");
        assert!(
            gold50_left > 25 && white50_right > 25 && gold50_right == 0,
            "progress=0.5 must highlight left half ({gold50_left} gold) and keep right half fg ({white50_right} white, {gold50_right} gold)"
        );
        assert!(
            gold100 > gold50_left && white100 == 0,
            "progress=1.0 must highlight full line ({gold100} gold, {white100} white)"
        );

        // 3. CJK + Emoji UTF-16 surrogate pair safety in CTTypesetterSuggestLineBreak
        let cjk_emoji = coretext_render_caption_ex_rgba(
            "欢迎使用 Viva 🎬 原生 Apple Silicon 剪辑工作台",
            w,
            h,
            240.0,
            120.0,
            28.0,
            1.15,
            fg_col,
            Some(hl_col),
            0.4,
            Some([10, 15, 25, 190]),
        )
        .expect("CJK+Emoji coretext render failed");
        assert_eq!(cjk_emoji.len(), (w * h * 4) as usize);
        let bb_cjk = ink_bbox(&cjk_emoji, w, h);
        assert!(
            bb_cjk.2 > bb_cjk.0 + 40 && bb_cjk.3 > bb_cjk.1 + 20,
            "expected non-empty CJK+Emoji bbox, got {bb_cjk:?}"
        );
    }

    #[test]
    fn test_avassetwriter_h264_mp4_prores4444_alpha_mov_pcm_and_lossless_trim() {
        // Synthesize 1.0s stereo 48 kHz sine wave (440 Hz L, 660 Hz R)
        let sr = 48_000usize;
        let mut stereo_1s = Vec::with_capacity(sr * 2);
        for i in 0..sr {
            let t = i as f64 / sr as f64;
            let l = (0.4 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as f32;
            let r = (0.35 * (2.0 * std::f64::consts::PI * 660.0 * t).sin()) as f32;
            stereo_1s.push(l);
            stereo_1s.push(r);
        }

        // 1. Encode H.264 + AAC .mp4 with ZERO ffmpeg
        let h264_mp4 = TempFileGuard::new("native_h264", "mp4");
        let w = 320u32;
        let h = 180u32;
        encode_video_avassetwriter(
            &h264_mp4.path,
            NativeVideoCodec::H264,
            w,
            h,
            30,
            30,
            &stereo_1s,
            &mut |frame_idx| {
                let mut rgba = vec![0u8; (w * h * 4) as usize];
                let shift = ((frame_idx * 6) % 180) as u8;
                for y in 0..h {
                    for x in 0..w {
                        let idx = ((y * w + x) * 4) as usize;
                        if x < w / 2 {
                            rgba[idx] = 230;
                            rgba[idx + 1] = shift;
                            rgba[idx + 2] = 30;
                            rgba[idx + 3] = 255;
                        } else {
                            rgba[idx] = 30;
                            rgba[idx + 1] = 220;
                            rgba[idx + 2] = 230;
                            rgba[idx + 3] = 255;
                        }
                    }
                }
                rgba
            },
        )
        .expect("encode_video_avassetwriter H264 failed");

        let probe_mp4 = probe_media_file(&h264_mp4.path).expect("probe H264 mp4 failed");
        assert!(probe_mp4.has_video && probe_mp4.has_audio);
        assert_eq!(probe_mp4.width, w);
        assert_eq!(probe_mp4.height, h);
        assert!((probe_mp4.nominal_fps - 30.0).abs() < 1.5);
        assert!((probe_mp4.duration_sec - 1.0).abs() < 0.2);

        let f0 = decode_video_frame_rgba(&h264_mp4.path, 0.0, 0, 0)
            .expect("decode_video_frame_rgba H264 failed");
        let left_px = pixel_at(&f0.rgba, f0.width, 40, 90);
        let right_px = pixel_at(&f0.rgba, f0.width, 280, 90);
        assert!(
            left_px[0] > 180 && left_px[2] < 80,
            "H264 left half should be red, got {left_px:?}"
        );
        assert!(
            right_px[1] > 170 && right_px[2] > 170,
            "H264 right half should be cyan, got {right_px:?}"
        );

        let pcm_mp4 =
            decode_audio_pcm_f32(&h264_mp4.path, 48_000, 2).expect("decode_audio_pcm_f32 mp4");
        assert!(
            pcm_mp4.len() >= 40_000 * 2,
            "expected ~1s stereo 48kHz PCM samples, got {}",
            pcm_mp4.len()
        );
        let rms_mp4 = (pcm_mp4
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / pcm_mp4.len() as f64)
            .sqrt();
        assert!(
            rms_mp4 > 0.15 && rms_mp4 < 0.5,
            "unexpected H264 AAC decoded RMS: {rms_mp4}"
        );

        // Lossless trim via AVFoundation (zero ffmpeg)
        let trimmed_mp4 = TempFileGuard::new("native_trimmed", "mp4");
        trim_media_lossless_avfoundation(&h264_mp4.path, &trimmed_mp4.path, 0.2, 0.7)
            .expect("trim_media_lossless_avfoundation failed");
        let probe_trim = probe_media_file(&trimmed_mp4.path).expect("probe trimmed mp4 failed");
        assert!(probe_trim.has_video && probe_trim.has_audio);
        assert!(
            probe_trim.duration_sec >= 0.3 && probe_trim.duration_sec <= 0.85,
            "expected trimmed duration ~0.5s, got {}",
            probe_trim.duration_sec
        );

        // 2. Encode ProRes 4444 Alpha + 48 kHz stereo Linear PCM .mov with ZERO ffmpeg
        let prores_mov = TempFileGuard::new("native_prores4444", "mov");
        let half_sec_audio = &stereo_1s[..(sr / 2) * 2];
        encode_video_avassetwriter(
            &prores_mov.path,
            NativeVideoCodec::ProRes4444Alpha,
            w,
            h,
            30,
            15,
            half_sec_audio,
            &mut |_| {
                let mut rgba = vec![0u8; (w * h * 4) as usize];
                for y in 0..h {
                    for x in 0..w {
                        let idx = ((y * w + x) * 4) as usize;
                        match (y < h / 2, x < w / 2) {
                            (true, true) => {
                                // Opaque red
                                rgba[idx] = 220;
                                rgba[idx + 1] = 30;
                                rgba[idx + 2] = 30;
                                rgba[idx + 3] = 255;
                            }
                            (true, false) => {
                                // Semi-transparent green (alpha = 128)
                                rgba[idx] = 40;
                                rgba[idx + 1] = 220;
                                rgba[idx + 2] = 60;
                                rgba[idx + 3] = 128;
                            }
                            (false, true) => {
                                // Fully transparent
                                rgba[idx] = 0;
                                rgba[idx + 1] = 0;
                                rgba[idx + 2] = 0;
                                rgba[idx + 3] = 0;
                            }
                            (false, false) => {
                                // Opaque blue
                                rgba[idx] = 30;
                                rgba[idx + 1] = 60;
                                rgba[idx + 2] = 220;
                                rgba[idx + 3] = 255;
                            }
                        }
                    }
                }
                rgba
            },
        )
        .expect("encode_video_avassetwriter ProRes4444Alpha failed");

        let probe_mov = probe_media_file(&prores_mov.path).expect("probe ProRes4444 mov failed");
        assert!(probe_mov.has_video && probe_mov.has_audio);
        assert_eq!(probe_mov.width, w);
        assert_eq!(probe_mov.height, h);

        let mf0 = decode_video_frame_rgba(&prores_mov.path, 0.0, 0, 0)
            .expect("decode_video_frame_rgba ProRes4444 failed");
        let q_tl = pixel_at(&mf0.rgba, mf0.width, 40, 40);
        let q_tr = pixel_at(&mf0.rgba, mf0.width, 280, 40);
        let q_bl = pixel_at(&mf0.rgba, mf0.width, 40, 140);
        let q_br = pixel_at(&mf0.rgba, mf0.width, 280, 140);
        println!(
            "ProRes4444 decoded quadrants: TL={q_tl:?} TR(semi)={q_tr:?} BL(transp)={q_bl:?} BR={q_br:?}"
        );
        assert!(
            q_tl[0] > 180 && q_tl[3] > 240,
            "ProRes4444 TL should be opaque red, got {q_tl:?}"
        );
        assert!(
            q_tr[1] > 160 && q_tr[3] >= 90 && q_tr[3] <= 170,
            "ProRes4444 TR should be semi-transparent straight green (~[40,220,60,128]), got {q_tr:?}"
        );
        assert!(
            q_bl[3] <= 15,
            "ProRes4444 BL should preserve full transparency (alpha ~0), got {q_bl:?}"
        );
        assert!(
            q_br[2] > 180 && q_br[3] > 240,
            "ProRes4444 BR should be opaque blue, got {q_br:?}"
        );

        let pcm_mov =
            decode_audio_pcm_f32(&prores_mov.path, 48_000, 2).expect("decode_audio_pcm_f32 mov");
        assert!(
            pcm_mov.len() >= 20_000 * 2,
            "expected ~0.5s stereo 48kHz Linear PCM samples, got {}",
            pcm_mov.len()
        );
        // Verify direct mono downmix via AVAssetReader (1 channel, 16 kHz)
        let pcm_mono =
            decode_audio_pcm_f32(&prores_mov.path, 16_000, 1).expect("decode_audio_pcm_f32 mono");
        assert!(
            pcm_mono.len() >= 6_000 && pcm_mono.len() <= 12_000,
            "expected ~0.5s mono 16kHz PCM samples, got {}",
            pcm_mono.len()
        );

        // 3. Also verify HEVC (.mp4) and ProRes 422 (.mov) codecs end-to-end
        let hevc_mp4 = TempFileGuard::new("native_hevc", "mp4");
        encode_video_avassetwriter(
            &hevc_mp4.path,
            NativeVideoCodec::Hevc,
            160,
            90,
            30,
            10,
            &[],
            &mut |_| vec![200u8; 160 * 90 * 4],
        )
        .expect("encode_video_avassetwriter Hevc failed");
        let p_hevc = probe_media_file(&hevc_mp4.path).expect("probe HEVC failed");
        assert!(p_hevc.has_video && !p_hevc.has_audio);
        assert_eq!(p_hevc.width, 160);
        assert_eq!(p_hevc.height, 90);

        let prores422_mov = TempFileGuard::new("native_prores422", "mov");
        encode_video_avassetwriter(
            &prores422_mov.path,
            NativeVideoCodec::ProRes422,
            160,
            90,
            30,
            10,
            &[],
            &mut |_| vec![180u8; 160 * 90 * 4],
        )
        .expect("encode_video_avassetwriter ProRes422 failed");
        let p_422 = probe_media_file(&prores422_mov.path).expect("probe ProRes422 failed");
        assert!(p_422.has_video && !p_422.has_audio);
        assert_eq!(p_422.width, 160);
        assert_eq!(p_422.height, 90);
    }

    #[test]
    fn test_speech_transcriber_strict_locale_matching() {
        let wav = TempFileGuard::new("strict_locale", "wav");
        let frames = tts_synthesize_to_wav("Hello Viva strict locale check.", "en-US", &wav.path)
            .expect("tts failed");
        assert!(frames > 500);

        // Request an exotic locale (`is-IS`, Icelandic) unlikely to be installed on macOS;
        // SpeechTranscriber MUST NOT silently fall back to an unrelated installed locale!
        let res = speech_transcribe_audio_file(&wav.path, "is-IS")
            .expect("speech_transcribe_audio_file failed");
        if res.backend.as_deref() == Some("SpeechAnalyzer.SpeechTranscriber") {
            let reason = res.reason.as_deref().unwrap_or("");
            if !res.segments.is_empty() {
                // Only valid if Icelandic is genuinely installed
                assert!(
                    res.locale
                        .as_deref()
                        .unwrap_or("")
                        .to_ascii_lowercase()
                        .starts_with("is"),
                    "SpeechTranscriber must NEVER fall back to another language: {res:#?}"
                );
            } else {
                assert!(
                    res.available && res.authorized,
                    "missing locale should report available=true, authorized=true: {res:#?}"
                );
                assert!(
                    reason.contains("requested_locale_not_installed"),
                    "expected requested_locale_not_installed reason, got: {res:#?}"
                );
            }
        }
    }

    #[test]
    fn test_avassetwriter_multi_second_interleaving_h264_and_prores() {
        // Guard against Apple `AVAssetWriter` two-track interleaving deadlocks past ~1.2s
        // across both H.264+AAC (.mp4) and ProRes422+PCM (.mov) at 15fps and 30fps (3.0s).
        let sr = 48_000usize;
        let dur_sec = 3usize;
        let mut stereo_3s = Vec::with_capacity(sr * dur_sec * 2);
        for i in 0..(sr * dur_sec) {
            let t = i as f64 / sr as f64;
            let s = (0.25 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as f32;
            stereo_3s.push(s);
            stereo_3s.push(s);
        }

        for (tag, ext, codec, fps) in [
            ("3s_15fps_h264", "mp4", NativeVideoCodec::H264, 15u32),
            ("3s_30fps_h264", "mp4", NativeVideoCodec::H264, 30u32),
            ("3s_15fps_prores", "mov", NativeVideoCodec::ProRes422, 15u32),
        ] {
            let out = TempFileGuard::new(tag, ext);
            let total_frames = dur_sec * fps as usize;
            encode_video_avassetwriter(
                &out.path,
                codec,
                320,
                180,
                fps,
                total_frames,
                &stereo_3s,
                &mut |idx| {
                    let mut buf = vec![0u8; 320 * 180 * 4];
                    let v = ((idx * 7) % 255) as u8;
                    for px in buf.as_chunks_mut::<4>().0 {
                        *px = [v, 120, 200u8.saturating_sub(v), 255];
                    }
                    buf
                },
            )
            .unwrap_or_else(|e| panic!("multi-second AVAssetWriter {tag} failed: {e}"));

            let info = probe_media_file(&out.path).expect("probe multi-second output");
            assert!(info.has_video && info.has_audio, "{tag}: {info:#?}");
            assert!(
                (info.duration_sec - 3.0).abs() < 0.3,
                "{tag}: expected ~3.0s duration, got {}",
                info.duration_sec
            );
        }
    }

    #[test]
    fn test_prores4444_premultiplied_vs_straight_alpha_raw_bgra_attachment() {
        let w = 160u32;
        let h = 90u32;
        let straight_px: [u8; 4] = [200, 100, 50, 128];

        let mut frame = vec![0u8; (w * h * 4) as usize];
        for px in frame.as_chunks_mut::<4>().0 {
            *px = straight_px;
        }

        // 1. Encode ProRes4444Alpha (Premultiplied): Swift premultiplies straight input ONCE -> ~[100, 50, 25, 128]
        let premul_mov = TempFileGuard::new("prores4444_premul_alpha", "mov");
        encode_video_avassetwriter(
            &premul_mov.path,
            NativeVideoCodec::ProRes4444Alpha,
            w,
            h,
            30,
            6,
            &[],
            &mut |_| frame.clone(),
        )
        .expect("encode ProRes4444Alpha failed");

        let (pw, ph, p_is_premul, p_raw) =
            read_raw_video_frame_bgra_attachment(&premul_mov.path, 0.0)
                .expect("read_raw_video_frame_bgra_attachment Premultiplied failed");
        assert_eq!((pw, ph), (w, h));
        assert!(
            p_is_premul,
            "ProRes4444Alpha must propagate PremultipliedAlpha attachment"
        );
        let p_px = pixel_at(&p_raw, pw, w / 2, h / 2);
        println!("ProRes4444Alpha raw BGRA->RGBA (no unpremul): {p_px:?} is_premul={p_is_premul}");
        // Single premultiply of [200, 100, 50, 128] => [100, 50, 25, 128] (double premultiply would be ~[50, 25, 13, 128])
        assert!(
            (i32::from(p_px[0]) - 100).abs() <= 10
                && (i32::from(p_px[1]) - 50).abs() <= 10
                && (i32::from(p_px[2]) - 25).abs() <= 10
                && (i32::from(p_px[3]) - 128).abs() <= 6,
            "ProRes4444Alpha must store single-premultiplied ~[100, 50, 25, 128] (zero double-premultiply), got {p_px:?}"
        );

        // 2. Encode ProRes4444StraightAlpha (Straight): writes straight [200, 100, 50, 128] WITHOUT multiplying by a/255
        let straight_mov = TempFileGuard::new("prores4444_straight_alpha", "mov");
        encode_video_avassetwriter(
            &straight_mov.path,
            NativeVideoCodec::ProRes4444StraightAlpha,
            w,
            h,
            30,
            6,
            &[],
            &mut |_| frame.clone(),
        )
        .expect("encode ProRes4444StraightAlpha failed");

        let (sw, sh, s_is_premul, s_raw) =
            read_raw_video_frame_bgra_attachment(&straight_mov.path, 0.0)
                .expect("read_raw_video_frame_bgra_attachment Straight failed");
        assert_eq!((sw, sh), (w, h));
        assert!(
            !s_is_premul,
            "ProRes4444StraightAlpha must propagate StraightAlpha attachment (is_premultiplied == false)"
        );
        let s_px = pixel_at(&s_raw, sw, w / 2, h / 2);
        println!(
            "ProRes4444StraightAlpha raw BGRA->RGBA (no unpremul): {s_px:?} is_premul={s_is_premul}"
        );
        assert!(
            (i32::from(s_px[0]) - 200).abs() <= 12
                && (i32::from(s_px[1]) - 100).abs() <= 12
                && (i32::from(s_px[2]) - 50).abs() <= 12
                && (i32::from(s_px[3]) - 128).abs() <= 6,
            "ProRes4444StraightAlpha must store straight ~[200, 100, 50, 128], got {s_px:?}"
        );

        // 3. Verify decode_video_frame_rgba round-trips BOTH modes back to straight ~[200, 100, 50, 128]
        let dec_premul = decode_video_frame_rgba(&premul_mov.path, 0.0, 0, 0)
            .expect("decode_video_frame_rgba premul failed");
        let dec_straight = decode_video_frame_rgba(&straight_mov.path, 0.0, 0, 0)
            .expect("decode_video_frame_rgba straight failed");
        let dp = pixel_at(&dec_premul.rgba, dec_premul.width, w / 2, h / 2);
        let ds = pixel_at(&dec_straight.rgba, dec_straight.width, w / 2, h / 2);
        println!("Decoded straight RGBA: premul={dp:?} straight={ds:?}");
        assert!(
            (i32::from(dp[0]) - 200).abs() <= 16
                && (i32::from(dp[1]) - 100).abs() <= 16
                && (i32::from(dp[2]) - 50).abs() <= 16
                && (i32::from(dp[3]) - 128).abs() <= 6,
            "decode_video_frame_rgba on ProRes4444Alpha should recover straight ~[200,100,50,128], got {dp:?}"
        );
        assert!(
            (i32::from(ds[0]) - 200).abs() <= 16
                && (i32::from(ds[1]) - 100).abs() <= 16
                && (i32::from(ds[2]) - 50).abs() <= 16
                && (i32::from(ds[3]) - 128).abs() <= 6,
            "decode_video_frame_rgba on ProRes4444StraightAlpha should preserve straight ~[200,100,50,128], got {ds:?}"
        );
    }

    #[test]
    fn test_vision_ocr_1080p_coretext_cjk_english_under_600ms() {
        let w = 1920u32;
        let h = 1080u32;
        let render_1080p_caption_png = |text: &str, tag: &str| -> TempFileGuard {
            let caption_rgba = coretext_render_caption_rgba(
                text,
                w,
                h,
                960.0,
                540.0,
                72.0,
                [255, 255, 255, 255],
                Some([18, 22, 30, 255]),
            )
            .expect("coretext 1080p caption render failed");

            // Composite caption over opaque dark background for clean PNG input
            let mut comp = vec![0u8; (w * h * 4) as usize];
            for (dst, src) in comp
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(caption_rgba.as_chunks::<4>().0.iter())
            {
                let a = u16::from(src[3]);
                let inv = 255u16 - a;
                dst[0] = ((u16::from(src[0]) * a + 18 * inv + 127) / 255) as u8;
                dst[1] = ((u16::from(src[1]) * a + 22 * inv + 127) / 255) as u8;
                dst[2] = ((u16::from(src[2]) * a + 30 * inv + 127) / 255) as u8;
                dst[3] = 255;
            }

            let png_bytes = encode_rgba_png(w, h, &comp);
            let png_file = TempFileGuard::new(tag, "png");
            std::fs::write(&png_file.path, &png_bytes).expect("write 1080p OCR png");
            png_file
        };

        // Cold call on first 1080p image proves the 36.7-second ANE/LM stall is eliminated
        // (loads Vision character recognizer weights once per process).
        let png_cold = render_1080p_caption_png("纯原生高效渲染引擎 Viva Studio", "ocr_1080p_cold");
        let t_cold = std::time::Instant::now();
        let cold_obs = vision_recognize_text(&png_cold.path).expect("cold vision OCR failed");
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
        let cold_joined: String = cold_obs
            .iter()
            .map(|o| o.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        println!("1080p Vision OCR cold call: {cold_ms:.1} ms -> '{cold_joined}'");
        assert!(
            cold_ms < 3_500.0,
            "cold 1080p Vision OCR must never hit the 36.7s stall, took {cold_ms:.1} ms"
        );

        // Timed call on a brand-new 1080p CoreText Chinese+English PNG must complete in < 600 ms.
        let png_file =
            render_1080p_caption_png("苹果芯片原生视频剪辑 Viva Pro 2026", "ocr_1080p_cjk_en");
        let t0 = std::time::Instant::now();
        let obs = vision_recognize_text(&png_file.path).expect("vision_recognize_text failed");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let joined: String = obs
            .iter()
            .map(|o| o.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        println!("1080p Vision OCR completed in {elapsed_ms:.1} ms -> '{joined}'");

        assert!(
            elapsed_ms < 600.0,
            "1080p Vision OCR must complete in < 600 ms (fixed from 36.7s stall), took {elapsed_ms:.1} ms"
        );
        assert!(
            joined.contains("苹果")
                || joined.contains("视频")
                || joined.contains("剪辑")
                || joined.contains("原生"),
            "expected accurate Chinese OCR recognition, got '{joined}'"
        );
        assert!(
            joined.contains("Viva") || joined.contains("2026"),
            "expected English/numeric OCR recognition, got '{joined}'"
        );

        // Also verify vision_recognize_text_ext in .fast mode
        let t1 = std::time::Instant::now();
        let fast_obs = vision_recognize_text_ext(&png_file.path, &["en-US"], true, false)
            .expect("vision_recognize_text_ext fast mode failed");
        let fast_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let fast_joined: String = fast_obs
            .iter()
            .map(|o| o.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        println!("1080p Vision OCR .fast mode completed in {fast_ms:.1} ms -> '{fast_joined}'");
        assert!(
            fast_ms < 600.0,
            "1080p Vision OCR .fast mode took {fast_ms:.1} ms"
        );
        assert!(
            fast_joined.contains("Viva") || fast_joined.contains("2026"),
            "expected .fast mode to recognize English text, got '{fast_joined}'"
        );
    }

    #[test]
    fn test_sequential_30_frame_1080p_h264_decode_avg_under_15ms() {
        let w = 1920u32;
        let h = 1080u32;
        let fps = 30u32;
        let seq_frames = 30usize;
        let total_frames = seq_frames + 1;
        let mp4 = TempFileGuard::new("seq_1080p_30f_h264", "mp4");

        // Pre-allocate one reusable RGBA buffer to generate 31 distinct 1080p frames quickly.
        let mut scratch = vec![0u8; (w * h * 4) as usize];
        encode_video_avassetwriter(
            &mp4.path,
            NativeVideoCodec::H264,
            w,
            h,
            fps,
            total_frames,
            &[],
            &mut |idx| {
                let r = (30 + idx * 7).min(240) as u8;
                let g = (240usize.saturating_sub(idx * 6)) as u8;
                let b = (60 + idx * 5).min(230) as u8;
                let px_val: [u8; 4] = [r, g, b, 255];
                for px in scratch.as_chunks_mut::<4>().0 {
                    *px = px_val;
                }
                scratch.clone()
            },
        )
        .expect("encode 1080p 31-frame H.264 failed");

        // Open the stream slot on frame 0 (initializes AVAssetReader & macOS VTDecoderXPCService).
        let f0 = decode_video_frame_rgba(&mp4.path, 0.0, 0, 0)
            .expect("decode frame 0 to open stream failed");
        assert_eq!((f0.width, f0.height), (w, h));
        let first_px = pixel_at(&f0.rgba, w, w / 2, h / 2);

        // Measure 30 consecutive sequential 1080p frames via pooled AVAssetReader.
        let t0 = std::time::Instant::now();
        let mut last_px = [0u8; 4];
        for i in 1..=seq_frames {
            let ts = i as f64 / f64::from(fps);
            let f = decode_video_frame_rgba(&mp4.path, ts, 0, 0)
                .unwrap_or_else(|e| panic!("sequential decode frame {i} failed: {e}"));
            assert_eq!((f.width, f.height), (w, h));
            assert_eq!(f.rgba.len(), (w * h * 4) as usize);
            if i == seq_frames {
                last_px = pixel_at(&f.rgba, w, w / 2, h / 2);
            }
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let avg_ms = total_ms / seq_frames as f64;
        println!(
            "Sequential 30-frame 1080p H.264 decode: total={total_ms:.1} ms, avg={avg_ms:.2} ms/frame ({:.1} fps), f0={first_px:?}, f30={last_px:?}",
            1000.0 / avg_ms
        );

        assert!(
            avg_ms < 15.0,
            "Sequential 30-frame 1080p H.264 decode must average < 15 ms/frame, got {avg_ms:.2} ms/frame"
        );
        // Frame 0 had R~30, G~240; Frame 30 had R~240, G~60 -> verify real per-frame progression!
        assert!(
            last_px[0] > first_px[0].saturating_add(120)
                && first_px[1] > last_px[1].saturating_add(100),
            "expected distinct decoded frame progression from f0={first_px:?} to f30={last_px:?}"
        );

        // Verify duplicate-timestamp cache hit (< 10 ms) and backward seek accuracy
        let hit_t0 = std::time::Instant::now();
        let cached = decode_video_frame_rgba(&mp4.path, seq_frames as f64 / f64::from(fps), 0, 0)
            .expect("cached decode frame 30 failed");
        let hit_ms = hit_t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(pixel_at(&cached.rgba, w, w / 2, h / 2), last_px);
        assert!(
            hit_ms < 10.0,
            "duplicate-timestamp cache hit should be near-instant, took {hit_ms:.2} ms"
        );

        let rewound =
            decode_video_frame_rgba(&mp4.path, 0.0, 0, 0).expect("backward seek to frame 0 failed");
        let rewound_px = pixel_at(&rewound.rgba, w, w / 2, h / 2);
        assert!(
            (i32::from(rewound_px[0]) - i32::from(first_px[0])).abs() <= 6
                && (i32::from(rewound_px[1]) - i32::from(first_px[1])).abs() <= 6,
            "backward seek to t=0.0 should match f0={first_px:?}, got {rewound_px:?}"
        );
    }

    #[test]
    fn test_metal_pooled_texture_pairs_1080p_multipass_reuse() {
        let msl = r#"
        #include <metal_stdlib>
        using namespace metal;
        struct BiasU { float delta; };
        kernel void pass_bias_r(
            texture2d<float, access::read> in_tex [[texture(0)]],
            texture2d<float, access::write> out_tex [[texture(1)]],
            constant BiasU& u [[buffer(0)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            if (gid.x >= out_tex.get_width() || gid.y >= out_tex.get_height()) return;
            float4 px = in_tex.read(gid);
            out_tex.write(float4(clamp(px.r + u.delta, 0.0f, 1.0f), px.g, px.b, px.a), gid);
        }
        "#;

        let w = 1920u32;
        let h = 1080u32;
        let mut img = vec![0u8; (w * h * 4) as usize];
        for px in img.as_chunks_mut::<4>().0 {
            *px = [100, 120, 140, 255];
        }
        let u_bytes = (40.0_f32 / 255.0_f32).to_ne_bytes();
        let passes = [
            MetalPassSpec {
                msl_source: msl,
                entry_point: "pass_bias_r",
                uniform_bytes: &u_bytes,
            },
            MetalPassSpec {
                msl_source: msl,
                entry_point: "pass_bias_r",
                uniform_bytes: &u_bytes,
            },
        ];

        // Frame 1 warms the 1920x1080 texture pair pool; subsequent frames reuse pooled pairs with 0 allocations.
        let _warm = metal_dispatch_rgba_chain(&img, w, h, &passes).expect("1080p warm pass failed");
        let t0 = std::time::Instant::now();
        for _ in 0..5 {
            let out = metal_dispatch_rgba_chain(&img, w, h, &passes)
                .expect("1080p pooled chain pass failed");
            let p = pixel_at(&out, w, w / 2, h / 2);
            assert!(
                (i32::from(p[0]) - 180).abs() <= 3 && p[1] == 120 && p[2] == 140 && p[3] == 255,
                "expected 1080p 2-pass pooled output ~[180, 120, 140, 255], got {p:?}"
            );
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        println!("1080p 2-pass pooled Metal chain avg: {avg_ms:.2} ms/frame");
    }

    #[test]
    fn test_video_stream_pool_low_fps_nonsequential_eof_jump_does_not_reuse_frame_zero() {
        let w = 128u32;
        let h = 128u32;
        let fps = 4u32;
        let total_frames = 12usize;
        let mp4 = TempFileGuard::new("low_fps_eof_jump", "mp4");

        let mut red_frame = vec![0u8; (w * h * 4) as usize];
        for px in red_frame.as_chunks_mut::<4>().0 {
            *px = [255, 0, 0, 255];
        }
        let mut blue_frame = vec![0u8; (w * h * 4) as usize];
        for px in blue_frame.as_chunks_mut::<4>().0 {
            *px = [0, 60, 245, 255];
        }

        encode_video_avassetwriter(
            &mp4.path,
            NativeVideoCodec::H264,
            w,
            h,
            fps,
            total_frames,
            &[],
            &mut |idx| {
                if idx == 0 {
                    red_frame.clone()
                } else {
                    blue_frame.clone()
                }
            },
        )
        .expect("encode 128x128 4fps 12-frame H.264 failed");

        let f0 =
            decode_video_frame_rgba(&mp4.path, 0.0, 0, 0).expect("decode frame at t=0.0 failed");
        assert_eq!((f0.width, f0.height), (w, h));
        let px0 = pixel_at(&f0.rgba, f0.width, w / 2, h / 2);
        assert!(
            px0[0] > 200 && px0[2] < 60,
            "expected frame 0 center pixel to be RED (r > 200 && b < 60), got {px0:?}"
        );

        let f_eof =
            decode_video_frame_rgba(&mp4.path, 2.98, 0, 0).expect("decode frame at t=2.98 failed");
        assert_eq!((f_eof.width, f_eof.height), (w, h));
        let px_eof = pixel_at(&f_eof.rgba, f_eof.width, w / 2, h / 2);
        assert!(
            px_eof[2] > 180 && px_eof[0] < 60,
            "expected near-EOF jump at t=2.98 center pixel to be BLUE (b > 180 && r < 60), got {px_eof:?}"
        );
    }

    #[test]
    fn test_system_accent_and_reduce_motion_ffi_links() {
        if let Some([r, g, b, a]) = system_accent_color_rgba() {
            for c in [r, g, b, a] {
                assert!(c.is_finite() && (0.0..=1.0).contains(&c));
            }
        }
        let _ = reduce_motion_enabled();
        let langs = preferred_languages();
        assert!(
            !langs.is_empty(),
            "Locale.preferredLanguages should return at least one language tag on macOS"
        );
        assert!(
            langs.iter().all(|l| !l.trim().is_empty()),
            "language tags must be non-empty: {langs:?}"
        );

        // Verify calling from a worker thread without NSApp degrades cleanly without panicking.
        let handle = std::thread::spawn(|| {
            if let Some([r, g, b, a]) = system_accent_color_rgba() {
                for c in [r, g, b, a] {
                    assert!(c.is_finite() && (0.0..=1.0).contains(&c));
                }
            }
            let _ = reduce_motion_enabled();
            let worker_langs = preferred_languages();
            assert!(!worker_langs.is_empty());
        });
        handle.join().expect("worker thread FFI check panicked");
    }
}
