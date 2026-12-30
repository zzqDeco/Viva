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
    fn viva_apple_probe_media_json(
        path_ptr: *const u8,
        path_len: usize,
        out_ptr: *mut *mut u8,
        out_len: *mut usize,
    ) -> i32;
    fn viva_apple_decode_video_frame_rgba(
        path_ptr: *const u8,
        path_len: usize,
        time_sec: f64,
        max_width: i32,
        max_height: i32,
        out_width: *mut u32,
        out_height: *mut u32,
        out_actual_time: *mut f64,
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
    let s = video_path.to_string_lossy();
    let mut out_w: u32 = 0;
    let mut out_h: u32 = 0;
    let mut actual_time: f64 = 0.0;
    let (bytes, code) = call_ffi(|p, l| unsafe {
        viva_apple_decode_video_frame_rgba(
            s.as_ptr(),
            s.len(),
            time_sec,
            max_width as i32,
            max_height as i32,
            &mut out_w,
            &mut out_h,
            &mut actual_time,
            p,
            l,
        )
    });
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
    let (bytes, _) = call_ffi(|p, l| unsafe {
        viva_apple_speech_transcribe_json(
            s.as_ptr(),
            s.len(),
            language.as_ptr(),
            language.len(),
            p,
            l,
        )
    });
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
    if code < 0 {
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
}
