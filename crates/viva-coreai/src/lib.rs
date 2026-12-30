//! `viva-coreai` — All 46 Media & AI Models Encapsulated on Apple macOS 27 Native `CoreAI`
//! (`CoreAIRuntime`, `FoundationModels`, `MediaIntelligence`, `Speech`, `Vision`, `SoundAnalysis`,
//! `MetalFX`, `AVFAudio`, `Accelerate`) + Three-Valued Logic (`True` / `False` / `Unknown`) Media Map.

pub mod asset_registry;
pub mod dsp_audio;
pub mod media_map;
pub mod models;
pub mod vision_upscale;
pub use image;

pub use asset_registry::{
    CachedSpecializationRecord, CoreAiAssetRegistry, LocalAssetDescriptor, compute_asset_sha256,
    default_assets_root, verify_asset_sha256,
};
pub use dsp_audio::{
    BeatTrackingResult, Complex, SpeakerTurn, SpeechDenoiseResult, SpeechSegment, TranscriptResult,
    TranscriptSegment, TranscriptStyle, VocalSeparationResult, VoiceReferenceProfile, WavAudio,
    analyze_reference_voice, apply_filler_policy, apply_itn, apply_voice_clone_timbre_transfer,
    fft_in_place, hann_window, load_audio_any_container, model_alignment_step_ms, read_wav,
    resample_mono_sinc, run_beat_tracking, run_silero_vad, run_speaker_diarization,
    run_speech_denoise_48k, run_transcribe_or_align, run_vocal_separation, stft_analyze,
    stft_process_mono, stft_synthesize, tokenize_multilingual, write_wav_f32, write_wav_pcm16,
    write_wav_pcm32,
};
pub use media_map::{
    AnalyzedSpan, MAX_ISSUED_RECEIPTS_PER_ASSET, MediaAssetEntry, MediaMap, MediaMapQuery,
    MediaMapQueryResult, MediaObservation, TruthValue, WordTimestamp,
};
pub use models::{
    ALL_46_MODEL_IDS, AppleCoreAiDriver, CoreAiCapability, CoreAiExecutionOutput,
    CoreAiExecutionRequest, CoreAiModelCatalog, CoreAiModelSpec, CoreAiRuntime,
    PRIMARY_NATIVE_OPERATOR_IDS, global_model_catalog, resolve_legacy_model_alias,
};
pub use vision_upscale::{
    FaceEntityProfile, FaceEntityRegistry, RecognizedFace, SuperResolutionResult,
    VisualAnalysisReport, VisualImageTelemetry, cosine_similarity, extract_crop_feature_print,
    extract_face_embeddings_from_image, run_sface_recognition, run_sface_recognition_in_project,
    run_super_resolution_x4, run_super_resolution_x4_rgba, run_visual_analysis_on_image,
    upscale_image_x4,
};

#[cfg(test)]
mod pipeline_tests {
    use super::*;
    use image::{Rgba, RgbaImage};
    use std::collections::HashSet;
    use std::f64::consts::PI;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempTestDir(PathBuf);

    impl TempTestDir {
        fn new(tag: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "viva-coreai-test-{tag}-{}-{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Deterministic PRNG (xorshift64*) producing zero-mean noise in `[-1, 1]`.
    fn next_noise(state: &mut u64) -> f64 {
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }

    /// Synthesizes a realistic 4.8-second stereo 48 kHz WAV containing:
    /// - Silence / stationary noise floor gaps (`0.0..0.35`, `1.55..2.05`, `3.25..3.70`, `4.60..4.80`)
    /// - Speaker 1 (male-like F0=125 Hz + lower formants, center-panned) at `0.35..1.55s` and `3.70..4.60s`
    /// - Speaker 2 (female-like F0=260 Hz + higher formants, center-panned) at `2.05..3.25s`
    /// - Optional stereo-panned instrumental accompaniment + sub-bass (for vocal separation)
    fn synthesize_test_stereo_wav(
        sample_rate: u32,
        include_stereo_music: bool,
        noise_amp: f64,
    ) -> WavAudio {
        let duration_sec = 4.8_f64;
        let frames = (duration_sec * f64::from(sample_rate)).round() as usize;
        let mut left = Vec::with_capacity(frames);
        let mut right = Vec::with_capacity(frames);
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;

        let harmonic_voice = |t: f64, f0: f64, formants: &[(f64, f64)]| -> f64 {
            // Syllable amplitude envelope (~4 Hz modulation so onset detector sees syllables)
            let env = 0.55 + 0.45 * (2.0 * PI * 4.2 * t).sin().powi(2);
            let mut sum = 0.0_f64;
            for h in 1..=14 {
                let freq = f0 * h as f64;
                if freq > 4200.0 {
                    break;
                }
                let mut weight = 0.15 / (h as f64).powf(0.8);
                for &(fc, bw) in formants {
                    let d = (freq - fc) / bw;
                    weight += 0.9 / (1.0 + d * d);
                }
                sum += weight * (2.0 * PI * freq * t).sin();
            }
            sum * env * 0.16
        };

        let male_formants = [(480.0, 140.0), (1150.0, 220.0), (2400.0, 320.0)];
        let female_formants = [(760.0, 180.0), (2250.0, 260.0), (3100.0, 350.0)];

        for i in 0..frames {
            let t = i as f64 / f64::from(sample_rate);
            let mut voice = 0.0_f64;
            if (0.35..1.55).contains(&t) || (3.70..4.60).contains(&t) {
                voice = harmonic_voice(t, 125.0, &male_formants);
            } else if (2.05..3.25).contains(&t) {
                voice = harmonic_voice(t, 260.0, &female_formants);
            }

            let (inst_l, inst_r) = if include_stereo_music {
                // Center sub-bass 62 Hz (must go to instrumental) + wide hard-panned stereo synths
                let bass = 0.18 * (2.0 * PI * 62.0 * t).sin();
                let synth_l =
                    0.22 * (2.0 * PI * 440.0 * t).sin() + 0.14 * (2.0 * PI * 880.0 * t).sin();
                let synth_r =
                    0.22 * (2.0 * PI * 554.37 * t).sin() + 0.14 * (2.0 * PI * 1108.73 * t).sin();
                (bass + synth_l, bass + synth_r)
            } else {
                (0.0, 0.0)
            };

            let n_l = noise_amp * next_noise(&mut rng);
            let n_r = noise_amp * next_noise(&mut rng);
            left.push((voice + inst_l + n_l).clamp(-0.98, 0.98) as f32);
            right.push((voice + inst_r + n_r).clamp(-0.98, 0.98) as f32);
        }

        WavAudio::from_stereo(sample_rate, &left, &right)
    }

    /// Synthesizes a rich test PNG with structurally distinct geometry per variant
    /// (variant `true`: framed warm checkerboard; variant `false`: cool concentric rings & stripes).
    fn synthesize_test_png(width: u32, height: u32, warm_variant: bool) -> RgbaImage {
        let mut img = RgbaImage::new(width, height);
        let cx = width as f32 * 0.5;
        let cy = height as f32 * 0.5;
        for y in 0..height {
            for x in 0..width {
                let fx = x as f32 / width.max(1) as f32;
                let fy = y as f32 / height.max(1) as f32;
                let pixel = if warm_variant {
                    let in_rect = x > width / 5
                        && x < (width * 4) / 5
                        && y > height / 5
                        && y < (height * 4) / 5;
                    let checker = ((x / 8) + (y / 8)).is_multiple_of(2);
                    if in_rect && checker {
                        Rgba([225, 160, 75, 255])
                    } else if in_rect {
                        Rgba([140, 70, 45, 255])
                    } else {
                        Rgba([
                            (45.0 + 140.0 * fx) as u8,
                            (35.0 + 100.0 * fy) as u8,
                            (60.0 + 80.0 * (1.0 - fx)) as u8,
                            255,
                        ])
                    }
                } else {
                    let dx = x as f32 - cx;
                    let dy = y as f32 - cy;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let ring = ((dist / 6.0) as u32).is_multiple_of(2);
                    if ring && y > height / 3 {
                        Rgba([20, 210, 235, 255])
                    } else if (x + y * 2) % 16 < 5 {
                        Rgba([235, 240, 250, 255])
                    } else {
                        Rgba([18, 32, 96, 255])
                    }
                };
                img.put_pixel(x, y, pixel);
            }
        }
        img
    }

    #[test]
    fn test_wav_16bit_32bit_roundtrip_and_stft_perfect_reconstruction() {
        let dir = TempTestDir::new("wav_stft");
        let audio = synthesize_test_stereo_wav(16_000, false, 0.01);

        let wav16 = dir.path().join("test_16.wav");
        let wav32f = dir.path().join("test_32f.wav");
        let wav32i = dir.path().join("test_32i.wav");
        write_wav_pcm16(&wav16, &audio).expect("write 16-bit wav");
        write_wav_f32(&wav32f, &audio).expect("write 32-bit float wav");
        write_wav_pcm32(&wav32i, &audio).expect("write 32-bit pcm wav");

        let r16 = read_wav(&wav16).expect("read 16-bit wav");
        let r32f = read_wav(&wav32f).expect("read 32-bit float wav");
        let r32i = read_wav(&wav32i).expect("read 32-bit pcm wav");
        assert_eq!(r16.sample_rate, 16_000);
        assert_eq!(r16.channels, 2);
        assert_eq!(r16.frame_count(), audio.frame_count());
        assert_eq!(r32f.bits_per_sample, 32);
        assert_eq!(r32i.bits_per_sample, 32);

        let max_err_32f = audio
            .samples
            .iter()
            .zip(r32f.samples.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err_32f < 1e-6,
            "32-bit float roundtrip error {max_err_32f}"
        );

        // Verify COLA STFT -> Identity -> ISTFT achieves near machine precision reconstruction.
        let mono = audio.to_mono();
        let slice = &mono[..4096];
        let recon = stft_process_mono(slice, 512, 128, |_idx, _spec| {});
        assert_eq!(recon.len(), slice.len());
        let rms_err = (slice
            .iter()
            .zip(recon.iter())
            .map(|(a, b)| {
                let d = f64::from(a - b);
                d * d
            })
            .sum::<f64>()
            / slice.len() as f64)
            .sqrt();
        assert!(
            rms_err < 1e-5,
            "STFT reconstruction RMS error too high: {rms_err}"
        );
    }

    #[test]
    fn test_silero_vad_and_speaker_diarization_pipelines() {
        let dir = TempTestDir::new("vad_diar");
        let wav_path = dir.path().join("two_speakers.wav");
        let audio = synthesize_test_stereo_wav(48_000, false, 0.015);
        write_wav_pcm16(&wav_path, &audio).expect("write wav");

        // 1. silero-vad
        let vad_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "silero-vad".into(),
            input_path: Some(wav_path.clone()),
            output_path: None,
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("silero-vad execution");

        match vad_out {
            CoreAiExecutionOutput::VoiceActivity {
                model_id,
                duration_sec,
                segments,
            } => {
                assert_eq!(model_id, "silero-vad");
                assert!((duration_sec - 4.8).abs() < 0.05);
                assert_eq!(
                    segments.len(),
                    3,
                    "Expected 3 speech segments separated by silence gaps, got {segments:?}"
                );
                assert!(segments[0].start_sec >= 0.20 && segments[0].end_sec <= 1.75);
                assert!(segments[1].start_sec >= 1.90 && segments[1].end_sec <= 3.45);
                assert!(segments[2].start_sec >= 3.55 && segments[2].end_sec <= 4.80);
                for seg in &segments {
                    assert!(seg.probability >= 0.55, "Low VAD probability: {seg:?}");
                }
            }
            other => panic!("Expected VoiceActivity output, got {other:?}"),
        }

        // 2. speaker-diarization
        let diar_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "speaker-diarization".into(),
            input_path: Some(wav_path),
            output_path: None,
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("speaker-diarization execution");

        match diar_out {
            CoreAiExecutionOutput::SpeakerDiarization {
                model_id,
                speaker_count,
                turns,
                ..
            } => {
                assert_eq!(model_id, "speaker-diarization");
                assert_eq!(
                    speaker_count, 2,
                    "Expected 2 distinct speakers (S1 male 125Hz, S2 female 260Hz), got {turns:?}"
                );
                assert_eq!(turns.len(), 3, "Expected 3 speaker turns: {turns:?}");
                assert_eq!(turns[0].speaker_id, "S1");
                assert_eq!(turns[1].speaker_id, "S2");
                assert_eq!(
                    turns[2].speaker_id, "S1",
                    "Turn 3 should re-cluster with Speaker S1: {turns:?}"
                );
                assert!(turns[1].mean_pitch_hz > turns[0].mean_pitch_hz + 60.0);
            }
            other => panic!("Expected SpeakerDiarization output, got {other:?}"),
        }
    }

    #[test]
    fn test_dpdfnet2_48k_speech_denoise_reduces_noise_floor() {
        let dir = TempTestDir::new("denoise");
        let noisy_wav = dir.path().join("noisy_16k.wav");
        let clean_wav = dir.path().join("clean_48k.wav");
        // Write 16 kHz noisy speech so resampling -> 48 kHz + STFT Wiener denoising are both exercised!
        let audio = synthesize_test_stereo_wav(16_000, false, 0.045);
        write_wav_pcm16(&noisy_wav, &audio).expect("write noisy wav");

        let out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "dpdfnet2-48k".into(),
            input_path: Some(noisy_wav),
            output_path: Some(clean_wav.clone()),
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("dpdfnet2-48k execution");

        match out {
            CoreAiExecutionOutput::SpeechDenoised {
                model_id,
                output_wav,
                sample_rate,
                snr_improvement_db,
                ..
            } => {
                assert_eq!(model_id, "dpdfnet2-48k");
                assert_eq!(output_wav, clean_wav);
                assert_eq!(sample_rate, 48_000);
                assert!(clean_wav.exists(), "Denoised WAV must exist on disk");
                assert!(
                    snr_improvement_db >= 4.0,
                    "Expected significant noise suppression, got +{snr_improvement_db:.2} dB"
                );
                let denoised = read_wav(&clean_wav).expect("read denoised 48k wav");
                assert_eq!(denoised.sample_rate, 48_000);
                assert_eq!(denoised.channels, 2);

                // Verify noise-only region (0.05..0.30s) RMS dropped substantially vs input noise_amp (~0.026 RMS)
                let mono = denoised.to_mono();
                let quiet_slice = &mono[(48_000 * 5 / 100)..(48_000 * 30 / 100)];
                let quiet_rms = (quiet_slice
                    .iter()
                    .map(|&s| f64::from(s) * f64::from(s))
                    .sum::<f64>()
                    / quiet_slice.len() as f64)
                    .sqrt();
                assert!(
                    quiet_rms < 0.012,
                    "Quiet-region noise RMS should be suppressed (<0.012), got {quiet_rms:.4}"
                );
            }
            other => panic!("Expected SpeechDenoised output, got {other:?}"),
        }
    }

    #[test]
    fn test_uvr_mdx_vocal_separation_writes_both_stems() {
        let dir = TempTestDir::new("uvr_mdx");
        let mix_wav = dir.path().join("track_mix.wav");
        let stem_base = dir.path().join("separated_song.wav");
        let audio = synthesize_test_stereo_wav(48_000, true, 0.005);
        write_wav_pcm16(&mix_wav, &audio).expect("write stereo mix");

        let out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "uvr-mdx-voc-ft".into(),
            input_path: Some(mix_wav),
            output_path: Some(stem_base),
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("uvr-mdx-voc-ft execution");

        match out {
            CoreAiExecutionOutput::VocalSeparated {
                model_id,
                vocals_wav,
                instrumental_wav,
                sample_rate,
                vocal_energy_ratio,
                ..
            } => {
                assert_eq!(model_id, "uvr-mdx-voc-ft");
                assert_eq!(sample_rate, 48_000);
                assert!(
                    vocals_wav
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .ends_with("_vocals.wav")
                );
                assert!(
                    instrumental_wav
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .ends_with("_instrumental.wav")
                );
                assert!(vocals_wav.exists());
                assert!(instrumental_wav.exists());
                assert!(
                    vocal_energy_ratio > 0.05 && vocal_energy_ratio < 0.90,
                    "Expected balanced vocal/instrumental split, got ratio {vocal_energy_ratio}"
                );

                // Verify complementary energy conservation: vocals + instrumental ~= original mix!
                let voc = read_wav(&vocals_wav).expect("read vocals wav");
                let inst = read_wav(&instrumental_wav).expect("read instrumental wav");
                assert_eq!(voc.frame_count(), audio.frame_count());
                assert_eq!(inst.frame_count(), audio.frame_count());

                let mut err_sq = 0.0_f64;
                for i in 0..audio.samples.len() {
                    let sum = f64::from(voc.samples[i] + inst.samples[i]);
                    let diff = sum - f64::from(audio.samples[i]);
                    err_sq += diff * diff;
                }
                let recon_rms = (err_sq / audio.samples.len() as f64).sqrt();
                assert!(
                    recon_rms < 0.002,
                    "Vocals + Instrumental should closely reconstruct original mix (RMS={recon_rms})"
                );
            }
            other => panic!("Expected VocalSeparated output, got {other:?}"),
        }
    }

    #[test]
    fn test_asr_sensevoice_cohere_and_align_multilingual_qwen3_80ms() {
        let dir = TempTestDir::new("asr_align");
        let wav_path = dir.path().join("speech.wav");
        let audio = synthesize_test_stereo_wav(16_000, false, 0.01);
        write_wav_pcm16(&wav_path, &audio).expect("write speech wav");

        // 1. sensevoice-small-int8 with non-destructive percentage ITN + token-boundary filler removal
        let sv_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "sensevoice-small-int8".into(),
            input_path: Some(wav_path.clone()),
            output_path: None,
            text_prompt: Some("嗯，Viva 千万别错过，进度百分之五十，十分精彩".into()),
            language: Some("zh-CN".into()),
            custom_coreai_bundle: None,
        })
        .expect("sensevoice execution");

        match sv_out {
            CoreAiExecutionOutput::Transcript {
                model_id,
                transcript,
            } => {
                assert_eq!(model_id, "sensevoice-small-int8");
                assert_eq!(transcript.style, TranscriptStyle::Clean);
                assert!(transcript.itn_applied);
                assert!(!transcript.segments.is_empty());
                assert!(!transcript.words.is_empty());
                let joined_words: String = transcript
                    .words
                    .iter()
                    .map(|w| w.text.as_str())
                    .collect::<Vec<_>>()
                    .join("");
                assert!(
                    joined_words.contains("千万别错过"),
                    "Non-destructive ITN must keep 千万别错过 intact: {joined_words}"
                );
                assert!(
                    joined_words.contains("十分精彩"),
                    "Non-destructive ITN must keep 十分精彩 intact: {joined_words}"
                );
                assert!(
                    joined_words.contains("50%"),
                    "Unambiguous explicit percentage 百分之五十 must normalize to 50%: {joined_words}"
                );
                assert!(
                    !joined_words.contains('嗯'),
                    "Clean mode must strip standalone filler '嗯'"
                );
            }
            other => panic!("Expected Transcript output, got {other:?}"),
        }

        // 2. cohere-transcribe-2-nano-onnx defaults to Verbatim (keeps fillers!)
        let cohere_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "cohere-transcribe-2-nano-onnx".into(),
            input_path: Some(wav_path.clone()),
            output_path: None,
            text_prompt: Some("um hello forty six CoreAI models".into()),
            language: Some("en-US".into()),
            custom_coreai_bundle: None,
        })
        .expect("cohere verbatim execution");

        match cohere_out {
            CoreAiExecutionOutput::Transcript { transcript, .. } => {
                assert_eq!(transcript.style, TranscriptStyle::Verbatim);
                assert!(
                    transcript
                        .words
                        .iter()
                        .any(|w| w.text.eq_ignore_ascii_case("um")),
                    "Verbatim mode must preserve filler 'um': {:?}",
                    transcript.words
                );
            }
            other => panic!("Expected Transcript output, got {other:?}"),
        }

        // 3. align-multilingual-qwen3 enforces exact 80ms step resolution!
        let align_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "align-multilingual-qwen3".into(),
            input_path: Some(wav_path),
            output_path: None,
            text_prompt: Some("Viva 原生 CoreAI forty six models".into()),
            language: Some("zh-CN".into()),
            custom_coreai_bundle: None,
        })
        .expect("align-multilingual-qwen3 execution");

        match align_out {
            CoreAiExecutionOutput::Transcript {
                model_id,
                transcript,
            } => {
                assert_eq!(model_id, "align-multilingual-qwen3");
                assert_eq!(transcript.step_resolution_ms, 80);
                assert!(transcript.words.len() >= 6);
                let mut prev_start = -1.0_f64;
                for w in &transcript.words {
                    let start_ms = (w.start_sec * 1000.0).round() as i64;
                    let end_ms = (w.end_sec * 1000.0).round() as i64;
                    assert_eq!(
                        start_ms % 80,
                        0,
                        "Word start {}ms not quantized to 80ms grid ({w:?})",
                        start_ms
                    );
                    assert_eq!(
                        end_ms % 80,
                        0,
                        "Word end {}ms not quantized to 80ms grid ({w:?})",
                        end_ms
                    );
                    assert!(w.start_sec >= prev_start);
                    assert!(w.end_sec >= w.start_sec);
                    prev_start = w.start_sec;
                }
            }
            other => panic!("Expected Transcript output, got {other:?}"),
        }
    }

    #[test]
    fn test_real_esrgan_x4_sface_and_intern_decision_vision_pipelines() {
        let dir = TempTestDir::new("vision_all");
        let img_a_path = dir.path().join("scene_warm.png");
        let img_b_path = dir.path().join("scene_cool.png");
        let upscaled_path = dir.path().join("scene_warm_x4.png");

        let img_a = synthesize_test_png(64, 48, true);
        let img_b = synthesize_test_png(64, 48, false);
        img_a.save(&img_a_path).expect("save warm png");
        img_b.save(&img_b_path).expect("save cool png");

        // 1. real-esrgan-x4 4x super-resolution
        let sr_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "real-esrgan-x4".into(),
            input_path: Some(img_a_path.clone()),
            output_path: Some(upscaled_path.clone()),
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("real-esrgan-x4 execution");

        match sr_out {
            CoreAiExecutionOutput::SuperResolution {
                model_id,
                input_width,
                input_height,
                output_width,
                output_height,
                output_path,
            } => {
                assert_eq!(model_id, "real-esrgan-x4");
                assert_eq!((input_width, input_height), (64, 48));
                assert_eq!((output_width, output_height), (256, 192));
                assert_eq!(output_path, upscaled_path);
                let loaded = image::open(&upscaled_path).expect("open upscaled png");
                assert_eq!(loaded.width(), 256);
                assert_eq!(loaded.height(), 192);
            }
            other => panic!("Expected SuperResolution output, got {other:?}"),
        }

        // 2. sface FaceRecognition pipeline + persistent cross-image FeaturePrint clustering
        let sface_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "sface".into(),
            input_path: Some(img_a_path.clone()),
            output_path: None,
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("sface execution");
        assert!(matches!(
            sface_out,
            CoreAiExecutionOutput::FaceRecognition { ref model_id, .. } if model_id == "sface"
        ));

        // Prove real Apple Vision ANE FeaturePrint cosine similarity assigns persistent person_1 / person_2 IDs
        let mut face_reg = FaceEntityRegistry::new(0.85);
        let (id1, sim1, new1, dim1) = face_reg.recognize_crop(&img_a).expect("crop 1");
        let (id2, sim2, new2, dim2) = face_reg.recognize_crop(&img_a).expect("crop 2 (same)");
        let (id3, _sim3, new3, dim3) = face_reg.recognize_crop(&img_b).expect("crop 3 (distinct)");
        assert_eq!(id1, "person_1");
        assert!(new1);
        assert!(dim1 > 0 && dim1 == dim2 && dim2 == dim3);
        assert_eq!(id2, "person_1");
        assert!(!new2);
        assert!(sim1 >= 0.99 && sim2 >= 0.99);
        assert_eq!(
            id3, "person_2",
            "Distinct visual crop should register person_2"
        );
        assert!(new3);

        // 3. intern-decision-2b-mlx4 grounded visual telemetry & shot-quality decision report
        let vis_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "intern-decision-2b-mlx4".into(),
            input_path: Some(img_a_path),
            output_path: None,
            text_prompt: Some("Evaluate whether this shot is sharp and balanced.".into()),
            language: Some("en-US".into()),
            custom_coreai_bundle: None,
        })
        .expect("intern-decision-2b-mlx4 execution");

        match vis_out {
            CoreAiExecutionOutput::VisualReport {
                model_id,
                reply,
                telemetry,
                quality_score,
                decision,
                grounded_report,
            } => {
                assert_eq!(model_id, "intern-decision-2b-mlx4");
                assert_eq!((telemetry.width, telemetry.height), (64, 48));
                assert!(
                    telemetry.feature_print_dim > 0,
                    "Expected real ANE Vision FeaturePrint"
                );
                assert!(telemetry.sharpness_score > 0.1);
                assert!(quality_score > 0.0 && quality_score <= 1.0);
                assert!(["keep", "review", "reject"].contains(&decision.as_str()));
                assert!(grounded_report.contains("64x48"));
                assert!(reply.text.as_deref().is_some_and(|t| !t.is_empty()));
            }
            other => panic!("Expected VisualReport output, got {other:?}"),
        }
    }

    #[test]
    fn test_asset_registry_sha256_verification_and_specialization_cache() {
        let dir = TempTestDir::new("asset_reg");
        let reg = CoreAiAssetRegistry::new(dir.path());
        let model_id = "sensevoice-small-int8";
        let bundle_dir = dir.path().join(model_id).join("model.mlmodelc");
        fs::create_dir_all(&bundle_dir).expect("create fake mlmodelc dir");
        fs::write(
            bundle_dir.join("metadata.json"),
            b"{\"name\":\"sensevoice\"}",
        )
        .unwrap();
        fs::write(bundle_dir.join("weights.bin"), b"\x01\x02\x03\x04coreai").unwrap();

        let located = reg.locate_bundle(model_id).expect("locate bundle");
        assert_eq!(located.as_deref(), Some(bundle_dir.as_path()));

        let digest = compute_asset_sha256(&bundle_dir).expect("compute dir sha256");
        assert_eq!(digest.len(), 64);
        reg.write_expected_digest(model_id, &digest)
            .expect("write sha256.txt");

        let rec1 = reg
            .inspect_and_specialize_cached(model_id, None, None)
            .expect("first inspect");
        assert!(rec1.digest_verified);
        assert_eq!(rec1.sha256, digest);
        assert_eq!(rec1.bundle_kind, "mlmodelc");
        assert!(
            !rec1.inspection.specialized,
            "fake mlmodelc bundle should not specialize"
        );

        // Failed specialization (specialized == false) must NOT be persisted to specialization_cache.json
        assert!(
            reg.load_cached_specialization(model_id).is_none(),
            "failed specialization must not pollute disk cache"
        );
        let rec2 = reg
            .inspect_and_specialize_cached(model_id, None, None)
            .expect("second inspect");
        assert!(rec2.digest_verified);
        assert!(!rec2.inspection.specialized);
        assert!(reg.load_cached_specialization(model_id).is_none());

        // Tampering with bundle weights triggers SHA-256 verification failure!
        fs::write(bundle_dir.join("weights.bin"), b"\xFF\xFFtampered").unwrap();
        let err = reg.inspect_and_specialize_cached(model_id, None, None);
        assert!(
            err.is_err(),
            "Tampered bundle must fail SHA-256 verification"
        );
    }

    #[test]
    fn test_execute_into_media_map_transitions_three_valued_logic() {
        let dir = TempTestDir::new("media_map_auto");
        let wav_path = dir.path().join("clip_aroll.wav");
        let img_path = dir.path().join("clip_frame.png");
        let audio = synthesize_test_stereo_wav(16_000, false, 0.01);
        write_wav_pcm16(&wav_path, &audio).expect("write wav");
        synthesize_test_png(64, 48, true)
            .save(&img_path)
            .expect("save png");

        let mut map = MediaMap::default();
        map.assets.insert(
            "clip-audio".into(),
            MediaAssetEntry {
                asset_id: "clip-audio".into(),
                display_name: "clip_aroll.wav".into(),
                media_path: wav_path.to_string_lossy().to_string(),
                duration_sec: 4.8,
                width: None,
                height: None,
                words: Vec::new(),
                analyzed_spans: Vec::new(),
                issued_receipts: HashSet::new(),
            },
        );
        map.assets.insert(
            "clip-img".into(),
            MediaAssetEntry {
                asset_id: "clip-img".into(),
                display_name: "clip_frame.png".into(),
                media_path: img_path.to_string_lossy().to_string(),
                duration_sec: 1.0,
                width: None,
                height: None,
                words: Vec::new(),
                analyzed_spans: Vec::new(),
                issued_receipts: HashSet::new(),
            },
        );

        // Before execution, querying clip-audio transcript MUST be Unknown (unanalyzed gap)
        let before = map.query(&MediaMapQuery {
            asset_id: Some("clip-audio".into()),
            analysis_key: Some("speech.transcript".into()),
            text_contains: Some("CoreAI".into()),
            include_candidates_from_unknown: false,
        });
        assert_eq!(before.truth, TruthValue::Unknown);
        assert!(!before.gaps.is_empty());

        // Execute sensevoice-small-int8 automatically into MediaMap
        CoreAiRuntime::execute_into_media_map(
            &mut map,
            "clip-audio",
            &CoreAiExecutionRequest {
                model_id: "sensevoice-small-int8".into(),
                input_path: None, // auto-resolved from MediaAssetEntry.media_path!
                output_path: None,
                text_prompt: Some("Viva 原生 CoreAI 四十六个模型".into()),
                language: Some("zh-CN".into()),
                custom_coreai_bundle: None,
            },
        )
        .expect("execute ASR into media map");

        let asset = map.assets.get("clip-audio").unwrap();
        assert!(!asset.words.is_empty(), "WordTimestamps must be populated");
        assert!(
            asset
                .analyzed_spans
                .iter()
                .any(|s| s.analysis_key == "speech.transcript" && s.continuous)
        );

        let after_hit = map.query(&MediaMapQuery {
            asset_id: Some("clip-audio".into()),
            analysis_key: Some("speech.transcript".into()),
            text_contains: Some("CoreAI".into()),
            include_candidates_from_unknown: false,
        });
        assert_eq!(after_hit.truth, TruthValue::ProvenTrue);
        assert!(after_hit.gaps.is_empty());

        let after_miss = map.query(&MediaMapQuery {
            asset_id: Some("clip-audio".into()),
            analysis_key: Some("speech.transcript".into()),
            text_contains: Some("Electron".into()),
            include_candidates_from_unknown: false,
        });
        assert_eq!(after_miss.truth, TruthValue::ProvenFalse);
        assert!(after_miss.gaps.is_empty());

        // Execute intern-decision-2b-mlx4 into MediaMap and verify viewing receipt was issued!
        CoreAiRuntime::execute_into_media_map(
            &mut map,
            "clip-img",
            &CoreAiExecutionRequest {
                model_id: "intern-decision-2b-mlx4".into(),
                input_path: None,
                output_path: None,
                text_prompt: None,
                language: None,
                custom_coreai_bundle: None,
            },
        )
        .expect("execute visual decision into media map");

        let img_asset = map.assets.get("clip-img").unwrap();
        assert_eq!((img_asset.width, img_asset.height), (Some(64), Some(48)));
        assert!(!img_asset.issued_receipts.is_empty());
        let vis_q = map.query(&MediaMapQuery {
            asset_id: Some("clip-img".into()),
            analysis_key: Some("visual.decision".into()),
            text_contains: Some("64x48".into()),
            include_candidates_from_unknown: false,
        });
        assert_eq!(vis_q.truth, TruthValue::ProvenTrue);
    }

    #[test]
    fn test_beat_this_spectral_flux_tempo_tracker() {
        let dir = TempTestDir::new("beat_this");
        let wav_path = dir.path().join("kick_120bpm.wav");
        let sr = 16_000u32;
        let dur_sec = 4.0_f64;
        let total = (dur_sec * f64::from(sr)) as usize;
        let mut mono = vec![0.0_f32; total];

        // Synthesize decaying kick drum hits every 0.50s (exact 120 BPM)
        for beat_idx in 0..8 {
            let start_sample = (beat_idx as f64 * 0.5 * f64::from(sr)) as usize;
            for k in 0..2400 {
                if start_sample + k >= total {
                    break;
                }
                let t = k as f64 / f64::from(sr);
                let freq = 140.0 * (-t * 18.0).exp() + 52.0;
                let env = (-t * 22.0).exp();
                mono[start_sample + k] += (0.85 * env * (2.0 * PI * freq * t).sin()) as f32;
            }
        }
        write_wav_pcm16(&wav_path, &WavAudio::from_mono(sr, &mono)).expect("write beat wav");

        let out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "beat-this".into(),
            input_path: Some(wav_path),
            output_path: None,
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("beat-this execution");

        match out {
            CoreAiExecutionOutput::BeatAnalysis {
                model_id,
                estimated_bpm,
                beats_sec,
                downbeats_sec,
            } => {
                assert_eq!(model_id, "beat-this");
                assert!(
                    (estimated_bpm - 120.0).abs() <= 4.0,
                    "Expected ~120 BPM, got {estimated_bpm}"
                );
                assert!(
                    beats_sec.len() >= 6,
                    "Expected >= 6 detected beats, got {beats_sec:?}"
                );
                assert!(
                    !downbeats_sec.is_empty(),
                    "Expected non-empty downbeats_sec alongside beats_sec"
                );
                for db in &downbeats_sec {
                    assert!(
                        beats_sec.contains(db),
                        "Every downbeat {db} must belong to beats_sec"
                    );
                }
            }
            other => panic!("Expected BeatAnalysis output, got {other:?}"),
        }
    }

    #[test]
    fn test_all_asr_align_upscale_and_vlm_variants_have_no_hardware_fallback() {
        let dir = TempTestDir::new("all_variants");
        let wav_path = dir.path().join("voice.wav");
        let img_path = dir.path().join("frame.png");
        write_wav_pcm16(&wav_path, &synthesize_test_stereo_wav(16_000, false, 0.01))
            .expect("write wav");
        synthesize_test_png(32, 24, true)
            .save(&img_path)
            .expect("save png");

        // All 5 ASR models + all 6 WordAlignment models -> must return Transcript (never HardwareStatus)
        for model_id in [
            "sensevoice-small-int8",
            "funasr-nano-int8",
            "cohere-transcribe-2-nano-onnx",
            "whisper-large-v3-turbo-int8",
            "whisper-small-int8",
            "align-en-wav2vec2",
            "align-en-wav2vec2-onnx",
            "align-zh-wav2vec2",
            "align-zh-wav2vec2-onnx",
            "align-multilingual-qwen3",
            "align-multilingual-qwen3-onnx",
        ] {
            let out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
                model_id: model_id.into(),
                input_path: Some(wav_path.clone()),
                output_path: None,
                text_prompt: None, // pure audio-only acoustic syllable segmentation too!
                language: Some("zh-CN".into()),
                custom_coreai_bundle: None,
            })
            .unwrap_or_else(|e| panic!("Model {model_id} failed: {e}"));
            match out {
                CoreAiExecutionOutput::Transcript { transcript, .. } => {
                    assert!(
                        !transcript.segments.is_empty(),
                        "{model_id} produced empty segments"
                    );
                    assert!(
                        !transcript.words.is_empty(),
                        "{model_id} produced empty words"
                    );
                }
                other => panic!("Model {model_id} must return Transcript, got {other:?}"),
            }
        }

        // Second SuperResolution variant realesr-general-x4v3
        let sr2_out = dir.path().join("frame_v3_x4.png");
        let sr2 = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "realesr-general-x4v3".into(),
            input_path: Some(img_path.clone()),
            output_path: Some(sr2_out.clone()),
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("realesr-general-x4v3");
        match sr2 {
            CoreAiExecutionOutput::SuperResolution {
                output_width,
                output_height,
                ..
            } => {
                assert_eq!((output_width, output_height), (128, 96));
                assert!(sr2_out.exists());
            }
            other => panic!("Expected SuperResolution, got {other:?}"),
        }

        // VisualDescription variant qwen3-5-2b-mlx4
        let desc = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "qwen3-5-2b-mlx4".into(),
            input_path: Some(img_path),
            output_path: None,
            text_prompt: None,
            language: Some("zh-CN".into()),
            custom_coreai_bundle: None,
        })
        .expect("qwen3-5-2b-mlx4");
        match desc {
            CoreAiExecutionOutput::VisualReport {
                grounded_report,
                telemetry,
                ..
            } => {
                assert_eq!((telemetry.width, telemetry.height), (32, 24));
                assert!(grounded_report.contains("qwen3-5-2b-mlx4"));
            }
            other => panic!("Expected VisualReport, got {other:?}"),
        }
    }

    fn synthesize_voiced_harmonic_reference(
        sample_rate: u32,
        duration_sec: f64,
        f0_hz: f64,
        formants: &[(f64, f64)],
    ) -> WavAudio {
        let frames = (duration_sec * f64::from(sample_rate)).round() as usize;
        let mut mono = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f64 / f64::from(sample_rate);
            // Smooth syllable modulation with brief silence margins at start/end
            let gate = if t < 0.1 || t > duration_sec - 0.1 {
                0.0
            } else {
                0.65 + 0.35 * (2.0 * PI * 3.5 * t).sin().powi(2)
            };
            let mut sum = 0.0_f64;
            for h in 1..=16 {
                let freq = f0_hz * h as f64;
                if freq > 4800.0 {
                    break;
                }
                let mut weight = 0.18 / (h as f64).powf(0.75);
                for &(fc, bw) in formants {
                    let d = (freq - fc) / bw;
                    weight += 0.95 / (1.0 + d * d);
                }
                sum += weight * (2.0 * PI * freq * t).sin();
            }
            mono.push((sum * gate * 0.14).clamp(-0.95, 0.95) as f32);
        }
        WavAudio::from_mono(sample_rate, &mono)
    }

    #[test]
    fn test_unprompted_mandarin_asr_sensevoice_and_qwen3_80ms_real_speech() {
        let dir = TempTestDir::new("real_asr_zh");
        let wav_path = dir.path().join("mandarin_tts.wav");
        let frames = viva_apple_sys::tts_synthesize_to_wav(
            "欢迎使用纯原生视频剪辑工作台",
            "zh-CN",
            &wav_path,
        )
        .expect("tts_synthesize_to_wav Mandarin failed");
        assert!(frames > 1000, "Expected synthesized Mandarin speech frames");

        // 1. sensevoice-small-int8 with text_prompt: None -> real Chinese ASR, zero syl_ tokens!
        let sv_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "sensevoice-small-int8".into(),
            input_path: Some(wav_path.clone()),
            output_path: None,
            text_prompt: None,
            language: Some("zh-CN".into()),
            custom_coreai_bundle: None,
        })
        .expect("sensevoice-small-int8 unprompted ASR failed");

        match sv_out {
            CoreAiExecutionOutput::Transcript {
                model_id,
                transcript,
            } => {
                assert_eq!(model_id, "sensevoice-small-int8");
                assert_eq!(transcript.step_resolution_ms, 20);
                assert!(
                    !transcript.segments.is_empty(),
                    "Expected recognized Mandarin segments"
                );
                assert!(
                    !transcript.words.is_empty(),
                    "Expected recognized Mandarin words"
                );
                let full_seg_text: String = transcript
                    .segments
                    .iter()
                    .map(|s| s.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                let full_word_text: String = transcript
                    .words
                    .iter()
                    .map(|w| w.text.as_str())
                    .collect::<Vec<_>>()
                    .join("");
                assert!(
                    full_seg_text.contains("欢迎")
                        || full_seg_text.contains("视频")
                        || full_seg_text.contains("剪辑")
                        || full_word_text.contains("欢迎")
                        || full_word_text.contains("视频")
                        || full_word_text.contains("剪辑"),
                    "Expected real Mandarin characters (欢迎/视频/剪辑), got segs='{full_seg_text}', words='{full_word_text}'"
                );
                assert!(
                    transcript.words.iter().all(|w| !w.text.starts_with("syl_")),
                    "Must emit zero synthetic 'syl_' tokens on real speech: {:?}",
                    transcript.words
                );
                assert!(
                    transcript
                        .segments
                        .iter()
                        .all(|s| !s.text.contains("syllables")),
                    "Segments must contain real ASR text, got {:?}",
                    transcript.segments
                );
                let mut prev_start = -1.0_f64;
                for w in &transcript.words {
                    let s_ms = (w.start_sec * 1000.0).round() as i64;
                    let e_ms = (w.end_sec * 1000.0).round() as i64;
                    assert_eq!(s_ms % 20, 0, "Word start {s_ms}ms not on 20ms grid: {w:?}");
                    assert_eq!(e_ms % 20, 0, "Word end {e_ms}ms not on 20ms grid: {w:?}");
                    assert!(w.start_sec >= prev_start);
                    assert!(w.end_sec > w.start_sec);
                    prev_start = w.start_sec;
                }
            }
            other => panic!("Expected Transcript output, got {other:?}"),
        }

        // 2. align-multilingual-qwen3 with text_prompt: None -> 80ms quantized real Chinese timestamps!
        let align_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "align-multilingual-qwen3".into(),
            input_path: Some(wav_path),
            output_path: None,
            text_prompt: None,
            language: Some("zh-CN".into()),
            custom_coreai_bundle: None,
        })
        .expect("align-multilingual-qwen3 unprompted alignment failed");

        match align_out {
            CoreAiExecutionOutput::Transcript {
                model_id,
                transcript,
            } => {
                assert_eq!(model_id, "align-multilingual-qwen3");
                assert_eq!(transcript.step_resolution_ms, 80);
                assert!(
                    !transcript.words.is_empty(),
                    "Expected real Chinese words from align-multilingual-qwen3"
                );
                let full_text: String = transcript
                    .segments
                    .iter()
                    .map(|s| s.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                assert!(
                    full_text.contains("欢迎")
                        || full_text.contains("视频")
                        || full_text.contains("剪辑"),
                    "Expected real Mandarin words from align-multilingual-qwen3, got '{full_text}'"
                );
                assert!(
                    transcript.words.iter().all(|w| !w.text.starts_with("syl_")),
                    "align-multilingual-qwen3 must emit zero 'syl_' tokens: {:?}",
                    transcript.words
                );
                let mut prev_start = -1.0_f64;
                for w in &transcript.words {
                    let s_ms = (w.start_sec * 1000.0).round() as i64;
                    let e_ms = (w.end_sec * 1000.0).round() as i64;
                    assert_eq!(s_ms % 80, 0, "Word start {s_ms}ms not on 80ms grid: {w:?}");
                    assert_eq!(e_ms % 80, 0, "Word end {e_ms}ms not on 80ms grid: {w:?}");
                    assert!(w.start_sec >= prev_start);
                    assert!(w.end_sec > w.start_sec);
                    prev_start = w.start_sec;
                }
            }
            other => panic!("Expected Transcript output, got {other:?}"),
        }
    }

    #[test]
    fn test_voice_cloning_qwen3_tts_pitch_and_timbre_transfer() {
        let dir = TempTestDir::new("voice_clone");
        let ref_low_path = dir.path().join("ref_low_115hz.wav");
        let ref_high_path = dir.path().join("ref_high_230hz.wav");
        let baseline_path = dir.path().join("baseline_tts.wav");
        let cloned_low_path = dir.path().join("cloned_low.wav");
        let cloned_high_path = dir.path().join("cloned_high.wav");

        let ref_low = synthesize_voiced_harmonic_reference(
            24_000,
            2.2,
            115.0,
            &[(450.0, 130.0), (1080.0, 210.0), (2250.0, 310.0)],
        );
        let ref_high = synthesize_voiced_harmonic_reference(
            24_000,
            2.2,
            230.0,
            &[(780.0, 175.0), (2320.0, 260.0), (3300.0, 360.0)],
        );
        write_wav_pcm16(&ref_low_path, &ref_low).expect("write ref_low");
        write_wav_pcm16(&ref_high_path, &ref_high).expect("write ref_high");

        let prompt = "欢迎使用纯原生视频剪辑工作台";
        let base_frames = viva_apple_sys::tts_synthesize_to_wav(prompt, "zh-CN", &baseline_path)
            .expect("baseline TTS failed");
        assert!(base_frames > 1000);
        let base_profile = analyze_reference_voice(&baseline_path).expect("analyze baseline TTS");

        let low_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "qwen3-tts-0-6b-base-mlx8".into(),
            input_path: Some(ref_low_path),
            output_path: Some(cloned_low_path.clone()),
            text_prompt: Some(prompt.into()),
            language: Some("zh-CN".into()),
            custom_coreai_bundle: None,
        })
        .expect("voice cloning (low F0) failed");

        let (low_ref_prof, low_frames) = match low_out {
            CoreAiExecutionOutput::VoiceCloned {
                model_id,
                output_wav,
                frames_written,
                reference_profile,
            } => {
                assert_eq!(model_id, "qwen3-tts-0-6b-base-mlx8");
                assert_eq!(output_wav, cloned_low_path);
                assert!(frames_written > 1000);
                (reference_profile, frames_written)
            }
            other => panic!("Expected VoiceCloned output, got {other:?}"),
        };

        let high_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "qwen3-tts-0-6b-base-mlx8".into(),
            input_path: Some(ref_high_path),
            output_path: Some(cloned_high_path.clone()),
            text_prompt: Some(prompt.into()),
            language: Some("zh-CN".into()),
            custom_coreai_bundle: None,
        })
        .expect("voice cloning (high F0) failed");

        let (high_ref_prof, high_frames) = match high_out {
            CoreAiExecutionOutput::VoiceCloned {
                model_id,
                output_wav,
                frames_written,
                reference_profile,
            } => {
                assert_eq!(model_id, "qwen3-tts-0-6b-base-mlx8");
                assert_eq!(output_wav, cloned_high_path);
                assert!(frames_written > 1000);
                (reference_profile, frames_written)
            }
            other => panic!("Expected VoiceCloned output, got {other:?}"),
        };

        assert!(
            (low_ref_prof.mean_pitch_hz - 115.0).abs() < 12.0,
            "Expected low ref F0 ~115 Hz, got {}",
            low_ref_prof.mean_pitch_hz
        );
        assert!(
            (high_ref_prof.mean_pitch_hz - 230.0).abs() < 18.0,
            "Expected high ref F0 ~230 Hz, got {}",
            high_ref_prof.mean_pitch_hz
        );

        let cloned_low_prof =
            analyze_reference_voice(&cloned_low_path).expect("analyze cloned_low");
        let cloned_high_prof =
            analyze_reference_voice(&cloned_high_path).expect("analyze cloned_high");

        // Duration must stay natural (same frame count as baseline synthesized speech).
        assert!(
            (cloned_low_prof.duration_sec - base_profile.duration_sec).abs() < 0.08,
            "Cloned low duration {}s drifted from baseline {}s (frames={low_frames})",
            cloned_low_prof.duration_sec,
            base_profile.duration_sec
        );
        assert!(
            (cloned_high_prof.duration_sec - base_profile.duration_sec).abs() < 0.08,
            "Cloned high duration {}s drifted from baseline {}s (frames={high_frames})",
            cloned_high_prof.duration_sec,
            base_profile.duration_sec
        );

        // Fundamental pitch must genuinely shift toward the reference speaker F0!
        assert!(
            cloned_high_prof.mean_pitch_hz > cloned_low_prof.mean_pitch_hz + 35.0,
            "Expected cloned high F0 ({:.1} Hz) > cloned low F0 ({:.1} Hz) + 35 Hz (baseline={:.1} Hz, ref_low={:.1} Hz, ref_high={:.1} Hz)",
            cloned_high_prof.mean_pitch_hz,
            cloned_low_prof.mean_pitch_hz,
            base_profile.mean_pitch_hz,
            low_ref_prof.mean_pitch_hz,
            high_ref_prof.mean_pitch_hz
        );

        // Verify whichever reference is farther from baseline moved strictly closer to its target F0.
        let low_err_before = (base_profile.mean_pitch_hz - low_ref_prof.mean_pitch_hz).abs();
        let low_err_after = (cloned_low_prof.mean_pitch_hz - low_ref_prof.mean_pitch_hz).abs();
        let high_err_before = (base_profile.mean_pitch_hz - high_ref_prof.mean_pitch_hz).abs();
        let high_err_after = (cloned_high_prof.mean_pitch_hz - high_ref_prof.mean_pitch_hz).abs();
        assert!(
            low_err_after < low_err_before || high_err_after < high_err_before,
            "Cloned pitch did not move toward reference F0: base={:.1}, low_out={:.1} (ref {:.1}), high_out={:.1} (ref {:.1})",
            base_profile.mean_pitch_hz,
            cloned_low_prof.mean_pitch_hz,
            low_ref_prof.mean_pitch_hz,
            cloned_high_prof.mean_pitch_hz,
            high_ref_prof.mean_pitch_hz
        );
    }

    #[test]
    fn test_load_audio_any_container_extracts_m4a_container_for_audio_pipelines() {
        let dir = TempTestDir::new("container_extract");
        let src_wav = dir.path().join("source.wav");
        let m4a_path = dir.path().join("source.m4a");
        let denoised_wav = dir.path().join("source_denoised.wav");

        let audio = synthesize_test_stereo_wav(48_000, false, 0.02);
        write_wav_pcm16(&src_wav, &audio).expect("write src wav");

        let status = std::process::Command::new("/usr/bin/afconvert")
            .args([
                "-f",
                "m4af",
                "-d",
                "aac",
                src_wav.to_str().unwrap(),
                m4a_path.to_str().unwrap(),
            ])
            .status()
            .expect("invoke macOS afconvert");
        assert!(status.success(), "afconvert to m4a failed");
        assert!(m4a_path.exists());

        // Plain read_wav must reject the AAC/M4A container, while load_audio_any_container extracts it!
        assert!(
            read_wav(&m4a_path).is_err(),
            "read_wav must reject non-RIFF M4A container"
        );
        let loaded = load_audio_any_container(&m4a_path).expect("load_audio_any_container on m4a");
        assert_eq!(loaded.sample_rate, 48_000);
        assert!((loaded.duration_sec() - audio.duration_sec()).abs() < 0.15);

        // Verify CoreAI audio models accept .m4a directly without caller pre-extraction!
        let vad = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "silero-vad".into(),
            input_path: Some(m4a_path.clone()),
            output_path: None,
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("silero-vad on m4a");
        assert!(matches!(
            vad,
            CoreAiExecutionOutput::VoiceActivity { ref segments, .. } if !segments.is_empty()
        ));

        let diar = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "speaker-diarization".into(),
            input_path: Some(m4a_path.clone()),
            output_path: None,
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("speaker-diarization on m4a");
        assert!(matches!(
            diar,
            CoreAiExecutionOutput::SpeakerDiarization { speaker_count, .. } if speaker_count >= 2
        ));

        let denoise = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "dpdfnet2-48k".into(),
            input_path: Some(m4a_path.clone()),
            output_path: Some(denoised_wav.clone()),
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("dpdfnet2-48k on m4a");
        assert!(matches!(
            denoise,
            CoreAiExecutionOutput::SpeechDenoised {
                sample_rate: 48_000,
                ..
            }
        ));
        assert!(denoised_wav.exists());

        // Also test unprompted ASR directly on an .m4a container holding real Mandarin speech!
        let zh_wav = dir.path().join("zh_src.wav");
        let zh_m4a = dir.path().join("zh_src.m4a");
        viva_apple_sys::tts_synthesize_to_wav("欢迎使用纯原生视频剪辑工作台", "zh-CN", &zh_wav)
            .expect("tts zh");
        let zh_status = std::process::Command::new("/usr/bin/afconvert")
            .args([
                "-f",
                "m4af",
                "-d",
                "aac",
                zh_wav.to_str().unwrap(),
                zh_m4a.to_str().unwrap(),
            ])
            .status()
            .expect("afconvert zh m4a");
        assert!(zh_status.success());

        let m4a_asr = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "sensevoice-small-int8".into(),
            input_path: Some(zh_m4a),
            output_path: None,
            text_prompt: None,
            language: Some("zh-CN".into()),
            custom_coreai_bundle: None,
        })
        .expect("sensevoice-small-int8 on m4a");
        match m4a_asr {
            CoreAiExecutionOutput::Transcript { transcript, .. } => {
                let text: String = transcript
                    .segments
                    .iter()
                    .map(|s| s.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                assert!(
                    text.contains("欢迎") || text.contains("视频") || text.contains("剪辑"),
                    "Expected real Mandarin recognition directly from .m4a container, got '{text}'"
                );
                assert!(transcript.words.iter().all(|w| !w.text.starts_with("syl_")));
            }
            other => panic!("Expected Transcript output from .m4a, got {other:?}"),
        }
    }

    #[test]
    fn test_issue21_primary_native_operators_aliases_deprecation_and_full_embeddings() {
        let cat = global_model_catalog();
        assert_eq!(PRIMARY_NATIVE_OPERATOR_IDS.len(), 10);
        assert_eq!(cat.primary_operators().len(), 10);
        assert_eq!(cat.len(), 46);
        assert_eq!(ALL_46_MODEL_IDS.len(), 46);

        for &op_id in PRIMARY_NATIVE_OPERATOR_IDS {
            let spec = cat
                .get(op_id)
                .unwrap_or_else(|| panic!("Missing canonical operator {op_id}"));
            assert!(!spec.is_legacy_alias);
            assert!(spec.zero_download_system_ready);
            assert_eq!(spec.canonical_operator_id.as_deref(), Some(op_id));
            assert_eq!(cat.resolve_operator_id(op_id), Some(op_id));
        }

        // Secondary canonical audio aliases & all 46 legacy IDs resolve transparently
        assert_eq!(cat.resolve_operator_id("denoise"), Some("audio_clean"));
        assert_eq!(cat.resolve_operator_id("vocal_split"), Some("audio_clean"));
        assert_eq!(
            resolve_legacy_model_alias("sensevoice-small-int8"),
            Some("transcribe")
        );
        assert_eq!(resolve_legacy_model_alias("beat-this"), Some("beats"));
        assert_eq!(resolve_legacy_model_alias("ppocr-v4"), Some("ocr"));
        assert_eq!(resolve_legacy_model_alias("sface"), Some("faces"));
        assert_eq!(
            resolve_legacy_model_alias("mediapipe-selfie"),
            Some("matte")
        );
        assert_eq!(
            resolve_legacy_model_alias("real-esrgan-x4"),
            Some("upscale")
        );
        assert_eq!(
            resolve_legacy_model_alias("qwen3-tts-0-6b-mlx8"),
            Some("scratch_tts")
        );
        for &legacy_id in ALL_46_MODEL_IDS {
            let spec = cat
                .get(legacy_id)
                .unwrap_or_else(|| panic!("Missing legacy alias {legacy_id}"));
            assert!(spec.is_legacy_alias);
        }

        let dir = TempTestDir::new("issue21_ops");
        let img_path = dir.path().join("subject.png");
        let mask_path = dir.path().join("matte.png");
        let wav_path = dir.path().join("mix.wav");
        let tts_path = dir.path().join("scratch.wav");
        synthesize_test_png(128, 96, true)
            .save(&img_path)
            .expect("save png");
        write_wav_pcm16(&wav_path, &synthesize_test_stereo_wav(48_000, true, 0.02))
            .expect("write wav");

        // Deprecated non-model runtime IDs MUST reject media input_path cleanly (never parse as .mlmodelc)
        for runtime_id in [
            "node",
            "ffmpeg",
            "chrome-headless-shell",
            "yt-dlp",
            "mlx-python",
            "litert-python",
            "claude-agent-sdk",
            "cua-driver",
        ] {
            let err = CoreAiRuntime::execute(&CoreAiExecutionRequest {
                model_id: runtime_id.into(),
                input_path: Some(img_path.clone()),
                output_path: None,
                text_prompt: None,
                language: None,
                custom_coreai_bundle: None,
            });
            assert!(
                err.is_err(),
                "Deprecated non-model runtime '{runtime_id}' must reject media input_path"
            );
            let status_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
                model_id: runtime_id.into(),
                input_path: None,
                output_path: None,
                text_prompt: None,
                language: None,
                custom_coreai_bundle: None,
            })
            .expect("hardware status on runtime ID with no input_path");
            assert!(matches!(
                status_out,
                CoreAiExecutionOutput::HardwareStatus { .. }
            ));
        }

        // Canonical operators: audio_clean (default denoise & vocal_split mode), denoise, vocal_split
        let clean_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "audio_clean".into(),
            input_path: Some(wav_path.clone()),
            output_path: Some(dir.path().join("clean_48k.wav")),
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("audio_clean denoise");
        assert!(matches!(
            clean_out,
            CoreAiExecutionOutput::SpeechDenoised {
                sample_rate: 48_000,
                ..
            }
        ));

        let split_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "audio_clean".into(),
            input_path: Some(wav_path.clone()),
            output_path: Some(dir.path().join("split_stems.wav")),
            text_prompt: Some("vocal_split".into()),
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("audio_clean vocal_split");
        assert!(matches!(
            split_out,
            CoreAiExecutionOutput::VocalSeparated {
                sample_rate: 48_000,
                ..
            }
        ));

        // Canonical "matte" operator falls back from person segmentation to foreground subject mask
        let matte_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "matte".into(),
            input_path: Some(img_path.clone()),
            output_path: Some(mask_path.clone()),
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("matte operator");
        assert!(matches!(
            matte_out,
            CoreAiExecutionOutput::MattingMask {
                png_bytes_len,
                ..
            } if png_bytes_len > 64
        ));
        assert!(mask_path.exists());

        // Canonical "scratch_tts" operator
        let tts_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "scratch_tts".into(),
            input_path: None,
            output_path: Some(tts_path.clone()),
            text_prompt: Some("草稿配音测试".into()),
            language: Some("zh-CN".into()),
            custom_coreai_bundle: None,
        })
        .expect("scratch_tts operator");
        assert!(matches!(
            tts_out,
            CoreAiExecutionOutput::SpeechSynthesized {
                frames_written,
                ..
            } if frames_written > 100
        ));
        assert!(tts_path.exists());

        // Full un-truncated embeddings with distinct vector_space tags!
        let img_emb = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "embeddinggemma-2-740m-litert".into(),
            input_path: Some(img_path),
            output_path: None,
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("image feature print embedding");
        match img_emb {
            CoreAiExecutionOutput::ImageEmbedding {
                vector_space,
                dimension,
                vector,
                vector_preview,
                ..
            } => {
                assert!(
                    dimension > 16,
                    "Expected full FeaturePrint dimension (>16), got {dimension}"
                );
                assert_eq!(vector.len(), dimension, "vector must NOT be truncated");
                assert_eq!(
                    vector_preview.len(),
                    dimension,
                    "vector_preview must NOT be truncated to 16"
                );
                assert_eq!(
                    vector_space,
                    format!("apple.vision.feature_print.{dimension}")
                );
            }
            other => panic!("Expected ImageEmbedding, got {other:?}"),
        }

        let txt_emb = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "embeddinggemma-2-740m-litert".into(),
            input_path: None,
            output_path: None,
            text_prompt: Some("Apple Silicon native video editor".into()),
            language: Some("en-US".into()),
            custom_coreai_bundle: None,
        })
        .expect("text sentence embedding");
        match txt_emb {
            CoreAiExecutionOutput::TextEmbedding {
                vector_space,
                dimension,
                vector,
                vector_preview,
                ..
            } => {
                assert!(
                    dimension > 16,
                    "Expected full NLEmbedding dimension (>16), got {dimension}"
                );
                assert_eq!(vector.len(), dimension, "vector must NOT be truncated");
                assert_eq!(
                    vector_preview.len(),
                    dimension,
                    "vector_preview must NOT be truncated to 16"
                );
                assert_eq!(
                    vector_space,
                    format!("apple.nl.sentence_embedding.{dimension}")
                );
            }
            other => panic!("Expected TextEmbedding, got {other:?}"),
        }
    }

    #[test]
    fn test_issue22_chinese_itn_and_filler_regressions_and_word_consistency() {
        // 1. Direct ITN preservation on natural Chinese words & idioms
        for (phrase, must_contain) in [
            ("千万别错过", "千万别错过"),
            ("十分精彩", "十分精彩"),
            ("百里挑一", "百里挑一"),
            ("万一失败了怎么办", "万一失败了怎么办"),
            ("预算是一万二左右", "一万二"),
        ] {
            let out = apply_itn(phrase, "zh-CN");
            assert!(
                out.contains(must_contain),
                "apply_itn corrupted '{phrase}' into '{out}'"
            );
            assert!(
                !out.contains("10000000")
                    && !out.contains("100里")
                    && !out.contains("10分")
                    && !out.contains("10001")
                    && !out.contains("10002"),
                "Destructive Chinese numeral ITN detected on '{phrase}': '{out}'"
            );
        }

        // Explicit unambiguous percentage normalization still works cleanly
        assert_eq!(apply_itn("完成度百分之五十", "zh-CN"), "完成度50%。");
        assert_eq!(apply_itn("提升百分之十二点五", "zh-CN"), "提升12.5%。");

        // 2. Token-boundary filler policy NEVER corrupts "呃逆反应"
        assert_eq!(
            apply_filler_policy("呃逆反应", TranscriptStyle::Clean),
            "呃逆反应"
        );
        assert_eq!(
            apply_filler_policy("患者出现呃逆反应，需要观察", TranscriptStyle::Clean),
            "患者出现呃逆反应，需要观察"
        );
        assert_eq!(
            apply_filler_policy("呃，患者出现呃逆反应", TranscriptStyle::Clean),
            "患者出现呃逆反应"
        );
        assert_eq!(
            apply_filler_policy("嗯，千万别错过，呃，十分精彩", TranscriptStyle::Clean),
            "千万别错过，十分精彩"
        );
        assert_eq!(
            apply_filler_policy("um, hello uh world", TranscriptStyle::Clean),
            "hello world"
        );
        assert_eq!(
            apply_filler_policy("嗯，呃逆反应", TranscriptStyle::Verbatim),
            "嗯，呃逆反应"
        );

        // 3. End-to-end canonical "transcribe" execution: zero ITN/filler corruption & segments==words
        let dir = TempTestDir::new("issue22_itn_e2e");
        let wav_path = dir.path().join("speech.wav");
        let single_utt = synthesize_voiced_harmonic_reference(
            16_000,
            2.4,
            160.0,
            &[(520.0, 140.0), (1400.0, 220.0), (2450.0, 300.0)],
        );
        write_wav_pcm16(&wav_path, &single_utt).expect("write wav");

        let out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "transcribe".into(),
            input_path: Some(wav_path),
            output_path: None,
            text_prompt: Some(
                "嗯，千万别错过，十分精彩，百里挑一，患者没有呃逆反应，进度百分之五十".into(),
            ),
            language: Some("zh-CN".into()),
            custom_coreai_bundle: None,
        })
        .expect("transcribe execution");

        match out {
            CoreAiExecutionOutput::Transcript { transcript, .. } => {
                let seg_joined: String = transcript
                    .segments
                    .iter()
                    .map(|s| s.text.as_str())
                    .collect::<Vec<_>>()
                    .join("");
                let words_joined: String = transcript
                    .words
                    .iter()
                    .map(|w| w.text.as_str())
                    .collect::<Vec<_>>()
                    .join("");
                for expected in ["千万别错过", "十分精彩", "百里挑一", "呃逆反应", "50%"]
                {
                    assert!(
                        seg_joined.contains(expected),
                        "Segment text missing '{expected}': '{seg_joined}'"
                    );
                    assert!(
                        words_joined.contains(expected),
                        "Words missing '{expected}': '{words_joined}'"
                    );
                }
                assert!(!seg_joined.contains('嗯') && !words_joined.contains('嗯'));

                let strip_punct = |s: &str| -> String {
                    s.chars()
                        .filter(|c| {
                            !matches!(
                                c,
                                ',' | '.'
                                    | '!'
                                    | '?'
                                    | ';'
                                    | ':'
                                    | '，'
                                    | '。'
                                    | '！'
                                    | '？'
                                    | '、'
                                    | '；'
                                    | '：'
                            ) && (c.is_alphanumeric() || *c == '%')
                        })
                        .collect()
                };
                assert_eq!(
                    strip_punct(&seg_joined),
                    strip_punct(&words_joined),
                    "segments[].text and words[] MUST be 100% textually consistent"
                );
            }
            other => panic!("Expected Transcript output, got {other:?}"),
        }
    }

    #[test]
    fn test_issue22_strict_uninstalled_locale_error_and_single_pass_mp4_transcribe() {
        let dir = TempTestDir::new("issue22_locale_mp4");
        let zh_wav = dir.path().join("mandarin.wav");
        viva_apple_sys::tts_synthesize_to_wav("欢迎使用纯原生视频剪辑工作台", "zh-CN", &zh_wav)
            .expect("synthesize mandarin wav");

        // 1. Strict locale error propagation: requesting an uninstalled locale MUST fail cleanly
        // instead of silently falling back to fake "syl_1_1" tokens!
        let bad_locale = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "transcribe".into(),
            input_path: Some(zh_wav.clone()),
            output_path: None,
            text_prompt: None,
            language: Some("xx-ZZ".into()),
            custom_coreai_bundle: None,
        });
        assert!(
            bad_locale.is_err(),
            "Uninstalled locale 'xx-ZZ' MUST return Err instead of silent syl_ fallback, got {bad_locale:?}"
        );
        let err_msg = bad_locale.unwrap_err().to_string();
        assert!(
            err_msg.contains("requested_locale_not_installed")
                || err_msg.contains("unsupported_speech_locale"),
            "Expected locale error detail, got: {err_msg}"
        );

        // 2. Single-pass MP4 decode + ASR via canonical "transcribe" operator
        let short_zh_wav = dir.path().join("short_mandarin.wav");
        viva_apple_sys::tts_synthesize_to_wav("欢迎使用视频剪辑", "zh-CN", &short_zh_wav)
            .expect("synthesize short mandarin wav");
        let mp4_path = dir.path().join("mandarin_clip.mp4");
        let wav_audio = read_wav(&short_zh_wav).expect("read short mandarin wav");
        let wav_48k = wav_audio.resample(48_000);
        let (left, right) = wav_48k.split_stereo();
        let fps = 30u32;
        let samples_per_frame = 48_000usize / fps as usize; // exact 1600 samples/frame @ 30fps
        let total_frames = wav_48k.frame_count().div_ceil(samples_per_frame).max(15);
        let padded_audio_frames = total_frames * samples_per_frame;
        let mut stereo_samples = Vec::with_capacity(padded_audio_frames * 2);
        for i in 0..padded_audio_frames {
            stereo_samples.push(left.get(i).copied().unwrap_or(0.0));
            stereo_samples.push(right.get(i).copied().unwrap_or(0.0));
        }
        let frame_rgba = synthesize_test_png(320, 180, true).into_raw();
        viva_apple_sys::encode_video_avassetwriter(
            &mp4_path,
            viva_apple_sys::NativeVideoCodec::H264,
            320,
            180,
            fps,
            total_frames,
            &stereo_samples,
            &mut |_| frame_rgba.clone(),
        )
        .expect("encode test mp4 with audio");
        assert!(mp4_path.exists());

        let mp4_asr = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "transcribe".into(),
            input_path: Some(mp4_path),
            output_path: None,
            text_prompt: None,
            language: Some("zh-CN".into()),
            custom_coreai_bundle: None,
        })
        .expect("single-pass MP4 transcribe");
        match mp4_asr {
            CoreAiExecutionOutput::Transcript { transcript, .. } => {
                let text: String = transcript
                    .segments
                    .iter()
                    .map(|s| s.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                assert!(
                    text.contains("欢迎") || text.contains("视频") || text.contains("剪辑"),
                    "Expected real Mandarin transcript from MP4, got '{text}'"
                );
                assert!(
                    transcript.words.iter().all(|w| !w.text.starts_with("syl_")),
                    "Zero synthetic syl_ tokens allowed on real speech MP4"
                );
            }
            other => panic!("Expected Transcript output from MP4, got {other:?}"),
        }
    }

    #[test]
    fn test_issue23_single_frame_media_map_unknown_gaps_video_keyframes_and_idempotency() {
        let dir = TempTestDir::new("issue23_mediamap");
        let project_root = dir.path().join("demo_project");
        let media_dir = project_root.join("media");
        fs::create_dir_all(&media_dir).expect("create media dir");

        // Render a crisp frame with readable text using macOS CoreText so Vision OCR detects it
        let cap_rgba = viva_apple_sys::coretext_render_caption_rgba(
            "VIVA COREAI",
            320,
            180,
            0.5,
            0.5,
            34.0,
            [255, 255, 255, 255],
            Some([15, 23, 42, 255]),
        )
        .expect("render caption rgba");
        let still_png = dir.path().join("single_frame.png");
        RgbaImage::from_raw(320, 180, cap_rgba.clone())
            .expect("rgba image")
            .save(&still_png)
            .expect("save still png");

        // Encode a 2-second MP4 inside <project_root>/media/clip.mp4
        let mp4_path = media_dir.join("clip.mp4");
        viva_apple_sys::encode_video_avassetwriter(
            &mp4_path,
            viva_apple_sys::NativeVideoCodec::H264,
            320,
            180,
            24,
            48,
            &[],
            &mut |_| cap_rgba.clone(),
        )
        .expect("encode video mp4");

        // 1. Single-frame visual analysis on a multi-second video asset MUST NOT mark 0..10s continuous!
        let mut map = MediaMap::default();
        map.assets.insert(
            "vid-single".into(),
            MediaAssetEntry {
                asset_id: "vid-single".into(),
                display_name: "long_video.mp4".into(),
                media_path: "@project/media/long_video.mp4".into(),
                duration_sec: 10.0,
                width: Some(320),
                height: Some(180),
                words: Vec::new(),
                analyzed_spans: Vec::new(),
                issued_receipts: HashSet::new(),
            },
        );
        CoreAiRuntime::execute_into_media_map_with_root(
            &mut map,
            "vid-single",
            &CoreAiExecutionRequest {
                model_id: "ocr".into(),
                input_path: Some(still_png.clone()),
                output_path: None,
                text_prompt: None,
                language: None,
                custom_coreai_bundle: None,
            },
            Some(&project_root),
        )
        .expect("single-frame OCR on video asset");

        let single_spans = &map.assets.get("vid-single").unwrap().analyzed_spans;
        assert_eq!(single_spans.len(), 1);
        assert!(
            !single_spans[0].continuous,
            "Single-frame visual span on multi-second video MUST have continuous == false"
        );
        assert!(
            single_spans[0].end_sec <= 0.1,
            "Single-frame span must only cover [0.0, ~0.04], got {:?}",
            single_spans[0]
        );

        // Unseen text on video MUST be TruthValue::Unknown (NOT ProvenFalse!) with explicit gaps
        let q_unseen = map.query(&MediaMapQuery {
            asset_id: Some("vid-single".into()),
            analysis_key: Some("visual.ocr".into()),
            text_contains: Some("NONEXISTENT_TEXT".into()),
            include_candidates_from_unknown: false,
        });
        assert_eq!(q_unseen.truth, TruthValue::Unknown);
        assert!(!q_unseen.gaps.is_empty());

        // Wire check for include_candidates_from_unknown:
        // - false: filters unverified non-continuous frame candidates
        // - true: returns partial observations alongside gaps while keeping truth == Unknown
        let q_strict = map.query(&MediaMapQuery {
            asset_id: Some("vid-single".into()),
            analysis_key: Some("visual.ocr".into()),
            text_contains: Some("VIVA".into()),
            include_candidates_from_unknown: false,
        });
        assert_eq!(q_strict.truth, TruthValue::Unknown);
        assert!(
            q_strict.matches.is_empty(),
            "include_candidates_from_unknown=false must filter unverified gap candidates"
        );
        assert!(!q_strict.gaps.is_empty());

        let q_with_candidates = map.query(&MediaMapQuery {
            asset_id: Some("vid-single".into()),
            analysis_key: Some("visual.ocr".into()),
            text_contains: Some("VIVA".into()),
            include_candidates_from_unknown: true,
        });
        assert_eq!(q_with_candidates.truth, TruthValue::Unknown);
        assert!(
            !q_with_candidates.matches.is_empty(),
            "include_candidates_from_unknown=true must return partial frame observation alongside gaps"
        );
        assert!(!q_with_candidates.gaps.is_empty());

        // 2. @project/ path resolution + automatic video keyframe decoding + idempotent upsert!
        map.assets.insert(
            "vid-mp4".into(),
            MediaAssetEntry {
                asset_id: "vid-mp4".into(),
                display_name: "clip.mp4".into(),
                media_path: "@project/media/clip.mp4".into(),
                duration_sec: 2.0,
                width: None,
                height: None,
                words: Vec::new(),
                analyzed_spans: Vec::new(),
                issued_receipts: HashSet::new(),
            },
        );
        let ocr_req = CoreAiExecutionRequest {
            model_id: "ocr".into(),
            input_path: None, // auto-resolved from @project/media/clip.mp4!
            output_path: None,
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        };
        CoreAiRuntime::execute_into_media_map_with_root(
            &mut map,
            "vid-mp4",
            &ocr_req,
            Some(&project_root),
        )
        .expect("first @project video OCR");

        let spans_after_1 = map.assets.get("vid-mp4").unwrap().analyzed_spans.len();
        let obs_after_1 = map
            .observations
            .iter()
            .filter(|o| o.asset_id == "vid-mp4" && o.analysis_key == "visual.ocr")
            .count();
        assert!(
            spans_after_1 >= 2,
            "Expected multiple sampled keyframe spans from 2s MP4, got {spans_after_1}"
        );
        assert!(
            map.assets
                .get("vid-mp4")
                .unwrap()
                .analyzed_spans
                .iter()
                .all(|s| !s.continuous),
            "Sampled video keyframe spans must stay continuous=false"
        );
        assert!(
            obs_after_1 >= 1,
            "Expected OCR observations from MP4 keyframes"
        );

        // Re-running the exact same OCR MUST be 100% idempotent (zero duplicate spans/observations)
        CoreAiRuntime::execute_into_media_map_with_root(
            &mut map,
            "vid-mp4",
            &ocr_req,
            Some(&project_root),
        )
        .expect("second @project video OCR");
        assert_eq!(
            map.assets.get("vid-mp4").unwrap().analyzed_spans.len(),
            spans_after_1,
            "Re-running OCR must NOT duplicate AnalyzedSpan entries"
        );
        assert_eq!(
            map.observations
                .iter()
                .filter(|o| o.asset_id == "vid-mp4" && o.analysis_key == "visual.ocr")
                .count(),
            obs_after_1,
            "Re-running OCR must NOT duplicate MediaObservation entries"
        );

        // Verify @external/<abs> resolution and video upscale / matte without image::open crash!
        let ext_uri = format!(
            "@external/{}",
            mp4_path.to_string_lossy().trim_start_matches('/')
        );
        map.assets.insert(
            "vid-ext".into(),
            MediaAssetEntry {
                asset_id: "vid-ext".into(),
                display_name: "ext_clip.mp4".into(),
                media_path: ext_uri,
                duration_sec: 2.0,
                width: None,
                height: None,
                words: Vec::new(),
                analyzed_spans: Vec::new(),
                issued_receipts: HashSet::new(),
            },
        );
        let upscale_out_png = dir.path().join("ext_upscaled_x4.png");
        let sr_res = CoreAiRuntime::execute_into_media_map_with_root(
            &mut map,
            "vid-ext",
            &CoreAiExecutionRequest {
                model_id: "upscale".into(),
                input_path: None,
                output_path: Some(upscale_out_png.clone()),
                text_prompt: None,
                language: None,
                custom_coreai_bundle: None,
            },
            None,
        )
        .expect("@external MP4 upscale");
        assert!(matches!(
            sr_res,
            CoreAiExecutionOutput::SuperResolution {
                input_width: 320,
                input_height: 180,
                output_width: 1280,
                output_height: 720,
                ..
            }
        ));
        assert!(upscale_out_png.exists());

        let subject_mp4 = dir.path().join("subject_clip.mp4");
        let subject_rgba = synthesize_test_png(160, 120, true).into_raw();
        viva_apple_sys::encode_video_avassetwriter(
            &subject_mp4,
            viva_apple_sys::NativeVideoCodec::H264,
            160,
            120,
            10,
            10,
            &[],
            &mut |_| subject_rgba.clone(),
        )
        .expect("encode subject mp4 for matte");

        let matte_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "matte".into(),
            input_path: Some(subject_mp4),
            output_path: Some(dir.path().join("vid_matte.png")),
            text_prompt: None,
            language: None,
            custom_coreai_bundle: None,
        })
        .expect("matte on MP4 video");
        assert!(matches!(
            matte_out,
            CoreAiExecutionOutput::MattingMask {
                png_bytes_len,
                ..
            } if png_bytes_len > 64
        ));
    }

    #[test]
    fn test_issue23_project_scoped_face_registry_isolation_and_rolling_upscale() {
        let dir = TempTestDir::new("issue23_faces_upscale");
        let proj_a = dir.path().join("project_a");
        let proj_b = dir.path().join("project_b");
        fs::create_dir_all(&proj_a).expect("mkdir proj_a");
        fs::create_dir_all(&proj_b).expect("mkdir proj_b");

        let crop_warm = synthesize_test_png(64, 64, true);
        let crop_cool = synthesize_test_png(64, 64, false);

        // Project A registers crop_warm as person_1 and persists to <proj_a>/.viva/face-entities.json
        let mut reg_a = FaceEntityRegistry::load_from_project(&proj_a).expect("load empty proj_a");
        assert!(reg_a.entities().is_empty());
        let (id_a1, _sim, is_new_a1, _) = reg_a.recognize_crop(&crop_warm).expect("crop warm A");
        assert_eq!(id_a1, "person_1");
        assert!(is_new_a1);
        let saved_a = reg_a.save_to_project(&proj_a).expect("save proj_a");
        assert_eq!(saved_a, proj_a.join(".viva").join("face-entities.json"));
        assert!(saved_a.exists());

        // Reloading Project A recognizes crop_warm as existing person_1 and crop_cool as person_2
        let mut reg_a_reloaded =
            FaceEntityRegistry::load_from_project(&proj_a).expect("reload proj_a");
        let (id_a1_again, sim_a1, is_new_again, _) = reg_a_reloaded
            .recognize_crop(&crop_warm)
            .expect("crop warm A again");
        assert_eq!(id_a1_again, "person_1");
        assert!(!is_new_again);
        assert!(sim_a1 >= 0.99);
        let (id_a2, _, is_new_a2, _) = reg_a_reloaded
            .recognize_crop(&crop_cool)
            .expect("crop cool A");
        assert_eq!(id_a2, "person_2");
        assert!(is_new_a2);
        reg_a_reloaded.save_to_project(&proj_a).expect("resave A");

        // Project B MUST be 100% isolated from Project A (starts empty, crop_cool becomes B's person_1!)
        let mut reg_b = FaceEntityRegistry::load_from_project(&proj_b).expect("load empty proj_b");
        assert!(
            reg_b.entities().is_empty(),
            "Project B must not inherit Project A face entities"
        );
        let (id_b1, _, is_new_b1, _) = reg_b.recognize_crop(&crop_cool).expect("crop cool B");
        assert_eq!(id_b1, "person_1");
        assert!(is_new_b1);
        let saved_b = reg_b.save_to_project(&proj_b).expect("save proj_b");
        assert_eq!(saved_b, proj_b.join(".viva").join("face-entities.json"));
        assert!(saved_b.exists());
        assert_ne!(saved_a, saved_b);

        // Verify 3-row rolling-buffer upscale_image_x4 on both primary "upscale" & legacy variant
        let src = synthesize_test_png(128, 72, true);
        let up_primary = upscale_image_x4(&src, "upscale").expect("rolling upscale primary");
        let up_v3 = upscale_image_x4(&src, "realesr-general-x4v3").expect("rolling upscale v3");
        assert_eq!(up_primary.dimensions(), (512, 288));
        assert_eq!(up_v3.dimensions(), (512, 288));
        // Alpha preserved intact and edges remain crisp (non-uniform pixels)
        assert!(up_primary.pixels().all(|p| p[3] == 255));
        let unique_luma: HashSet<u8> = up_primary.pixels().map(|p| p[0]).collect();
        assert!(
            unique_luma.len() > 16,
            "Upscaled image should retain rich tonal gradation"
        );
    }
}
