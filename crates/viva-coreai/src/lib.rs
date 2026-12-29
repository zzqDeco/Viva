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
    apply_filler_policy, apply_itn, fft_in_place, hann_window, model_alignment_step_ms, read_wav,
    resample_mono_sinc, run_beat_tracking, run_silero_vad, run_speaker_diarization,
    run_speech_denoise_48k, run_transcribe_or_align, run_vocal_separation, stft_analyze,
    stft_process_mono, stft_synthesize, tokenize_multilingual, write_wav_f32, write_wav_pcm16,
    write_wav_pcm32,
};
pub use media_map::{
    AnalyzedSpan, MediaAssetEntry, MediaMap, MediaMapQuery, MediaMapQueryResult, MediaObservation,
    TruthValue, WordTimestamp,
};
pub use models::{
    ALL_46_MODEL_IDS, AppleCoreAiDriver, CoreAiCapability, CoreAiExecutionOutput,
    CoreAiExecutionRequest, CoreAiModelCatalog, CoreAiModelSpec, CoreAiRuntime,
    global_model_catalog,
};
pub use vision_upscale::{
    FaceEntityProfile, FaceEntityRegistry, RecognizedFace, SuperResolutionResult,
    VisualAnalysisReport, VisualImageTelemetry, cosine_similarity, extract_crop_feature_print,
    global_face_registry, run_sface_recognition, run_super_resolution_x4,
    run_visual_analysis_on_image, upscale_image_x4,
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

        // 1. sensevoice-small-int8 with ITN + clean filler removal
        let sv_out = CoreAiRuntime::execute(&CoreAiExecutionRequest {
            model_id: "sensevoice-small-int8".into(),
            input_path: Some(wav_path.clone()),
            output_path: None,
            text_prompt: Some("嗯，Viva 内置三百二十八个特效与四十六个 CoreAI 模型".into()),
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
                    .join(" ");
                assert!(
                    joined_words.contains("328"),
                    "ITN failed on 三百二十八: {joined_words}"
                );
                assert!(
                    joined_words.contains("46"),
                    "ITN failed on 四十六: {joined_words}"
                );
                assert!(
                    !joined_words.contains('嗯'),
                    "Clean mode must strip filler '嗯'"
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
            .expect("first inspect & cache");
        assert!(rec1.digest_verified);
        assert_eq!(rec1.sha256, digest);
        assert_eq!(rec1.bundle_kind, "mlmodelc");

        // Second call hits specialization_cache.json
        let cached = reg
            .load_cached_specialization(model_id)
            .expect("disk cache must exist");
        assert_eq!(cached.sha256, digest);
        let rec2 = reg
            .inspect_and_specialize_cached(model_id, None, None)
            .expect("cached hit");
        assert_eq!(rec2.cached_at_unix_sec, rec1.cached_at_unix_sec);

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
                language: None,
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
}
