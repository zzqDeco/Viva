//! Built-in Quantitative Performance Benchmark (`viva bench`) and Hardened Runtime macOS `.app`
//! Packaging (`viva bundle`) for Viva Studio.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;
use std::time::Instant;
use viva_apple_sys::{
    NativeVideoCodec, encode_video_avassetwriter, metalfx_upscale_rgba, tts_synthesize_to_wav,
    vision_image_feature_print, vision_recognize_text,
};
use viva_coreai::{CoreAiExecutionRequest, CoreAiRuntime};
use viva_effects::{
    AudioDspState, CameraLogPreset, RgbaFrame, apply_effect_chain, global_catalog,
    process_audio_block_no_alloc,
};
use viva_render::{
    AlphaExportMode, CompositorOptions, ExportFormat, RouteCCompositor, export_sequence,
    export_transparent_mov, mix_timeline_audio, save_frame_png,
};
use viva_timeline::{
    ALL_SUPPORTED_FC_CODES, Clip, ClipKind, ComponentBackend, EffectInstance, TimelineDocument,
    Track, pack_project_files,
};

const EMBEDDED_APP_ICON_ICNS: &[u8] = include_bytes!("../../../assets/AppIcon.icns");
pub const DEFAULT_PERF_BUDGETS_JSON: &str = include_str!("../../../perf-budgets.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerfBudgets {
    pub schema_version: u32,
    #[serde(default)]
    pub description: String,
    pub timeline_1000_clips: Timeline1000ClipsBudgets,
    pub gpu_and_compositor_1080p: GpuAndCompositor1080pBudgets,
    pub video_io_1080p30: VideoIo1080p30Budgets,
    pub audio_48khz_stereo: Audio48khzStereoBudgets,
    pub apple_silicon_ai: AppleSiliconAiBudgets,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timeline1000ClipsBudgets {
    pub to_html_ms_max: f64,
    pub from_html_ms_max: f64,
    pub validate_ms_max: f64,
    pub magnet_us_max: f64,
    pub git_pack_ms_max: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAndCompositor1080pBudgets {
    pub metal_3pass_chain_ms_max: f64,
    pub metal_camera_lens_blur_ms_max: f64,
    pub coretext_pingfang_caption_ms_max: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoIo1080p30Budgets {
    pub cold_sequential_decode_ms_max: f64,
    pub avassetwriter_h264_realtime_x_min: f64,
    pub full_decode_composite_encode_realtime_x_min: f64,
    pub prores4444_alpha_realtime_x_min: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Audio48khzStereoBudgets {
    pub zero_alloc_3node_60s_ms_max: f64,
    pub zero_alloc_3node_realtime_x_min: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppleSiliconAiBudgets {
    pub metalfx_1080p_to_4k_ms_max: f64,
    pub vision_cjk_ocr_ms_max: f64,
    pub speech_analyzer_mandarin_ms_max: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetLimitKind {
    Max,
    Min,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetCheckEntry {
    pub metric: String,
    pub actual: f64,
    pub limit: f64,
    pub kind: BudgetLimitKind,
    pub passed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerfBudgetEvaluation {
    pub passed: bool,
    pub checks: Vec<BudgetCheckEntry>,
    pub failures: Vec<BudgetCheckEntry>,
}

pub struct BenchmarkCommandOutcome {
    pub report: Value,
    pub evaluation: Option<PerfBudgetEvaluation>,
    pub stderr_summary: Option<String>,
}

/// Loads performance budgets from an explicit `--budgets` path, a workspace-local
/// `./perf-budgets.json` if present, or the binary-embedded default `perf-budgets.json`.
pub fn load_perf_budgets(override_path: Option<&Path>) -> Result<(PerfBudgets, String)> {
    let (raw, source) = if let Some(path) = override_path {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read perf budgets file {}", path.display()))?;
        (raw, path.display().to_string())
    } else {
        let local = Path::new("perf-budgets.json");
        if local.is_file() {
            let raw = fs::read_to_string(local)
                .with_context(|| format!("Failed to read {}", local.display()))?;
            (raw, "./perf-budgets.json".to_string())
        } else {
            (
                DEFAULT_PERF_BUDGETS_JSON.to_string(),
                "embedded perf-budgets.json".to_string(),
            )
        }
    };

    let budgets: PerfBudgets = serde_json::from_str(&raw)
        .with_context(|| format!("Failed to parse perf budgets JSON from {source}"))?;
    if budgets.schema_version != 1 {
        bail!(
            "Unsupported perf-budgets schema_version {} in {source} (expected 1)",
            budgets.schema_version
        );
    }
    Ok((budgets, source))
}

/// Evaluates all 17 quantitative benchmark metrics against `PerfBudgets`.
pub fn evaluate_perf_budgets(
    report: &Value,
    budgets: &PerfBudgets,
) -> Result<PerfBudgetEvaluation> {
    let rules: [(&str, &str, f64, BudgetLimitKind); 17] = [
        (
            "timeline_1000_clips",
            "to_html_ms",
            budgets.timeline_1000_clips.to_html_ms_max,
            BudgetLimitKind::Max,
        ),
        (
            "timeline_1000_clips",
            "from_html_ms",
            budgets.timeline_1000_clips.from_html_ms_max,
            BudgetLimitKind::Max,
        ),
        (
            "timeline_1000_clips",
            "validate_ms",
            budgets.timeline_1000_clips.validate_ms_max,
            BudgetLimitKind::Max,
        ),
        (
            "timeline_1000_clips",
            "magnet_us",
            budgets.timeline_1000_clips.magnet_us_max,
            BudgetLimitKind::Max,
        ),
        (
            "timeline_1000_clips",
            "git_pack_ms",
            budgets.timeline_1000_clips.git_pack_ms_max,
            BudgetLimitKind::Max,
        ),
        (
            "gpu_and_compositor_1080p",
            "metal_3pass_chain_ms",
            budgets.gpu_and_compositor_1080p.metal_3pass_chain_ms_max,
            BudgetLimitKind::Max,
        ),
        (
            "gpu_and_compositor_1080p",
            "metal_camera_lens_blur_ms",
            budgets
                .gpu_and_compositor_1080p
                .metal_camera_lens_blur_ms_max,
            BudgetLimitKind::Max,
        ),
        (
            "gpu_and_compositor_1080p",
            "coretext_pingfang_caption_ms",
            budgets
                .gpu_and_compositor_1080p
                .coretext_pingfang_caption_ms_max,
            BudgetLimitKind::Max,
        ),
        (
            "video_io_1080p30",
            "cold_sequential_decode_ms",
            budgets.video_io_1080p30.cold_sequential_decode_ms_max,
            BudgetLimitKind::Max,
        ),
        (
            "video_io_1080p30",
            "avassetwriter_h264_realtime_x",
            budgets.video_io_1080p30.avassetwriter_h264_realtime_x_min,
            BudgetLimitKind::Min,
        ),
        (
            "video_io_1080p30",
            "full_decode_composite_encode_realtime_x",
            budgets
                .video_io_1080p30
                .full_decode_composite_encode_realtime_x_min,
            BudgetLimitKind::Min,
        ),
        (
            "video_io_1080p30",
            "prores4444_alpha_realtime_x",
            budgets.video_io_1080p30.prores4444_alpha_realtime_x_min,
            BudgetLimitKind::Min,
        ),
        (
            "audio_48khz_stereo",
            "zero_alloc_3node_60s_ms",
            budgets.audio_48khz_stereo.zero_alloc_3node_60s_ms_max,
            BudgetLimitKind::Max,
        ),
        (
            "audio_48khz_stereo",
            "zero_alloc_3node_realtime_x",
            budgets.audio_48khz_stereo.zero_alloc_3node_realtime_x_min,
            BudgetLimitKind::Min,
        ),
        (
            "apple_silicon_ai",
            "metalfx_1080p_to_4k_ms",
            budgets.apple_silicon_ai.metalfx_1080p_to_4k_ms_max,
            BudgetLimitKind::Max,
        ),
        (
            "apple_silicon_ai",
            "vision_cjk_ocr_ms",
            budgets.apple_silicon_ai.vision_cjk_ocr_ms_max,
            BudgetLimitKind::Max,
        ),
        (
            "apple_silicon_ai",
            "speech_analyzer_mandarin_ms",
            budgets.apple_silicon_ai.speech_analyzer_mandarin_ms_max,
            BudgetLimitKind::Max,
        ),
    ];

    let mut checks = Vec::with_capacity(rules.len());
    let mut failures = Vec::new();
    for (section, field, limit, kind) in rules {
        let metric = format!("{section}.{field}");
        if !limit.is_finite() {
            bail!("Performance budget limit for '{metric}' is non-finite: {limit}");
        }
        let actual = report
            .get(section)
            .and_then(|sec| sec.get(field))
            .and_then(Value::as_f64)
            .ok_or_else(|| anyhow::anyhow!("Benchmark report missing numeric metric '{metric}'"))?;
        if !actual.is_finite() {
            bail!("Benchmark metric '{metric}' is non-finite: {actual}");
        }
        let passed = match kind {
            BudgetLimitKind::Max => actual <= limit,
            BudgetLimitKind::Min => actual >= limit,
        };
        let entry = BudgetCheckEntry {
            metric,
            actual,
            limit,
            kind,
            passed,
        };
        if !passed {
            failures.push(entry.clone());
        }
        checks.push(entry);
    }

    Ok(PerfBudgetEvaluation {
        passed: failures.is_empty(),
        checks,
        failures,
    })
}

/// Formats a crisp human-readable summary table for stderr output on `viva bench --check`.
pub fn format_budget_summary_table(eval: &PerfBudgetEvaluation, budget_source: &str) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "\n=== Viva Performance Budget Check ({budget_source}) ==="
    );
    let _ = writeln!(
        out,
        "{:<8} {:<56} {:>10} {:>4} {:>10}",
        "Status", "Metric", "Actual", "Op", "Budget"
    );
    let _ = writeln!(out, "{}", "-".repeat(92));
    for entry in &eval.checks {
        let status = if entry.passed { "[PASS]" } else { "[FAIL]" };
        let op = match entry.kind {
            BudgetLimitKind::Max => "<=",
            BudgetLimitKind::Min => ">=",
        };
        let _ = writeln!(
            out,
            "{:<8} {:<56} {:>10.2} {:>4} {:>10.2}",
            status, entry.metric, entry.actual, op, entry.limit
        );
    }
    let _ = writeln!(out, "{}", "-".repeat(92));
    if eval.passed {
        let _ = write!(
            out,
            "Result: PASS ({}/{} metrics within budget)",
            eval.checks.len(),
            eval.checks.len()
        );
    } else {
        let _ = write!(
            out,
            "Result: FAIL ({}/{} metrics regressed)",
            eval.failures.len(),
            eval.checks.len()
        );
    }
    out
}

/// Runs `viva bench`, optionally evaluates budgets (`--check` / `--budgets`), and writes
/// the full JSON report to `--output` (creating parent directories if needed).
pub fn run_benchmark_command(
    check: bool,
    budgets_path: Option<&Path>,
    output_path: Option<&Path>,
) -> Result<BenchmarkCommandOutcome> {
    let mut report = run_quantitative_benchmark()?;
    let (evaluation, stderr_summary) = if check || budgets_path.is_some() {
        let (budgets, source) = load_perf_budgets(budgets_path)?;
        let eval = evaluate_perf_budgets(&report, &budgets)?;
        if let Some(obj) = report.as_object_mut() {
            obj.insert(
                "budget_check".into(),
                json!({
                    "passed": eval.passed,
                    "budget_source": source,
                    "checked": eval.checks.len(),
                    "checks": eval.checks,
                    "failures": eval.failures,
                }),
            );
        }
        let summary = if check {
            Some(format_budget_summary_table(&eval, &source))
        } else {
            None
        };
        (Some(eval), summary)
    } else {
        (None, None)
    };

    if let Some(out_path) = output_path {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "Failed to create parent directories for {}",
                    out_path.display()
                )
            })?;
        }
        let serialized = format!("{}\n", serde_json::to_string_pretty(&report)?);
        fs::write(out_path, serialized).with_context(|| {
            format!("Failed to write benchmark report to {}", out_path.display())
        })?;
    }

    Ok(BenchmarkCommandOutcome {
        report,
        evaluation,
        stderr_summary,
    })
}

/// Runs Viva's quantitative Apple Silicon hardware performance & REA parity benchmark suite.
pub fn run_quantitative_benchmark() -> Result<Value> {
    let tmp_dir = std::env::temp_dir().join(format!("viva-bench-{}", std::process::id()));
    fs::create_dir_all(&tmp_dir)?;

    let res = run_bench_inner(&tmp_dir);
    let _ = fs::remove_dir_all(&tmp_dir);
    res
}

fn run_bench_inner(tmp_dir: &Path) -> Result<Value> {
    // 1. 1,000-Clip Timeline-as-HTML v2 Compiler + 51/51 FC Validator + Git PACK v2
    let mut big_doc = TimelineDocument::default_demo("1000-Clip Stress Benchmark");
    big_doc.width = 1920;
    big_doc.height = 1080;
    big_doc.fps = 30;
    big_doc.transitions.clear();
    big_doc.main_magnet_track_id = Some("v1".into());
    let mut clips_1000 = Vec::with_capacity(1000);
    for i in 0..1000 {
        clips_1000.push(Clip {
            id: format!("c-{i:04}"),
            start: i as f64 * 1.5,
            duration: 1.2,
            kind: ClipKind::Video {
                src: "@project/media/shot.mp4".into(),
                media_start: (i % 10) as f64 * 0.5,
                muted: false,
            },
            label: Some(format!("Shot {i}")),
            disabled: false,
            volume: Some(1.0),
            playback_rate: None,
            fade_in: Some(0.05),
            fade_out: Some(0.05),
            anchor_start: None,
            anchor_end: None,
            link_group: None,
            speed_curve: None,
            volume_envelope: None,
            effects: vec![],
            style: None,
        });
    }
    big_doc.tracks = vec![Track {
        id: "v1".into(),
        name: "Main 1000-Clip Track".into(),
        hidden: false,
        muted: false,
        locked: false,
        duck_spans: vec![],
        clips: clips_1000,
    }];
    big_doc.recompute_duration();

    let t0 = Instant::now();
    let html_1000 = big_doc.to_html();
    let to_html_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let parsed_1000 = TimelineDocument::from_html(&html_1000)?;
    let from_html_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let cat = global_catalog();
    let t0 = Instant::now();
    let _diags = parsed_1000.validate(|id| cat.contains(id));
    let validate_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut mag_doc = parsed_1000.clone();
    let t0 = Instant::now();
    mag_doc.apply_main_track_magnet();
    let magnet_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

    let mut pack_map = BTreeMap::new();
    pack_map.insert(
        "source/timelines/landscape-main.html".to_string(),
        html_1000.as_bytes().to_vec(),
    );
    let t0 = Instant::now();
    let pack_bytes = pack_project_files(&pack_map, "1000-clip bench")?;
    let git_pack_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2. 1080p Metal GPU 3-Pass Chain (Pooled MTLTextures) & Metal GPU Camera-Lens-Blur
    let gpu_chain = vec![
        EffectInstance {
            id: "g1".into(),
            effect_type: "builtin.lumetri-basic@1".into(),
            enabled: true,
            params: BTreeMap::from([
                ("exposure".into(), json!(0.25)),
                ("contrast".into(), json!(15.0)),
                ("saturation".into(), json!(112.0)),
            ]),
        },
        EffectInstance {
            id: "g2".into(),
            effect_type: "builtin.ocio-aces-tonemap@1".into(),
            enabled: true,
            params: BTreeMap::new(),
        },
        EffectInstance {
            id: "g3".into(),
            effect_type: "builtin.vignette@1".into(),
            enabled: true,
            params: BTreeMap::from([("amount".into(), json!(0.35))]),
        },
    ];
    let mut frame_1080 = RgbaFrame::new_solid(1920, 1080, [140, 110, 90, 255]);
    apply_effect_chain(&mut frame_1080, &gpu_chain, 0.5, 5.0);
    let t0 = Instant::now();
    for i in 0..20 {
        apply_effect_chain(&mut frame_1080, &gpu_chain, i as f64 * 0.033, 5.0);
    }
    let gpu_3pass_ms = (t0.elapsed().as_secs_f64() * 1000.0) / 20.0;

    let bokeh_fx = vec![EffectInstance {
        id: "bk1".into(),
        effect_type: "builtin.camera-lens-blur@1".into(),
        enabled: true,
        params: BTreeMap::new(),
    }];
    apply_effect_chain(&mut frame_1080, &bokeh_fx, 0.5, 5.0);
    let t0 = Instant::now();
    for i in 0..15 {
        apply_effect_chain(&mut frame_1080, &bokeh_fx, i as f64 * 0.05, 5.0);
    }
    let lens_blur_ms = (t0.elapsed().as_secs_f64() * 1000.0) / 15.0;

    // CoreText PingFang SC 1080p Caption
    let comp = RouteCCompositor::new();
    let mut cap_doc = TimelineDocument::default_demo("Caption Bench");
    cap_doc.width = 1920;
    cap_doc.height = 1080;
    cap_doc.duration = 1.0;
    cap_doc.fps = 30;
    cap_doc.tracks = vec![Track {
        id: "captions".into(),
        name: "Captions".into(),
        hidden: false,
        muted: false,
        locked: false,
        duck_spans: vec![],
        clips: vec![Clip {
            id: "cap1".into(),
            start: 0.0,
            duration: 1.0,
            kind: ClipKind::Component {
                composition_src: "components/flova-caption/index.html".into(),
                backend: ComponentBackend::Web,
                playback_start: 0.0,
                variables: BTreeMap::from([
                    (
                        "text".into(),
                        json!("纯原生 1080p 实时字幕排版性能基准测试"),
                    ),
                    ("background".into(), json!("rgba(0,0,0,0.65)")),
                    ("fontSize".into(), json!(56)),
                ]),
            },
            label: None,
            disabled: false,
            volume: None,
            playback_rate: None,
            fade_in: None,
            fade_out: None,
            anchor_start: None,
            anchor_end: None,
            link_group: None,
            speed_curve: None,
            volume_envelope: None,
            effects: vec![],
            style: None,
        }],
    }];
    let opts_1080 = CompositorOptions {
        width: 1920,
        height: 1080,
        show_safe_zones: false,
        project_root: None,
    };
    let _ = comp.render_frame(&cap_doc, 0.5, &opts_1080);
    let t0 = Instant::now();
    for i in 0..15 {
        let _ = comp.render_frame(&cap_doc, 0.1 + i as f64 * 0.05, &opts_1080);
    }
    let coretext_caption_ms = (t0.elapsed().as_secs_f64() * 1000.0) / 15.0;

    // 3. 1080p30 Native AVAssetWriter Encode + VivaVideoStreamPool Sequential Decode
    let bench_mp4 = tmp_dir.join("bench_1080p30.mp4");
    let audio_2s = vec![0.1_f32; 48_000 * 2 * 2];
    let t0 = Instant::now();
    encode_video_avassetwriter(
        &bench_mp4,
        NativeVideoCodec::H264,
        1920,
        1080,
        30,
        60,
        &audio_2s,
        &mut |idx| RgbaFrame::new_solid(1920, 1080, [(idx * 3) as u8, 120, 180, 255]).data,
    )?;
    let h264_encode_2s_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut vid_doc = TimelineDocument::default_demo("Video Decode Bench");
    vid_doc.width = 1920;
    vid_doc.height = 1080;
    vid_doc.fps = 30;
    vid_doc.duration = 2.0;
    vid_doc.transitions.clear();
    vid_doc.tracks = vec![Track {
        id: "v1".into(),
        name: "V1".into(),
        hidden: false,
        muted: false,
        locked: false,
        duck_spans: vec![],
        clips: vec![Clip {
            id: "vclip".into(),
            start: 0.0,
            duration: 2.0,
            kind: ClipKind::Video {
                src: bench_mp4.to_string_lossy().into_owned(),
                media_start: 0.0,
                muted: false,
            },
            label: None,
            disabled: false,
            volume: Some(1.0),
            playback_rate: None,
            fade_in: None,
            fade_out: None,
            anchor_start: None,
            anchor_end: None,
            link_group: None,
            speed_curve: None,
            volume_envelope: None,
            effects: vec![],
            style: None,
        }],
    }];

    let vid_comp = RouteCCompositor::new();
    let t0 = Instant::now();
    for f_idx in 0..30 {
        let _ = vid_comp.render_frame(&vid_doc, f_idx as f64 / 30.0, &opts_1080);
    }
    let cold_seq_decode_ms = (t0.elapsed().as_secs_f64() * 1000.0) / 30.0;

    let reexport_mp4 = tmp_dir.join("reexport_1080p30.mp4");
    let full_comp = RouteCCompositor::new();
    let t0 = Instant::now();
    export_sequence(&full_comp, &vid_doc, ExportFormat::Mp4, &reexport_mp4, None)?;
    let full_reexport_2s_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let alpha_mov = tmp_dir.join("alpha_1080p30.mov");
    let t0 = Instant::now();
    export_transparent_mov(
        &comp,
        &cap_doc,
        &alpha_mov,
        AlphaExportMode::Premultiplied,
        true,
        None,
    )?;
    let prores4444_1s_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 4. 48 kHz Zero-Heap-Allocation AudioDspState (60.0s stereo 3-node streaming)
    let reverb_fx = EffectInstance {
        id: "rev".into(),
        effect_type: "builtin.audio-reverb@1".into(),
        enabled: true,
        params: BTreeMap::new(),
    };
    let eq_fx = EffectInstance {
        id: "eq".into(),
        effect_type: "builtin.parametric-eq@1".into(),
        enabled: true,
        params: BTreeMap::new(),
    };
    let comp_fx = EffectInstance {
        id: "cmp".into(),
        effect_type: "builtin.audio-compressor@1".into(),
        enabled: true,
        params: BTreeMap::new(),
    };
    let mut st_rev = AudioDspState::new(48_000, &reverb_fx);
    let mut st_eq = AudioDspState::new(48_000, &eq_fx);
    let mut st_cmp = AudioDspState::new(48_000, &comp_fx);
    let mut block = [[0.25_f32, -0.22_f32]; 512];
    let blocks_60s = (48_000 * 60) / 512;
    let t0 = Instant::now();
    for _ in 0..blocks_60s {
        process_audio_block_no_alloc(&mut st_rev, &mut block, 48_000, &reverb_fx);
        process_audio_block_no_alloc(&mut st_eq, &mut block, 48_000, &eq_fx);
        process_audio_block_no_alloc(&mut st_cmp, &mut block, 48_000, &comp_fx);
    }
    let audio_dsp_60s_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let _ = mix_timeline_audio(&vid_doc, None)?;

    // 5. MetalFX 1080p -> 4K & Vision 1080p CJK+English OCR & SpeechAnalyzer ANE
    let raw_1080 = vec![128_u8; 1920 * 1080 * 4];
    let _ = metalfx_upscale_rgba(&raw_1080, 1920, 1080, 3840, 2160)?;
    let t0 = Instant::now();
    for _ in 0..6 {
        let _ = metalfx_upscale_rgba(&raw_1080, 1920, 1080, 3840, 2160)?;
    }
    let metalfx_4k_ms = (t0.elapsed().as_secs_f64() * 1000.0) / 6.0;

    let cap_png = tmp_dir.join("ocr_1080p.png");
    let cap_rendered = comp.render_frame(&cap_doc, 0.5, &opts_1080);
    save_frame_png(&cap_rendered, &cap_png)?;

    let t0 = Instant::now();
    let fp = vision_image_feature_print(&cap_png)?;
    let feature_print_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Warm once, then measure 1080p CJK+English OCR latency
    let _ = vision_recognize_text(&cap_png)?;
    let t0 = Instant::now();
    let ocr = vision_recognize_text(&cap_png)?;
    let vision_ocr_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let speech_wav = tmp_dir.join("asr_bench.wav");
    tts_synthesize_to_wav(
        "欢迎使用纯原生视频剪辑工作台，现在正在进行苹果神经引擎语音转写速度测试。",
        "zh-CN",
        &speech_wav,
    )?;
    let t0 = Instant::now();
    let _ = CoreAiRuntime::execute(&CoreAiExecutionRequest {
        model_id: "transcribe".into(),
        input_path: Some(speech_wav),
        output_path: None,
        text_prompt: None,
        language: Some("zh-CN".into()),
        custom_coreai_bundle: None,
    })?;
    let speech_asr_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "parity": {
            "builtin_effects_count": cat.len(),
            "camera_log_presets_count": CameraLogPreset::ALL.len(),
            "fc_diagnostic_codes_count": ALL_SUPPORTED_FC_CODES.len(),
        },
        "timeline_1000_clips": {
            "html_kb": (html_1000.len() as f64 / 102.4).round() / 10.0,
            "to_html_ms": round2(to_html_ms),
            "from_html_ms": round2(from_html_ms),
            "validate_ms": round2(validate_ms),
            "magnet_us": round2(magnet_us),
            "git_pack_kb": (pack_bytes.len() as f64 / 102.4).round() / 10.0,
            "git_pack_ms": round2(git_pack_ms),
        },
        "gpu_and_compositor_1080p": {
            "metal_3pass_chain_ms": round2(gpu_3pass_ms),
            "metal_3pass_chain_fps": round1(1000.0 / gpu_3pass_ms),
            "metal_camera_lens_blur_ms": round2(lens_blur_ms),
            "metal_camera_lens_blur_fps": round1(1000.0 / lens_blur_ms),
            "coretext_pingfang_caption_ms": round2(coretext_caption_ms),
            "coretext_pingfang_caption_fps": round1(1000.0 / coretext_caption_ms),
        },
        "video_io_1080p30": {
            "cold_sequential_decode_ms": round2(cold_seq_decode_ms),
            "cold_sequential_decode_fps": round1(1000.0 / cold_seq_decode_ms),
            "avassetwriter_h264_encode_fps": round1(60_000.0 / h264_encode_2s_ms),
            "avassetwriter_h264_realtime_x": round2(2000.0 / h264_encode_2s_ms),
            "full_decode_composite_encode_fps": round1(60_000.0 / full_reexport_2s_ms),
            "full_decode_composite_encode_realtime_x": round2(2000.0 / full_reexport_2s_ms),
            "prores4444_alpha_export_fps": round1(30_000.0 / prores4444_1s_ms),
            "prores4444_alpha_realtime_x": round2(1000.0 / prores4444_1s_ms),
        },
        "audio_48khz_stereo": {
            "zero_alloc_3node_60s_ms": round2(audio_dsp_60s_ms),
            "zero_alloc_3node_realtime_x": round1(60_000.0 / audio_dsp_60s_ms),
        },
        "apple_silicon_ai": {
            "metalfx_1080p_to_4k_ms": round2(metalfx_4k_ms),
            "metalfx_1080p_to_4k_fps": round1(1000.0 / metalfx_4k_ms),
            "vision_feature_print_dim": fp.len(),
            "vision_feature_print_ms": round2(feature_print_ms),
            "vision_cjk_ocr_hits": ocr.len(),
            "vision_cjk_ocr_ms": round2(vision_ocr_ms),
            "speech_analyzer_mandarin_ms": round1(speech_asr_ms),
        }
    }))
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Packages a self-contained, Hardened-Runtime code-signed macOS `Viva.app` bundle containing
/// both `viva-app` (GPUI desktop workbench) and `viva` (sidecar CLI & embedded MCP server).
pub fn build_macos_app_bundle(output_app: &Path, sign_identity: &str) -> Result<Value> {
    let cur_exe = std::env::current_exe().context("Failed to locate current viva executable")?;
    let bin_dir = cur_exe
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Invalid executable parent directory"))?;
    let viva_cli_bin = cur_exe.clone();
    let viva_app_bin = bin_dir.join("viva-app");
    if !viva_app_bin.is_file() {
        bail!(
            "Sibling desktop binary not found at {}; build both binaries first with `cargo build --release`",
            viva_app_bin.display()
        );
    }

    if output_app.exists() {
        fs::remove_dir_all(output_app)
            .with_context(|| format!("Failed to clean existing {}", output_app.display()))?;
    }

    let contents_dir = output_app.join("Contents");
    let macos_dir = contents_dir.join("MacOS");
    let resources_dir = contents_dir.join("Resources");
    fs::create_dir_all(&macos_dir)?;
    fs::create_dir_all(&resources_dir)?;

    let dst_app = macos_dir.join("viva-app");
    let dst_cli = macos_dir.join("viva");
    fs::copy(&viva_app_bin, &dst_app)?;
    fs::copy(&viva_cli_bin, &dst_cli)?;
    fs::set_permissions(&dst_app, fs::Permissions::from_mode(0o755))?;
    fs::set_permissions(&dst_cli, fs::Permissions::from_mode(0o755))?;

    fs::write(contents_dir.join("PkgInfo"), b"APPLVIVA")?;
    fs::write(resources_dir.join("AppIcon.icns"), EMBEDDED_APP_ICON_ICNS)?;

    let ver = env!("CARGO_PKG_VERSION");
    let info_plist = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>zh_CN</string>
    <key>CFBundleDisplayName</key>
    <string>Viva</string>
    <key>CFBundleExecutable</key>
    <string>viva-app</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIconName</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>sh.viva.studio</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Viva</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>{ver}</string>
    <key>CFBundleVersion</key>
    <string>{ver}</string>
    <key>LSMinimumSystemVersion</key>
    <string>15.0</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.video</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>Viva 使用麦克风录制画外音配音与口播素材。</string>
    <key>NSSpeechRecognitionUsageDescription</key>
    <string>Viva 使用端侧 Apple Speech 神经引擎为视频生成逐字时间轴字幕。</string>
    <key>NSCameraUsageDescription</key>
    <string>Viva 支持拍摄并直接导入本地口播视频素材。</string>
    <key>NSAppleEventsUsageDescription</key>
    <string>Viva 使用系统对话框选择导入本地音视频素材。</string>
</dict>
</plist>
"#
    );
    fs::write(contents_dir.join("Info.plist"), info_plist)?;

    // Sign nested sidecar CLI first, then top-level Viva.app with Hardened Runtime (`--options runtime`)
    for target in [&dst_cli as &Path, &dst_app as &Path, output_app] {
        let out = Command::new("/usr/bin/codesign")
            .args([
                "--force",
                "--options",
                "runtime",
                "--timestamp=none",
                "--sign",
                sign_identity,
            ])
            .arg(target)
            .output()
            .context("Failed to execute /usr/bin/codesign")?;
        if !out.status.success() {
            bail!(
                "codesign failed on {}: {}",
                target.display(),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    let verify = Command::new("/usr/bin/codesign")
        .args(["--verify", "--deep", "--strict"])
        .arg(output_app)
        .output()
        .context("Failed to verify codesign on Viva.app")?;
    if !verify.status.success() {
        bail!(
            "codesign --verify failed on {}: {}",
            output_app.display(),
            String::from_utf8_lossy(&verify.stderr)
        );
    }

    let app_bytes = fs::metadata(&dst_app)?.len();
    let cli_bytes = fs::metadata(&dst_cli)?.len();

    Ok(json!({
        "ok": true,
        "bundle_path": output_app.canonicalize().unwrap_or_else(|_| output_app.to_path_buf()),
        "bundle_identifier": "sh.viva.studio",
        "version": ver,
        "hardened_runtime": true,
        "codesign_verified": true,
        "icon_bundled": true,
        "icon_bytes": EMBEDDED_APP_ICON_ICNS.len(),
        "viva_app_bytes": app_bytes,
        "viva_cli_bytes": cli_bytes,
        "total_bundle_mb": round2((app_bytes + cli_bytes) as f64 / (1024.0 * 1024.0)),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_healthy_m1_pro_report() -> Value {
        json!({
            "version": "0.4.0",
            "timeline_1000_clips": {
                "to_html_ms": 4.2,
                "from_html_ms": 8.5,
                "validate_ms": 3.1,
                "magnet_us": 62.4,
                "git_pack_ms": 9.8
            },
            "gpu_and_compositor_1080p": {
                "metal_3pass_chain_ms": 5.4,
                "metal_camera_lens_blur_ms": 7.9,
                "coretext_pingfang_caption_ms": 6.3
            },
            "video_io_1080p30": {
                "cold_sequential_decode_ms": 8.1,
                "avassetwriter_h264_realtime_x": 4.2,
                "full_decode_composite_encode_realtime_x": 2.9,
                "prores4444_alpha_realtime_x": 2.1
            },
            "audio_48khz_stereo": {
                "zero_alloc_3node_60s_ms": 118.4,
                "zero_alloc_3node_realtime_x": 506.8
            },
            "apple_silicon_ai": {
                "metalfx_1080p_to_4k_ms": 18.2,
                "vision_cjk_ocr_ms": 195.0,
                "speech_analyzer_mandarin_ms": 920.5
            }
        })
    }

    #[test]
    fn embedded_app_icon_icns_has_valid_header_and_size() {
        assert!(
            EMBEDDED_APP_ICON_ICNS.starts_with(b"icns"),
            "embedded AppIcon.icns must start with Apple ICNS magic bytes"
        );
        assert!(
            EMBEDDED_APP_ICON_ICNS.len() > 10_000,
            "embedded AppIcon.icns unexpectedly small: {} bytes",
            EMBEDDED_APP_ICON_ICNS.len()
        );
    }

    #[test]
    fn default_perf_budgets_json_parses_cleanly() {
        let budgets: PerfBudgets =
            serde_json::from_str(DEFAULT_PERF_BUDGETS_JSON).expect("embedded budgets must parse");
        assert_eq!(budgets.schema_version, 1);
        assert!(budgets.timeline_1000_clips.to_html_ms_max > 0.0);
        assert!(budgets.gpu_and_compositor_1080p.metal_3pass_chain_ms_max > 0.0);
        assert!(budgets.video_io_1080p30.avassetwriter_h264_realtime_x_min > 0.0);
        assert!(budgets.audio_48khz_stereo.zero_alloc_3node_realtime_x_min > 0.0);
        assert!(budgets.apple_silicon_ai.speech_analyzer_mandarin_ms_max > 0.0);
    }

    #[test]
    fn evaluate_perf_budgets_passes_healthy_m1_pro_report() {
        let budgets: PerfBudgets = serde_json::from_str(DEFAULT_PERF_BUDGETS_JSON).unwrap();
        let report = sample_healthy_m1_pro_report();
        let eval = evaluate_perf_budgets(&report, &budgets).expect("evaluation must succeed");
        assert!(eval.passed, "expected healthy report to pass: {eval:?}");
        assert_eq!(eval.checks.len(), 17);
        assert!(eval.failures.is_empty());

        let summary = format_budget_summary_table(&eval, "test");
        assert!(summary.contains("[PASS]"));
        assert!(!summary.contains("[FAIL]"));
        assert!(summary.contains("17/17 metrics within budget"));
    }

    #[test]
    fn evaluate_perf_budgets_catches_latency_and_throughput_regressions() {
        let budgets: PerfBudgets = serde_json::from_str(DEFAULT_PERF_BUDGETS_JSON).unwrap();
        let mut report = sample_healthy_m1_pro_report();
        // Trigger a Max latency overshoot and a Min throughput undershoot.
        report["gpu_and_compositor_1080p"]["metal_3pass_chain_ms"] = json!(24.5);
        report["video_io_1080p30"]["avassetwriter_h264_realtime_x"] = json!(0.85);
        report["audio_48khz_stereo"]["zero_alloc_3node_realtime_x"] = json!(99.5);

        let eval = evaluate_perf_budgets(&report, &budgets).expect("evaluation must succeed");
        assert!(!eval.passed);
        assert_eq!(eval.checks.len(), 17);
        assert_eq!(eval.failures.len(), 3);

        let failed_metrics: Vec<(&str, BudgetLimitKind)> = eval
            .failures
            .iter()
            .map(|f| (f.metric.as_str(), f.kind))
            .collect();
        assert_eq!(
            failed_metrics,
            vec![
                (
                    "gpu_and_compositor_1080p.metal_3pass_chain_ms",
                    BudgetLimitKind::Max
                ),
                (
                    "video_io_1080p30.avassetwriter_h264_realtime_x",
                    BudgetLimitKind::Min
                ),
                (
                    "audio_48khz_stereo.zero_alloc_3node_realtime_x",
                    BudgetLimitKind::Min
                ),
            ]
        );

        let summary = format_budget_summary_table(&eval, "test");
        assert!(summary.contains("[FAIL]"));
        assert!(summary.contains("3/17 metrics regressed"));
    }
}
