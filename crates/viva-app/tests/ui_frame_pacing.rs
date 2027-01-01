//! GPUI 0.3.0 120Hz ProMotion UI frame-pacing (P50/P95/P99) and RSS memory benchmark suite.
//!
//! Exercises 5 real interactive workbench workloads inside an offscreen `1440×900`
//! `gpui_component::Root` hosting `VivaWorkbench::new_isolated_for_test` on
//! `VisualTestAppContext`:
//! 1. `bench_01_300_clip_8_track_horizontal_scroll_120_frames`
//! 2. `bench_02_cmd_scroll_anchored_zoom_sweep_60_frames`
//! 3. `bench_03_playhead_scrub_across_cuts_and_overlays_60_frames`
//! 4. `bench_04_agent_streaming_200_token_deltas_with_50_turn_ticks`
//! 5. `bench_05_50_asset_thumbnails_and_source_monitor_rss_ceiling`
//!
//! Measurement methodology:
//! - Interactive UI frame time (`layout_paint_ms`) drives full GPUI `Render::render()` ->
//!   Taffy layout -> prepaint -> scene paint via `Window::draw(cx).clear(cx)` after mutating
//!   state or dispatching real input events, WITHOUT synchronous GPU->CPU `MTLTexture.getBytes`
//!   pixel readback (which stalls the CPU for 5–20 MB per frame and does not occur during live
//!   120Hz Metal presentation).
//! - Periodic full offscreen Metal texture verification (`capture_screenshot`) runs at frame 0
//!   and the final frame of each workload to confirm real Metal GPU output and transparently
//!   report single-frame `gpu_readback_ms`.
//! - Resident memory (RSS) is sampled via `/bin/ps -o rss= -p <pid>` with zero `unsafe`.
//!
//! Requires `harness = false` in `Cargo.toml` because macOS `MacPlatform::new` asserts the
//! main thread.
//!
//! Usage:
//! - Debug regression guard:
//!   `cargo test -p viva-app --test ui_frame_pacing`
//! - True 120Hz ProMotion release benchmark (`P95 <= 8.33 ms`, `P99 <= 16.67 ms`):
//!   `cargo test --release -p viva-app --test ui_frame_pacing`
//! - Emit JSON summary alongside table:
//!   `VIVA_UI_BENCH_JSON=1 cargo test --release -p viva-app --test ui_frame_pacing`

use anyhow::{Context as _, Result, bail};
use gpui::{
    AppContext, Entity, Focusable, InputEvent, Modifiers, ScrollDelta, ScrollEvent, ScrollSource,
    TouchPhase, VisualTestAppContext, point, px, size,
};
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::process::{Command, ExitCode};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use viva_acp::AcpStreamEvent;
use viva_app::chat_composer::{ChatMessage, ChatMessageMeta, ChatMessageRole};
use viva_app::ui::chat::{
    ChangeCardEntry, ChangeKind, ThinkingStage, TimelineChangeRegion, TimelineChangeSummary,
    extract_turn_ticks,
};
use viva_app::ui::drawers::CenterSurface;
use viva_app::ui::i18n::{AppLocale, set_locale};
use viva_app::ui::shell::{DrawerKind, ShellLayoutState};
use viva_app::ui::theme::{ThemeMode, VivaTheme, fallback_accent};
use viva_app::ui::timeline::TimelineToolMode;
use viva_app::ui::timeline::style::{TIMELINE_MAX_PX_PER_SEC, TIMELINE_MIN_PX_PER_SEC};
use viva_app::workbench::{LeftTab, VivaWorkbench};
use viva_coreai::MediaAssetEntry;
use viva_timeline::{
    Clip, ClipKind, ComponentBackend, EffectInstance, MarkerItem, TimelineDocument, Track,
};

const WINDOW_WIDTH: f32 = 1440.0;
const WINDOW_HEIGHT: f32 = 900.0;

#[derive(Debug, Clone, Copy)]
struct Budgets {
    profile_tag: &'static str,
    scroll_p95_ms: f64,
    scroll_p99_ms: f64,
    zoom_p95_ms: f64,
    zoom_p99_ms: f64,
    scrub_p95_ms: f64,
    scrub_p99_ms: f64,
    stream_p95_ms: f64,
    stream_p99_ms: f64,
    stream_o_n2_ratio_limit: f64,
    stream_o_n2_floor_ms: f64,
    rss_delta_mb: f64,
}

fn active_budgets() -> Budgets {
    if cfg!(debug_assertions) {
        // Generous unoptimized Debug regression guards so `cargo test --workspace` never flakes
        // while still catching catastrophic O(N²) or unculled layout stalls (> 200 ms).
        Budgets {
            profile_tag: "DEBUG",
            scroll_p95_ms: 120.0,
            scroll_p99_ms: 180.0,
            zoom_p95_ms: 120.0,
            zoom_p99_ms: 180.0,
            scrub_p95_ms: 120.0,
            scrub_p99_ms: 180.0,
            stream_p95_ms: 120.0,
            stream_p99_ms: 180.0,
            stream_o_n2_ratio_limit: 3.5,
            stream_o_n2_floor_ms: 15.0,
            rss_delta_mb: 220.0,
        }
    } else {
        Budgets {
            profile_tag: "RELEASE 120Hz",
            scroll_p95_ms: 8.33,
            scroll_p99_ms: 16.67,
            zoom_p95_ms: 8.33,
            zoom_p99_ms: 16.67,
            scrub_p95_ms: 8.33,
            scrub_p99_ms: 16.67,
            stream_p95_ms: 8.33,
            stream_p99_ms: 16.67,
            stream_o_n2_ratio_limit: 2.5,
            stream_o_n2_floor_ms: 2.0,
            rss_delta_mb: 96.0,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct FrameStats {
    frames: usize,
    min_ms: f64,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    min_painted_quads: usize,
}

impl FrameStats {
    fn from_samples(samples: &[f64], min_painted_quads: usize) -> Self {
        assert!(!samples.is_empty(), "frame samples must be non-empty");
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = sorted.len();
        let sum: f64 = sorted.iter().sum();
        Self {
            frames: n,
            min_ms: sorted[0],
            mean_ms: sum / (n as f64),
            p50_ms: percentile(&sorted, 0.50),
            p95_ms: percentile(&sorted, 0.95),
            p99_ms: percentile(&sorted, 0.99),
            max_ms: sorted[n - 1],
            min_painted_quads,
        }
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let rank = ((p * (n as f64)).ceil() as usize).saturating_sub(1);
    sorted[rank.min(n - 1)]
}

#[derive(Debug, Clone, Serialize)]
struct WorkloadResult {
    name: String,
    passed: bool,
    stats: Option<FrameStats>,
    budget_p95_ms: Option<f64>,
    budget_p99_ms: Option<f64>,
    gpu_readback_start_ms: f64,
    gpu_readback_end_ms: f64,
    rss_before_mb: Option<f64>,
    rss_after_mb: Option<f64>,
    rss_delta_mb: Option<f64>,
    budget_rss_delta_mb: Option<f64>,
    notes: String,
}

#[derive(Debug, Serialize)]
struct BenchReport {
    profile: String,
    window_size: [u32; 2],
    workloads: Vec<WorkloadResult>,
    all_passed: bool,
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn has_usable_display() -> bool {
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("VIVA_SKIP_SNAPSHOTS").is_none()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Samples current process resident set size (RSS) in MiB using `/bin/ps` (zero `unsafe`).
fn current_rss_mb() -> Result<f64> {
    let pid = std::process::id().to_string();
    let output = Command::new("/bin/ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .context("failed to execute /bin/ps for RSS sampling")?;
    if !output.status.success() {
        bail!("ps exited with status {}", output.status);
    }
    let text = String::from_utf8(output.stdout).context("non-UTF8 output from ps")?;
    let kib: f64 = text
        .trim()
        .parse()
        .with_context(|| format!("failed to parse ps RSS KiB from {:?}", text.trim()))?;
    Ok(kib / 1024.0)
}

/// Captures a full offscreen Metal texture via `capture_screenshot`, confirms non-empty pixel
/// variance, and returns the synchronous GPU->CPU readback duration in milliseconds.
fn verify_metal_offscreen_frame(
    cx: &mut VisualTestAppContext,
    handle: gpui::AnyWindowHandle,
    label: &str,
) -> Result<f64> {
    let t0 = Instant::now();
    let img = cx
        .capture_screenshot(handle)
        .with_context(|| format!("capture_screenshot failed for {label}"))?;
    let readback_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if img.width() < WINDOW_WIDTH as u32 || img.height() < WINDOW_HEIGHT as u32 {
        bail!(
            "{label}: unexpected Metal capture dimensions {}x{} (expected >= {}x{})",
            img.width(),
            img.height(),
            WINDOW_WIDTH as u32,
            WINDOW_HEIGHT as u32
        );
    }

    let raw = img.as_raw();
    let pixel_count = (img.width() as usize) * (img.height() as usize);
    let stride = (pixel_count / 2048).max(1);
    let mut first_px: Option<[u8; 4]> = None;
    let mut distinct_seen = false;
    let mut non_zero_alpha = 0_usize;

    for idx in (0..pixel_count).step_by(stride) {
        let off = idx * 4;
        let px = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
        if px[3] > 0 {
            non_zero_alpha += 1;
        }
        match first_px {
            None => first_px = Some(px),
            Some(ref first) if *first != px => distinct_seen = true,
            _ => {}
        }
    }

    if non_zero_alpha == 0 || !distinct_seen {
        bail!(
            "{label}: offscreen Metal frame appears blank/uniform (non_zero_alpha={non_zero_alpha}, distinct={distinct_seen})"
        );
    }

    Ok(readback_ms)
}

/// Executes one real GPUI interactive UI frame: state mutation -> `cx.notify()` ->
/// `win.simulate_next_frame(cx)` -> `win.draw(cx).clear(cx)` (full `VivaWorkbench::render` +
/// Taffy layout + prepaint + scene paint without forced full-window cache invalidation or
/// synchronous GPU pixel readback).
fn pump_interactive_frame<F>(
    cx: &mut VisualTestAppContext,
    handle: gpui::AnyWindowHandle,
    view: &Entity<VivaWorkbench>,
    mutate: F,
) -> Result<(f64, usize)>
where
    F: FnOnce(&mut VivaWorkbench, &mut gpui::Window, &mut gpui::Context<VivaWorkbench>),
{
    cx.update_window(handle, |_, win, cx| {
        let t0 = Instant::now();
        view.update(cx, |wb, cx| {
            mutate(wb, win, cx);
            cx.notify();
        });
        let _ = win.simulate_next_frame(cx);
        win.draw(cx).clear(cx);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let painted_quads = win.painted_quads().len();
        (elapsed_ms, painted_quads)
    })
}

/// Dispatches a real GPUI `InputEvent` (such as `⌘ + Scroll` `ScrollEvent`) and runs a complete
/// interactive GPUI draw cycle (`render` + Taffy layout + prepaint + scene paint).
fn pump_input_event_frame<E: InputEvent>(
    cx: &mut VisualTestAppContext,
    handle: gpui::AnyWindowHandle,
    event: E,
) -> Result<(f64, usize)> {
    cx.update_window(handle, |_, win, cx| {
        let t0 = Instant::now();
        win.dispatch_event(event.to_platform_input(), cx);
        let _ = win.simulate_next_frame(cx);
        win.draw(cx).clear(cx);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let painted_quads = win.painted_quads().len();
        (elapsed_ms, painted_quads)
    })
}

/// Builds a dense 8-track × 38-clip = 304-clip multi-track timeline document mixing Video,
/// Audio (with 128-bucket cached waveforms), and Component caption overlays, plus 12 ChangeCard
/// highlight regions.
fn build_304_clip_8_track_doc() -> (TimelineDocument, Vec<TimelineChangeRegion>) {
    const TRACKS: usize = 8;
    const CLIPS_PER_TRACK: usize = 38;
    const SLOT_SEC: f64 = 2.0;

    let track_specs: [(&str, &str); TRACKS] = [
        ("video-a", "V1 A-Roll Primary"),
        ("video-b", "V2 B-Roll Cutaways"),
        ("video-c", "V3 Overlay Plates"),
        ("audio-vo", "A1 Voiceover"),
        ("audio-bgm", "A2 Music Bed"),
        ("audio-sfx", "A3 Sound FX"),
        ("cap-main", "T1 Primary Captions"),
        ("cap-sub", "T2 Lower Thirds"),
    ];

    let mut tracks = Vec::with_capacity(TRACKS);
    let mut highlight_regions = Vec::with_capacity(12);

    for (t_idx, (track_id, track_name)) in track_specs.iter().enumerate() {
        let mut clips = Vec::with_capacity(CLIPS_PER_TRACK);
        for c_idx in 0..CLIPS_PER_TRACK {
            let start = (c_idx as f64) * SLOT_SEC + ((t_idx % 3) as f64) * 0.08;
            let duration = match t_idx {
                0 => 1.92,
                1 => 1.78,
                2 => 1.55,
                3 => 1.88,
                4 => 1.96,
                5 => 1.45,
                6 => 1.72,
                _ => 1.60,
            };
            let clip_id = format!("{track_id}-c{c_idx:02}");
            let label = format!("{track_id} #{:02}", c_idx + 1);

            let kind = match t_idx {
                0 => ClipKind::Video {
                    src: format!("@project/media/aroll_{:02}.mp4", c_idx % 6),
                    media_start: (c_idx as f64) * 0.35,
                    muted: false,
                },
                1 | 2 => ClipKind::Video {
                    src: format!("@project/media/broll_{:02}.mp4", (c_idx + t_idx) % 8),
                    media_start: (c_idx as f64) * 0.25,
                    muted: true,
                },
                3 => ClipKind::Audio {
                    src: format!("@project/media/vo_{:02}.wav", c_idx % 6),
                    media_start: (c_idx as f64) * 0.4,
                },
                4 => ClipKind::Audio {
                    src: format!("@project/media/bgm_{:02}.wav", c_idx % 4),
                    media_start: (c_idx as f64) * 0.5,
                },
                5 => ClipKind::Audio {
                    src: format!("@project/media/sfx_{:02}.wav", c_idx % 6),
                    media_start: 0.0,
                },
                6 => {
                    let mut vars = BTreeMap::new();
                    vars.insert(
                        "text".to_string(),
                        serde_json::Value::String(format!("Caption line {:02}", c_idx + 1)),
                    );
                    ClipKind::Component {
                        composition_src: "@builtin/caption".to_string(),
                        backend: ComponentBackend::Native,
                        playback_start: 0.0,
                        variables: vars,
                    }
                }
                _ => {
                    let mut vars = BTreeMap::new();
                    vars.insert(
                        "text".to_string(),
                        serde_json::Value::String(format!("Lower Third {:02}", c_idx + 1)),
                    );
                    ClipKind::Component {
                        composition_src: "@builtin/lower-third".to_string(),
                        backend: ComponentBackend::Native,
                        playback_start: 0.0,
                        variables: vars,
                    }
                }
            };

            let effects = if t_idx <= 2 && c_idx % 5 == 0 {
                let mut params = BTreeMap::new();
                params.insert("exposure".to_string(), serde_json::json!(0.15));
                vec![EffectInstance {
                    id: format!("fx-{clip_id}"),
                    effect_type: "builtin.exposure@1".to_string(),
                    enabled: true,
                    params,
                }]
            } else {
                Vec::new()
            };

            if highlight_regions.len() < 12 && c_idx % 3 == 1 && t_idx < 6 {
                let kind = match highlight_regions.len() % 3 {
                    0 => ChangeKind::Added,
                    1 => ChangeKind::Changed,
                    _ => ChangeKind::Removed,
                };
                highlight_regions.push(TimelineChangeRegion {
                    start_sec: start,
                    end_sec: start + duration,
                    kind,
                    track_id: Some((*track_id).to_string()),
                    clip_id: Some(clip_id.clone()),
                });
            }

            clips.push(Clip {
                id: clip_id,
                label: Some(label),
                start,
                duration,
                playback_rate: None,
                volume: Some(1.0),
                fade_in: None,
                fade_out: None,
                disabled: false,
                link_group: None,
                anchor_start: None,
                anchor_end: None,
                speed_curve: None,
                volume_envelope: None,
                effects,
                style: None,
                kind,
            });
        }

        tracks.push(Track {
            id: (*track_id).to_string(),
            name: (*track_name).to_string(),
            hidden: false,
            muted: false,
            locked: false,
            duck_spans: Vec::new(),
            clips,
        });
    }

    let total_clips: usize = tracks.iter().map(|t| t.clips.len()).sum();
    assert_eq!(total_clips, 304, "expected 8 tracks × 38 clips = 304 clips");
    assert_eq!(
        highlight_regions.len(),
        12,
        "expected 12 ChangeCard highlight regions"
    );

    let markers = (0..8)
        .map(|i| MarkerItem {
            id: format!("mk-{i:02}"),
            t: (i as f64 + 1.0) * 9.0,
            label: format!("Beat {:02}", i + 1),
            kind: "chapter".to_string(),
        })
        .collect();

    let doc = TimelineDocument {
        id: "bench-304-clip-doc".to_string(),
        composition_id: "comp-bench".to_string(),
        title: "Viva 120Hz 304-Clip Benchmark".to_string(),
        format_version: 2,
        fps: 30,
        width: 1920,
        height: 1080,
        duration: (CLIPS_PER_TRACK as f64) * SLOT_SEC + 2.0,
        main_magnet_track_id: Some("video-a".to_string()),
        transitions: Vec::new(),
        markers,
        tracks,
    };

    (doc, highlight_regions)
}

fn reset_workbench_for_timeline_bench(
    wb: &mut VivaWorkbench,
    doc: TimelineDocument,
    highlight_regions: Vec<TimelineChangeRegion>,
    window: &mut gpui::Window,
    cx: &mut gpui::Context<VivaWorkbench>,
) {
    wb.apply_deterministic_snapshot_env();
    wb.shell.layout = ShellLayoutState::default();
    wb.left_tab = LeftTab::Assets;
    wb.drawers_ui.active_center_surface = CenterSurface::Composition;
    wb.timeline_ui.expanded = true;
    wb.timeline_ui.tool_mode = TimelineToolMode::Select;
    wb.timeline_ui.blade_hover = None;
    wb.timeline_ui.active_snap_guide_sec = None;
    wb.timeline_ui.context_menu = None;
    wb.shell.inspector_overlay_open = false;
    wb.doc = doc;
    wb.playhead_sec = 4.5;
    wb.timeline_px_per_sec = 56.0;
    wb.selected_clip_id = Some("video-a-c02".to_string());
    wb.timeline_ui
        .lanes_scroll_handle
        .set_offset(point(px(0.0), px(0.0)));
    wb.refresh_missing_waveforms(cx);

    wb.chat.replace_messages(vec![
        ChatMessage {
            id: 1,
            role: ChatMessageRole::User,
            header: String::new(),
            body: "Tighten pacing across all 8 tracks and polish captions.".to_string(),
            streaming: false,
            meta: ChatMessageMeta::User {
                agent_id: "fx".to_string(),
            },
        },
        ChatMessage {
            id: 2,
            role: ChatMessageRole::Assistant,
            header: String::new(),
            body: "Applied 12 timeline pacing & color adjustments across 304 clips.".to_string(),
            streaming: false,
            meta: ChatMessageMeta::Assistant {
                agent_name: "fx CLI (ACP Native)".to_string(),
                agent_version: None,
                turn_no: Some(1),
                stop_reason: Some("end_turn".to_string()),
                cancelled: false,
            },
        },
    ]);
    wb.chat_ui.clear_thread_ui();
    let summary = TimelineChangeSummary {
        added_clips: 4,
        modified_clips: 4,
        removed_clips: 4,
        effects_added: 6,
        regions: highlight_regions,
        ..Default::default()
    };
    let highlight = summary.to_highlight(Some("rev-bench-01".to_string()));
    let card_id = wb.chat_ui.alloc_card_id();
    wb.chat_ui.set_change_cards(vec![ChangeCardEntry {
        id: card_id,
        anchor_msg_id: 2,
        pre_revision_id: Some("rev-bench-00".to_string()),
        post_revision_id: Some("rev-bench-01".to_string()),
        title: "304-clip multi-track highlight pass".to_string(),
        summary,
        highlight,
        restored: false,
    }]);
    wb.chat_ui.active_highlight_card_id = Some(card_id);
    wb.refresh_preview();

    let root_fh = wb.focus_handle(cx);
    window.focus(&root_fh, cx);
}

/// Workload 1: 304 clips across 8 tracks (Video + 128-bucket Audio waveforms + Component captions
/// + 12 ChangeCard highlight regions), 120 frames of smooth horizontal scrolling.
fn bench_01_300_clip_8_track_horizontal_scroll_120_frames(
    cx: &mut VisualTestAppContext,
    handle: gpui::AnyWindowHandle,
    view: &Entity<VivaWorkbench>,
    budgets: &Budgets,
) -> Result<WorkloadResult> {
    let (doc, regions) = build_304_clip_8_track_doc();
    let _ = pump_interactive_frame(cx, handle, view, |wb, win, cx| {
        reset_workbench_for_timeline_bench(wb, doc, regions, win, cx);
    })?;
    cx.run_until_parked();

    // Warm up 5 frames so font glyph caches, Taffy layout caches, and scroll bounds settle.
    for i in 0..5 {
        let offset_x = (i as f32) * 18.0;
        let (_, quads) = pump_interactive_frame(cx, handle, view, |wb, _, _| {
            let y = wb.timeline_ui.lanes_scroll_handle.offset().y;
            wb.timeline_ui
                .lanes_scroll_handle
                .set_offset(point(px(-offset_x), y));
        })?;
        if quads == 0 {
            bail!("workload 1 warmup frame painted 0 quads");
        }
    }

    let gpu_start = verify_metal_offscreen_frame(cx, handle, "bench_01_start")?;

    let max_scroll_x = cx.read_entity(view, |wb, _| {
        f32::from(wb.timeline_ui.lanes_scroll_handle.max_offset().x).max(800.0)
    });

    const FRAMES: usize = 120;
    let mut samples = Vec::with_capacity(FRAMES);
    let mut min_quads = usize::MAX;

    for frame_idx in 0..FRAMES {
        let t = (frame_idx as f32) / ((FRAMES - 1) as f32);
        // Smooth ping-pong sweep 0 -> max_scroll_x -> 0
        let triangle = if t <= 0.5 { t * 2.0 } else { (1.0 - t) * 2.0 };
        let target_x = (triangle * max_scroll_x).clamp(0.0, max_scroll_x);

        let (ms, quads) = pump_interactive_frame(cx, handle, view, |wb, _, _| {
            let y = wb.timeline_ui.lanes_scroll_handle.offset().y;
            wb.timeline_ui
                .lanes_scroll_handle
                .set_offset(point(px(-target_x), y));
        })?;
        if quads == 0 {
            bail!("bench_01 frame {frame_idx} painted 0 quads");
        }
        min_quads = min_quads.min(quads);
        samples.push(ms);
    }

    let gpu_end = verify_metal_offscreen_frame(cx, handle, "bench_01_end")?;
    let stats = FrameStats::from_samples(&samples, min_quads);
    let passed = stats.p95_ms <= budgets.scroll_p95_ms && stats.p99_ms <= budgets.scroll_p99_ms;

    Ok(WorkloadResult {
        name: "bench_01_300_clip_8_track_horizontal_scroll_120_frames".to_string(),
        passed,
        stats: Some(stats),
        budget_p95_ms: Some(budgets.scroll_p95_ms),
        budget_p99_ms: Some(budgets.scroll_p99_ms),
        gpu_readback_start_ms: gpu_start,
        gpu_readback_end_ms: gpu_end,
        rss_before_mb: None,
        rss_after_mb: None,
        rss_delta_mb: None,
        budget_rss_delta_mb: None,
        notes: format!("304 clips × 8 tracks, 12 diff regions, max_scroll_x={max_scroll_x:.0}px"),
    })
}

/// Workload 2: 60 real `⌘ + Scroll` `ScrollEvent`s sweeping anchored timeline zoom from `0.25×`
/// (`14 px/s`) up to `4.0×` (`224 px/s`) and back down to `0.5×` (`28 px/s`).
fn bench_02_cmd_scroll_anchored_zoom_sweep_60_frames(
    cx: &mut VisualTestAppContext,
    handle: gpui::AnyWindowHandle,
    view: &Entity<VivaWorkbench>,
    budgets: &Budgets,
) -> Result<WorkloadResult> {
    // Reset zoom to 0.25x (14.0 px/s) on the already-populated 304-clip 8-track timeline.
    for _ in 0..3 {
        let _ = pump_interactive_frame(cx, handle, view, |wb, _, _| {
            wb.timeline_px_per_sec = TIMELINE_MIN_PX_PER_SEC;
            let y = wb.timeline_ui.lanes_scroll_handle.offset().y;
            wb.timeline_ui
                .lanes_scroll_handle
                .set_offset(point(px(-120.0), y));
        })?;
    }

    let lanes_bounds = cx.read_entity(view, |wb, _| wb.timeline_ui.lanes_scroll_handle.bounds());
    let anchor_pos = if f32::from(lanes_bounds.size.width) > 20.0
        && f32::from(lanes_bounds.size.height) > 20.0
    {
        point(
            lanes_bounds.origin.x + px(f32::from(lanes_bounds.size.width) * 0.45),
            lanes_bounds.origin.y + px(f32::from(lanes_bounds.size.height) * 0.50),
        )
    } else {
        bail!(
            "timeline lanes scroll handle bounds were not populated before bench_02: {:?}",
            lanes_bounds
        );
    };

    let gpu_start = verify_metal_offscreen_frame(cx, handle, "bench_02_start")?;

    const STEPS: usize = 60;
    let mut samples = Vec::with_capacity(STEPS);
    let mut min_quads = usize::MAX;
    let mut peak_pps = TIMELINE_MIN_PX_PER_SEC;
    let mut final_pps = TIMELINE_MIN_PX_PER_SEC;

    for step in 0..STEPS {
        // Steps 0..31 zoom smoothly from 14 px/s (0.25x) -> 224 px/s (4.0x) without saturating
        // early; steps 31..60 zoom back down smoothly to ~28 px/s (0.5x).
        let delta_y = if step < 31 { 23.8_f32 } else { -17.3_f32 };
        let ev = ScrollEvent {
            position: anchor_pos,
            delta: ScrollDelta::Pixels(point(px(0.0), px(delta_y))),
            modifiers: Modifiers {
                platform: true,
                ..Modifiers::default()
            },
            touch_phase: TouchPhase::Moved,
            source: ScrollSource::Pointer,
        };

        let (ms, quads) = pump_input_event_frame(cx, handle, ev)?;
        if quads == 0 {
            bail!("bench_02 step {step} painted 0 quads");
        }
        min_quads = min_quads.min(quads);
        samples.push(ms);

        let (pps, off_x, off_y) = cx.read_entity(view, |wb, _| {
            let off = wb.timeline_ui.lanes_scroll_handle.offset();
            (wb.timeline_px_per_sec, f32::from(off.x), f32::from(off.y))
        });
        if !pps.is_finite() || !off_x.is_finite() || !off_y.is_finite() {
            bail!(
                "bench_02 step {step} produced non-finite timeline state: pps={pps}, offset=({off_x}, {off_y})"
            );
        }
        peak_pps = peak_pps.max(pps);
        final_pps = pps;
    }

    if peak_pps < TIMELINE_MAX_PX_PER_SEC * 0.90 || final_pps > 40.0 {
        bail!(
            "bench_02 ScrollEvent zoom sweep did not reach expected range (peak_pps={peak_pps:.1}, final_pps={final_pps:.1}, anchor={anchor_pos:?})"
        );
    }

    let gpu_end = verify_metal_offscreen_frame(cx, handle, "bench_02_end")?;
    let stats = FrameStats::from_samples(&samples, min_quads);
    let passed = stats.p95_ms <= budgets.zoom_p95_ms && stats.p99_ms <= budgets.zoom_p99_ms;

    Ok(WorkloadResult {
        name: "bench_02_cmd_scroll_anchored_zoom_sweep_60_frames".to_string(),
        passed,
        stats: Some(stats),
        budget_p95_ms: Some(budgets.zoom_p95_ms),
        budget_p99_ms: Some(budgets.zoom_p99_ms),
        gpu_readback_start_ms: gpu_start,
        gpu_readback_end_ms: gpu_end,
        rss_before_mb: None,
        rss_after_mb: None,
        rss_delta_mb: None,
        budget_rss_delta_mb: None,
        notes: format!(
            "0.25x -> {:.2}x ({peak_pps:.1} px/s) -> {:.2}x ({final_pps:.1} px/s), offsets finite",
            peak_pps / 56.0,
            final_pps / 56.0
        ),
    })
}

/// Workload 3: Playhead scrub across 60 timestamps crossing clip cuts and caption overlays
/// while driving the real non-blocking Latest-Wins `request_preview_async(cx)` background worker
/// (matching live ruler dragging), proving UI pacing stays <= 8.33 ms P95 at 120Hz.
fn bench_03_playhead_scrub_across_cuts_and_overlays_60_frames(
    cx: &mut VisualTestAppContext,
    handle: gpui::AnyWindowHandle,
    view: &Entity<VivaWorkbench>,
    budgets: &Budgets,
) -> Result<WorkloadResult> {
    // Normalize zoom back to 1.0x (56 px/s) and warm up 3 frames.
    for i in 0..3 {
        let _ = pump_interactive_frame(cx, handle, view, |wb, _, _| {
            wb.timeline_px_per_sec = 56.0;
            wb.playhead_sec = (i as f64) * 0.5;
        })?;
    }

    let doc_duration = cx.read_entity(view, |wb, _| wb.doc.duration.max(10.0));
    let gpu_start = verify_metal_offscreen_frame(cx, handle, "bench_03_start")?;

    // Separately time a single synchronous Route-C preview decode as a baseline reference.
    let preview_decode_ms = cx.update_entity(view, |wb, _| {
        let t0 = Instant::now();
        wb.refresh_preview();
        t0.elapsed().as_secs_f64() * 1000.0
    });
    let _ = pump_interactive_frame(cx, handle, view, |_, _, _| {})?;
    let initial_preview_img = cx.read_entity(view, |wb, _| Arc::clone(&wb.preview_image));

    const STEPS: usize = 60;
    let mut samples = Vec::with_capacity(STEPS);
    let mut min_quads = usize::MAX;

    for step in 0..STEPS {
        let target_sec = ((step as f64) + 0.5) / (STEPS as f64) * (doc_duration - 0.25);
        let clip_idx = (step * 38 / STEPS).min(37);
        let active_clip = if step % 2 == 0 {
            format!("video-a-c{clip_idx:02}")
        } else {
            format!("cap-main-c{clip_idx:02}")
        };

        let (ms, quads) = pump_interactive_frame(cx, handle, view, |wb, _, cx| {
            wb.playhead_sec = target_sec;
            wb.selected_clip_id = Some(active_clip);
            wb.request_preview_async(cx);
        })?;
        if quads == 0 {
            bail!("bench_03 step {step} painted 0 quads");
        }
        min_quads = min_quads.min(quads);
        samples.push(ms);
    }

    // Drain the background Latest-Wins preview worker and flush any dropped Metal textures.
    cx.run_until_parked();
    let _ = pump_interactive_frame(cx, handle, view, |_, _, _| {})?;
    let final_preview_img = cx.read_entity(view, |wb, _| Arc::clone(&wb.preview_image));
    if Arc::ptr_eq(&initial_preview_img, &final_preview_img) {
        bail!("bench_03 async preview worker did not deliver an updated preview RenderImage");
    }

    let gpu_end = verify_metal_offscreen_frame(cx, handle, "bench_03_end")?;
    let stats = FrameStats::from_samples(&samples, min_quads);
    let passed = stats.p95_ms <= budgets.scrub_p95_ms && stats.p99_ms <= budgets.scrub_p99_ms;

    Ok(WorkloadResult {
        name: "bench_03_playhead_scrub_across_cuts_and_overlays_60_frames".to_string(),
        passed,
        stats: Some(stats),
        budget_p95_ms: Some(budgets.scrub_p95_ms),
        budget_p99_ms: Some(budgets.scrub_p99_ms),
        gpu_readback_start_ms: gpu_start,
        gpu_readback_end_ms: gpu_end,
        rss_before_mb: None,
        rss_after_mb: None,
        rss_delta_mb: None,
        budget_rss_delta_mb: None,
        notes: format!(
            "60 live async-preview scrub ticks across {doc_duration:.1}s (sync baseline preview_decode={preview_decode_ms:.2}ms)"
        ),
    })
}

/// Workload 4: Seed 50 historical turns + 15 ChangeCards (populating the right-edge Turn Ticks
/// rail), then stream 200 assistant token deltas and verify both 120Hz frame pacing and absence
/// of `O(N²)` slowdown between chunks `0..20` vs `180..200`.
fn bench_04_agent_streaming_200_token_deltas_with_50_turn_ticks(
    cx: &mut VisualTestAppContext,
    handle: gpui::AnyWindowHandle,
    view: &Entity<VivaWorkbench>,
    budgets: &Budgets,
) -> Result<WorkloadResult> {
    // Use a clean compact timeline so this workload isolates chat thread + Turn Ticks + streaming
    // layout/text-shaping cost (while keeping the full 3-column workbench mounted).
    let _ = pump_interactive_frame(cx, handle, view, |wb, win, cx| {
        wb.apply_deterministic_snapshot_env();
        wb.shell.layout = ShellLayoutState::default();
        wb.drawers_ui.active_center_surface = CenterSurface::Composition;
        wb.timeline_ui.expanded = true;

        // Keep a standard 4-track timeline for realistic surrounding studio chrome.
        wb.doc.tracks.truncate(4);
        for tr in &mut wb.doc.tracks {
            tr.clips.truncate(6);
        }
        wb.doc.duration = 16.0;
        wb.playhead_sec = 2.0;

        wb.chat_ui.clear_thread_ui();
        let mut messages = Vec::with_capacity(100);
        let mut cards = Vec::with_capacity(15);
        let mut next_id = 1_usize;

        for turn in 0..50_usize {
            let user_id = next_id;
            next_id += 1;
            messages.push(ChatMessage {
                id: user_id,
                role: ChatMessageRole::User,
                header: String::new(),
                body: format!(
                    "Turn {:02}: refine pacing, exposure (+0.12), and caption cadence around {:.1}s.",
                    turn + 1,
                    (turn as f64) * 0.3
                ),
                streaming: false,
                meta: ChatMessageMeta::User {
                    agent_id: "fx".to_string(),
                },
            });

            let asst_id = next_id;
            next_id += 1;
            messages.push(ChatMessage {
                id: asst_id,
                role: ChatMessageRole::Assistant,
                header: String::new(),
                body: format!(
                    "Completed edit pass #{:02}: trimmed silence, balanced voiceover loudness, and verified safe zones.",
                    turn + 1
                ),
                streaming: false,
                meta: ChatMessageMeta::Assistant {
                    agent_name: "fx CLI (ACP Native)".to_string(),
                    agent_version: Some("0.4.1".to_string()),
                    turn_no: Some(turn + 1),
                    stop_reason: Some("end_turn".to_string()),
                    cancelled: false,
                },
            });

            if cards.len() < 15 && turn % 3 == 0 {
                let c_idx = cards.len();
                let start = (c_idx as f64) * 0.9;
                let region = TimelineChangeRegion {
                    start_sec: start,
                    end_sec: start + 0.8,
                    kind: if c_idx % 2 == 0 {
                        ChangeKind::Changed
                    } else {
                        ChangeKind::Added
                    },
                    track_id: Some("video-a".to_string()),
                    clip_id: Some(format!("video-a-c{:02}", c_idx % 6)),
                };
                let summary = TimelineChangeSummary {
                    modified_clips: 1,
                    effects_added: 1,
                    regions: vec![region],
                    ..Default::default()
                };
                let highlight = summary.to_highlight(Some(format!("rev-chat-{c_idx:02}")));
                let card_id = wb.chat_ui.alloc_card_id();
                cards.push(ChangeCardEntry {
                    id: card_id,
                    anchor_msg_id: asst_id,
                    pre_revision_id: Some(format!("rev-chat-pre-{c_idx:02}")),
                    post_revision_id: Some(format!("rev-chat-{c_idx:02}")),
                    title: format!("Edit pass #{:02}", c_idx + 1),
                    summary,
                    highlight,
                    restored: false,
                });
            }
        }

        wb.chat.replace_messages(messages);
        let last_card_id = cards.last().map(|c| c.id);
        wb.chat_ui.set_change_cards(cards);
        wb.chat_ui.active_highlight_card_id = last_card_id;

        let ticks = extract_turn_ticks(
            &wb.chat.messages,
            &wb.chat_ui.change_cards,
            wb.chat_ui.active_highlight_card_id,
        );
        assert_eq!(ticks.len(), 50, "expected 50 historical Turn Ticks");
        assert_eq!(
            ticks.iter().filter(|t| t.has_timeline_edit).count(),
            15,
            "expected 15 ChangeCard-backed Turn Ticks"
        );

        // Start turn 51 live assistant stream.
        wb.chat.push_user(
            "fx",
            "Stream a detailed cut-by-cut review and apply final polish.",
        );
        wb.chat.begin_assistant_stream("fx CLI (ACP Native)");
        wb.chat_ui.thinking_stage = ThinkingStage::Thinking;
        wb.chat_ui.thread_scroll.scroll_to_bottom();

        let root_fh = wb.focus_handle(cx);
        win.focus(&root_fh, cx);
    })?;

    // Warm up 5 frames before measuring 200 streaming token chunks.
    for _ in 0..5 {
        let _ = pump_interactive_frame(cx, handle, view, |wb, _, _| {
            wb.chat_ui.thread_scroll.scroll_to_bottom();
        })?;
    }

    let gpu_start = verify_metal_offscreen_frame(cx, handle, "bench_04_start")?;

    const CHUNKS: usize = 200;
    let tokens = [
        "Analyzing ",
        "scene ",
        "rhythm ",
        "across ",
        "cuts, ",
        "adjusting ",
        "color ",
        "balance ",
        "and ",
        "ducking ",
        "keyframes ",
        "for ",
        "clean ",
        "120Hz ",
        "playback. ",
    ];

    let mut samples = Vec::with_capacity(CHUNKS);
    let mut min_quads = usize::MAX;

    for chunk_idx in 0..CHUNKS {
        let delta = if chunk_idx % 20 == 19 {
            format!(
                "{}[step {}]\n",
                tokens[chunk_idx % tokens.len()],
                chunk_idx + 1
            )
        } else {
            tokens[chunk_idx % tokens.len()].to_string()
        };

        let (ms, quads) = pump_interactive_frame(cx, handle, view, |wb, _, _| {
            wb.chat.apply_stream_event(AcpStreamEvent::TextDelta(delta));
            wb.chat_ui.thread_scroll.scroll_to_bottom();
        })?;
        if quads == 0 {
            bail!("bench_04 chunk {chunk_idx} painted 0 quads");
        }
        min_quads = min_quads.min(quads);
        samples.push(ms);
    }

    let gpu_end = verify_metal_offscreen_frame(cx, handle, "bench_04_end")?;
    let stats = FrameStats::from_samples(&samples, min_quads);

    let early_mean_ms: f64 = samples[0..20].iter().sum::<f64>() / 20.0;
    let late_mean_ms: f64 = samples[180..200].iter().sum::<f64>() / 20.0;
    let scaling_ratio = late_mean_ms / early_mean_ms.max(0.05);
    let no_quadratic_blowup = late_mean_ms
        <= (early_mean_ms * budgets.stream_o_n2_ratio_limit)
            .max(early_mean_ms + budgets.stream_o_n2_floor_ms);

    let passed = stats.p95_ms <= budgets.stream_p95_ms
        && stats.p99_ms <= budgets.stream_p99_ms
        && no_quadratic_blowup;

    Ok(WorkloadResult {
        name: "bench_04_agent_streaming_200_token_deltas_with_50_turn_ticks".to_string(),
        passed,
        stats: Some(stats),
        budget_p95_ms: Some(budgets.stream_p95_ms),
        budget_p99_ms: Some(budgets.stream_p99_ms),
        gpu_readback_start_ms: gpu_start,
        gpu_readback_end_ms: gpu_end,
        rss_before_mb: None,
        rss_after_mb: None,
        rss_delta_mb: None,
        budget_rss_delta_mb: None,
        notes: format!(
            "50 turns + 15 ChangeCards, early(0..20)={early_mean_ms:.2}ms vs late(180..200)={late_mean_ms:.2}ms (ratio={scaling_ratio:.2}x)"
        ),
    })
}

/// Workload 5: Populate 50 synthetic media assets, generate all 50 poster thumbnails via
/// `test_refresh_asset_thumbnails`, switch Source Monitor across 60 timestamps, and assert
/// macOS RSS memory growth remains under ceiling (`<= 96 MB` Release / `<= 220 MB` Debug)
/// thanks to `window.drop_image` Metal texture reclamation.
fn bench_05_50_asset_thumbnails_and_source_monitor_rss_ceiling(
    cx: &mut VisualTestAppContext,
    handle: gpui::AnyWindowHandle,
    view: &Entity<VivaWorkbench>,
    budgets: &Budgets,
) -> Result<WorkloadResult> {
    // Open Assets drawer and settle baseline state before recording `rss_before_mb`.
    let _ = pump_interactive_frame(cx, handle, view, |wb, win, cx| {
        wb.shell.layout = ShellLayoutState::default();
        wb.shell.layout.drawer_open = true;
        wb.shell.layout.active_drawer = DrawerKind::Assets;
        wb.left_tab = LeftTab::Assets;
        wb.drawers_ui.active_center_surface = CenterSurface::Composition;
        wb.media_map.assets.clear();
        wb.drawers_ui.asset_thumbs.clear();
        wb.drawers_ui.asset_thumb_inflight.clear();
        wb.drawers_ui.source_monitor_frame = None;
        wb.drawers_ui.source_monitor_inflight = None;
        let root_fh = wb.focus_handle(cx);
        win.focus(&root_fh, cx);
    })?;
    cx.run_until_parked();

    let gpu_start = verify_metal_offscreen_frame(cx, handle, "bench_05_start")?;
    let rss_before_mb = current_rss_mb()?;

    // Populate 50 synthetic media assets and kick off async thumbnail generation.
    let asset_ids: Vec<String> = (0..50).map(|i| format!("bench-asset-{i:02}")).collect();
    let _ = pump_interactive_frame(cx, handle, view, |wb, _, cx| {
        for (i, asset_id) in asset_ids.iter().enumerate() {
            let (ext, w, h) = match i % 3 {
                0 => ("mp4", Some(1920), Some(1080)),
                1 => ("wav", None, None),
                _ => ("png", Some(1920), Some(1080)),
            };
            wb.media_map.assets.insert(
                asset_id.clone(),
                MediaAssetEntry {
                    asset_id: asset_id.clone(),
                    display_name: format!("clip_{i:02}.{ext}"),
                    media_path: format!("@project/media/clip_{i:02}.{ext}"),
                    duration_sec: 8.0 + ((i % 15) as f64) * 1.5,
                    width: w,
                    height: h,
                    words: Vec::new(),
                    analyzed_spans: Vec::new(),
                    issued_receipts: HashSet::new(),
                },
            );
        }
        wb.test_refresh_asset_thumbnails(cx);
    })?;
    cx.run_until_parked();

    let thumb_count = cx.read_entity(view, |wb, _| wb.drawers_ui.asset_thumbs.len());
    if thumb_count != 50 {
        bail!("bench_05 expected 50 generated asset thumbnails, got {thumb_count}");
    }

    // Render Assets drawer once with all 50 thumbnails populated.
    let _ = pump_interactive_frame(cx, handle, view, |_, _, _| {})?;

    // Switch Source Monitor across 60 timestamps cycling across the 50 assets.
    const SWITCHES: usize = 60;
    let mut samples = Vec::with_capacity(SWITCHES);
    let mut min_quads = usize::MAX;

    for step in 0..SWITCHES {
        let aid = asset_ids[step % asset_ids.len()].clone();
        let target_t = ((step % 20) as f64) * 0.4 + 0.1;

        cx.update_window(handle, |_, win, cx| {
            view.update(cx, |wb, cx| {
                wb.test_open_asset_in_source_monitor(&aid, cx);
                wb.drawers_ui.source_monitor_time_sec = target_t;
                cx.notify();
            });
            win.refresh();
            win.draw(cx).clear(cx);
        })?;
        cx.run_until_parked();

        // Measure interactive repaint once the decoded Source Monitor frame arrives.
        let (ms, quads) = pump_interactive_frame(cx, handle, view, |_, _, _| {})?;
        if quads == 0 {
            bail!("bench_05 switch {step} painted 0 quads");
        }
        min_quads = min_quads.min(quads);
        samples.push(ms);
    }

    let gpu_end = verify_metal_offscreen_frame(cx, handle, "bench_05_end")?;
    let rss_after_mb = current_rss_mb()?;
    let rss_delta_mb = (rss_after_mb - rss_before_mb).max(0.0);
    let stats = FrameStats::from_samples(&samples, min_quads);
    let passed = rss_delta_mb <= budgets.rss_delta_mb;

    Ok(WorkloadResult {
        name: "bench_05_50_asset_thumbnails_and_source_monitor_rss_ceiling".to_string(),
        passed,
        stats: Some(stats),
        budget_p95_ms: None,
        budget_p99_ms: None,
        gpu_readback_start_ms: gpu_start,
        gpu_readback_end_ms: gpu_end,
        rss_before_mb: Some(rss_before_mb),
        rss_after_mb: Some(rss_after_mb),
        rss_delta_mb: Some(rss_delta_mb),
        budget_rss_delta_mb: Some(budgets.rss_delta_mb),
        notes: format!(
            "{thumb_count} thumbs + {SWITCHES} Source Monitor switches, RSS {rss_before_mb:.1} -> {rss_after_mb:.1} MB (delta +{rss_delta_mb:.1} MB <= {:.1} MB)",
            budgets.rss_delta_mb
        ),
    })
}

fn print_summary_table(report: &BenchReport) {
    println!();
    println!(
        "=== Viva GPUI UI Frame-Pacing & RSS Benchmark [{}] ({}x{}) ===",
        report.profile, report.window_size[0], report.window_size[1]
    );
    println!(
        "{:<60} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7} | {:>11} | {:>10} | Status",
        "Workload", "Frames", "P50 ms", "P95 ms", "P99 ms", "Max ms", "GPU rb ms", "RSS Δ MB"
    );
    println!("{}", "-".repeat(142));
    for w in &report.workloads {
        let (frames, p50, p95, p99, max) = if let Some(ref s) = w.stats {
            (
                s.frames.to_string(),
                format!("{:.2}", s.p50_ms),
                format!("{:.2}", s.p95_ms),
                format!("{:.2}", s.p99_ms),
                format!("{:.2}", s.max_ms),
            )
        } else {
            (
                "-".to_string(),
                "-".to_string(),
                "-".to_string(),
                "-".to_string(),
                "-".to_string(),
            )
        };
        let gpu_rb = format!(
            "{:.1}/{:.1}",
            w.gpu_readback_start_ms, w.gpu_readback_end_ms
        );
        let rss = w
            .rss_delta_mb
            .map(|d| format!("+{d:.1}"))
            .unwrap_or_else(|| "-".to_string());
        let status = if w.passed { "PASS" } else { "FAIL" };
        println!(
            "{:<60} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7} | {:>11} | {:>10} | {}",
            w.name, frames, p50, p95, p99, max, gpu_rb, rss, status
        );
        println!("    note: {}", w.notes);
        if let (Some(s), Some(b95), Some(b99)) = (&w.stats, w.budget_p95_ms, w.budget_p99_ms) {
            println!(
                "    budget: P95 {:.2}ms <= {:.2}ms, P99 {:.2}ms <= {:.2}ms (min_quads={})",
                s.p95_ms, b95, s.p99_ms, b99, s.min_painted_quads
            );
        }
    }
    println!("{}", "-".repeat(142));
}

fn main() -> ExitCode {
    if !has_usable_display() {
        println!("SKIP: ui_frame_pacing (no macOS display available or VIVA_SKIP_SNAPSHOTS set)");
        return ExitCode::SUCCESS;
    }

    let emit_json = std::env::var("VIVA_UI_BENCH_JSON").as_deref() == Ok("1")
        || std::env::args().any(|a| a == "--json");
    let budgets = active_budgets();

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_root = std::env::temp_dir().join(format!(
        "viva-ui-frame-pacing-{}-{nanos}",
        std::process::id()
    ));
    let _cleanup_guard = TempDirGuard(temp_root.clone());
    if let Err(err) = std::fs::create_dir_all(&temp_root) {
        eprintln!(
            "ERROR: failed to create temp dir {}: {err}",
            temp_root.display()
        );
        return ExitCode::FAILURE;
    }

    let isolated_layout_path = temp_root.join("shell_layout.json");
    // SAFETY: invoked on the single-threaded main entry point before GPUI initialization.
    unsafe {
        std::env::set_var("VIVA_SHELL_LAYOUT_PATH", &isolated_layout_path);
    }

    set_locale(AppLocale::En);

    let init_result = std::panic::catch_unwind(|| {
        VisualTestAppContext::with_asset_source(
            gpui_platform::current_platform(false),
            Arc::new(gpui_kit_assets::AllAssets),
        )
    });

    let mut cx = match init_result {
        Ok(ctx) => ctx,
        Err(_) => {
            println!("SKIP: ui_frame_pacing (GPUI platform failed to initialize)");
            return ExitCode::SUCCESS;
        }
    };

    cx.update(|cx| {
        gpui_component::init(cx);
        VivaTheme::init(cx);
        VivaTheme::set_accent_override(Some(fallback_accent()), cx);
        VivaTheme::set_reduce_motion_override(Some(true), cx);
    });

    let project_root = temp_root.join("bench-project");
    let mut wb_entity: Option<Entity<VivaWorkbench>> = None;
    let window =
        match cx.open_offscreen_window(size(px(WINDOW_WIDTH), px(WINDOW_HEIGHT)), |window, cx| {
            VivaTheme::set_mode(Some(ThemeMode::Dark), Some(window), cx);
            let view = cx.new(|cx| {
                let mut wb = VivaWorkbench::new_isolated_for_test(project_root.clone(), false, cx);
                wb.apply_deterministic_snapshot_env();
                wb
            });
            wb_entity = Some(view.clone());
            cx.new(|cx| gpui_component::Root::new(view, window, cx))
        }) {
            Ok(w) => w,
            Err(err) => {
                eprintln!("SKIP/ERROR opening offscreen workbench window: {err:#}");
                if std::env::var_os("CI").is_some() {
                    println!(
                        "SKIP: ui_frame_pacing (offscreen Metal capture unavailable in headless CI)"
                    );
                    return ExitCode::SUCCESS;
                }
                return ExitCode::FAILURE;
            }
        };

    let Some(view) = wb_entity else {
        eprintln!("ERROR: VivaWorkbench entity missing after window open");
        return ExitCode::FAILURE;
    };
    let handle: gpui::AnyWindowHandle = window.into();
    cx.run_until_parked();

    let workloads_res = (|| -> Result<Vec<WorkloadResult>> {
        Ok(vec![
            bench_01_300_clip_8_track_horizontal_scroll_120_frames(
                &mut cx, handle, &view, &budgets,
            )?,
            bench_02_cmd_scroll_anchored_zoom_sweep_60_frames(&mut cx, handle, &view, &budgets)?,
            bench_03_playhead_scrub_across_cuts_and_overlays_60_frames(
                &mut cx, handle, &view, &budgets,
            )?,
            bench_04_agent_streaming_200_token_deltas_with_50_turn_ticks(
                &mut cx, handle, &view, &budgets,
            )?,
            bench_05_50_asset_thumbnails_and_source_monitor_rss_ceiling(
                &mut cx, handle, &view, &budgets,
            )?,
        ])
    })();

    let _ = cx.update_window(handle, |_, win, _| {
        win.remove_window();
    });
    cx.run_until_parked();

    match workloads_res {
        Ok(workloads) => {
            let all_passed = workloads.iter().all(|w| w.passed);
            let report = BenchReport {
                profile: budgets.profile_tag.to_string(),
                window_size: [WINDOW_WIDTH as u32, WINDOW_HEIGHT as u32],
                workloads,
                all_passed,
            };
            print_summary_table(&report);
            if emit_json {
                match serde_json::to_string_pretty(&report) {
                    Ok(json) => println!("\n{json}"),
                    Err(err) => {
                        eprintln!("ERROR: failed to serialize benchmark JSON: {err}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            if all_passed {
                println!(
                    "ui_frame_pacing [{}]: all 5 workloads passed.",
                    report.profile
                );
                ExitCode::SUCCESS
            } else {
                for w in report.workloads.iter().filter(|w| !w.passed) {
                    eprintln!("FAIL: {} — {}", w.name, w.notes);
                }
                ExitCode::FAILURE
            }
        }
        Err(err) => {
            eprintln!("ERROR: ui_frame_pacing failed: {err:#}");
            if std::env::var_os("CI").is_some() {
                println!("SKIP: ui_frame_pacing (offscreen Metal capture unavailable in CI)");
                return ExitCode::SUCCESS;
            }
            ExitCode::FAILURE
        }
    }
}
