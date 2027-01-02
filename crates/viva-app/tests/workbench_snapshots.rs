//! Visual snapshot regression tests for the full Viva Koda 3-column workbench.
//!
//! Renders 6 canonical Koda v0.4.0 composite workbench states at `1280×800` (Dark + `zh-CN`,
//! deterministic hardware/agent/layout environment) using GPUI's offscreen Metal capture
//! (`VisualTestAppContext::capture_screenshot`) with DPI-normalized `1x`/`2x` comparison.
//!
//! Requires `harness = false` in `Cargo.toml` because `MacPlatform::new` asserts
//! the macOS main thread.
//!
//! Usage:
//! - Compare against committed baselines:
//!   `cargo test -p viva-app --test workbench_snapshots`
//! - Update committed baselines (always saved normalized to `1280×800` logical `1x`):
//!   `VIVA_UPDATE_SNAPSHOTS=1 cargo test -p viva-app --test workbench_snapshots`

use gpui::{AppContext, Entity, Focusable, VisualTestAppContext, px, size};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use viva_acp::save_media_map;
use viva_app::chat_composer::{ChatMessage, ChatMessageMeta, ChatMessageRole, QuickChatMessage};
use viva_app::ui::chat::{
    ChangeCardEntry, ChangeKind, SavedChatSession, TimelineChangeRegion, TimelineChangeSummary,
};
use viva_app::ui::drawers::{
    AssetUiMeta, CenterSurface, create_project_document, generate_asset_frame_at_time,
    generate_asset_thumbnail_frame, save_assets_meta,
};
use viva_app::ui::gallery::snapshot_diff::{compare_rgba_dpi_aware, normalize_capture_to_size};
use viva_app::ui::i18n::{AppLocale, set_locale};
use viva_app::ui::shell::{CanvasToolMode, DrawerKind, PointToFixPendingCard, ShellLayoutState};
use viva_app::ui::theme::{ThemeMode, VivaTheme, fallback_accent};
use viva_app::ui::timeline::{BladeHoverPreview, TimelineClipContextMenu, TimelineToolMode};
use viva_app::workbench::{LeftTab, VivaWorkbench, rgba_frame_to_gpui_image};
use viva_coreai::MediaAssetEntry;

const WORKBENCH_WIDTH: f32 = 1280.0;
const WORKBENCH_HEIGHT: f32 = 800.0;
const LOGICAL_WIDTH: u32 = WORKBENCH_WIDTH as u32;
const LOGICAL_HEIGHT: u32 = WORKBENCH_HEIGHT as u32;

const ASSET_THUMB_W: u32 = 320;
const ASSET_THUMB_H: u32 = 180;
const SOURCE_MONITOR_W: u32 = 1920;
const SOURCE_MONITOR_H: u32 = 1080;

const SCENARIOS: &[&str] = &[
    "koda_3col_default",
    "koda_source_monitor",
    "koda_markdown_editor",
    "koda_point_to_fix_and_inspector",
    "koda_timeline_blade_context_menu",
    "koda_agent_tabs_quick_chat_ticks",
];

fn baseline_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("workbench_snapshots")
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

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn seed_deterministic_assets(wb: &mut VivaWorkbench) {
    let assets = [
        MediaAssetEntry {
            asset_id: "aroll-01".to_string(),
            display_name: "opening-aroll.mp4".to_string(),
            media_path: "@project/media/opening-aroll.mp4".to_string(),
            duration_sec: 12.0,
            width: Some(1920),
            height: Some(1080),
            words: Vec::new(),
            analyzed_spans: Vec::new(),
            issued_receipts: HashSet::new(),
        },
        MediaAssetEntry {
            asset_id: "broll-02".to_string(),
            display_name: "product-closeup.mp4".to_string(),
            media_path: "@project/media/product-closeup.mp4".to_string(),
            duration_sec: 6.5,
            width: Some(1920),
            height: Some(1080),
            words: Vec::new(),
            analyzed_spans: Vec::new(),
            issued_receipts: HashSet::new(),
        },
        MediaAssetEntry {
            asset_id: "bgm-01".to_string(),
            display_name: "studio-ambient.wav".to_string(),
            media_path: "@project/media/studio-ambient.wav".to_string(),
            duration_sec: 15.0,
            width: None,
            height: None,
            words: Vec::new(),
            analyzed_spans: Vec::new(),
            issued_receipts: HashSet::new(),
        },
    ];

    wb.media_map.assets.clear();
    wb.drawers_ui.assets_meta_project_root = Some(wb.workspace.root.clone());
    wb.drawers_ui.assets_meta.clear();
    wb.drawers_ui.asset_thumbs.clear();
    wb.drawers_ui.asset_thumb_inflight.clear();

    for asset in assets {
        let thumb_rgba = generate_asset_thumbnail_frame(
            &asset.media_path,
            &asset.display_name,
            asset.duration_sec,
            Some(&wb.workspace.root),
            ASSET_THUMB_W,
            ASSET_THUMB_H,
        );
        let thumb_img = rgba_frame_to_gpui_image(&thumb_rgba);
        wb.drawers_ui
            .asset_thumbs
            .insert(asset.asset_id.clone(), thumb_img);
        wb.media_map.assets.insert(asset.asset_id.clone(), asset);
    }

    wb.drawers_ui.assets_meta.insert(
        "aroll-01".to_string(),
        AssetUiMeta {
            liked: true,
            in_sec: None,
            out_sec: None,
        },
    );

    let _ = save_media_map(&wb.workspace.root, &wb.media_map);
    save_assets_meta(&wb.workspace.root, &wb.drawers_ui.assets_meta);
}

fn seed_project_documents(project_root: &Path) {
    let agents_md = "\
# Viva Project Rules (AGENTS.md)

## Visual Style & Pacing
- Keep cuts tight: trim pauses longer than 0.4s on the main A-roll track.
- Maintain Apple Silicon neutral skin tones with subtle contrast lift (+12).
- Target integrated loudness at -14 LUFS with -8 dB music ducking under speech.

## Brand Typography
- Primary titles use high-contrast sans with subtle #38BDF8 accent highlight.
- Captions sit inside the lower title-safe band (74%-90% vertical).
";
    let script_md = "\
# Demo Launch Script

## 00:00 - 00:05 Opening Hook
Introduce Viva's native Rust + GPUI 0.3 + Apple CoreAI architecture.

## 00:05 - 00:15 Core Capabilities
Showcase 328 GPU effects, Source Monitor In/Out marking, and Point-to-Fix.
";
    let _ = create_project_document(project_root, "AGENTS.md", Some(agents_md));
    let _ = create_project_document(project_root, "docs/script.md", Some(script_md));
}

fn reset_to_baseline_workbench_state(wb: &mut VivaWorkbench) {
    wb.apply_deterministic_snapshot_env();
    wb.drawers_ui.active_center_surface = CenterSurface::Composition;
    wb.shell.layout = ShellLayoutState::default();
    wb.left_tab = LeftTab::Assets;
    wb.timeline_ui.expanded = true;
    wb.timeline_ui.tool_mode = TimelineToolMode::Select;
    wb.timeline_ui.blade_hover = None;
    wb.timeline_ui.active_snap_guide_sec = None;
    wb.timeline_ui.context_menu = None;
    wb.shell.inspector_overlay_open = false;
    wb.shell.canvas.reset_transient();
    wb.shell.canvas.tool_mode = CanvasToolMode::Pointer;
    wb.playhead_sec = 1.2;
    wb.selected_clip_id = Some("shot-a".to_string());
    wb.timeline_px_per_sec = 56.0;
    wb.show_safe_zones = true;
    wb.status_banner.clear();
    wb.chat.replace_messages(Vec::new());
    wb.chat_ui.clear_thread_ui();
    wb.chat_ui.quick_chat_open = false;
    wb.chat_ui.quick_chat_messages.clear();
    wb.chat_ui.quick_chat_attached_frame = None;
    wb.chat_ui.show_session_list = false;
    wb.chat_ui.renaming_session_id = None;
    wb.chat_ui.saved_sessions.clear();
    wb.chat_ui.active_session_id = "sess-snap-default".to_string();
    wb.chat_ui.active_session_title.clear();
    wb.chat_ui.active_session_title_is_custom = false;
    wb.chat_ui.active_session_created_at = 1_700_000_000;
    wb.chat_ui.open_tab_ids = vec!["sess-snap-default".to_string()];
    wb.refresh_preview();
}

fn configure_scenario(
    scenario: &str,
    wb: &mut VivaWorkbench,
    window: &mut gpui::Window,
    cx: &mut gpui::Context<VivaWorkbench>,
) {
    reset_to_baseline_workbench_state(wb);
    seed_deterministic_assets(wb);

    match scenario {
        "koda_3col_default" => {
            // Baseline 3-column Koda state: Assets drawer open, active clip selected with
            // blue transform box & Stage 1 Quick HUD, 4-track timeline, right chat column.
        }
        "koda_source_monitor" => {
            let asset_id = "aroll-01";
            let target_time = 2.0_f64;
            wb.drawers_ui.assets_meta.insert(
                asset_id.to_string(),
                AssetUiMeta {
                    liked: true,
                    in_sec: Some(1.0),
                    out_sec: Some(4.5),
                },
            );
            save_assets_meta(&wb.workspace.root, &wb.drawers_ui.assets_meta);

            wb.drawers_ui.active_center_surface = CenterSurface::AssetPreview {
                asset_id: asset_id.to_string(),
            };
            wb.drawers_ui.source_monitor_time_sec = target_time;
            wb.drawers_ui.source_monitor_scrubbing = false;
            wb.drawers_ui.source_monitor_inflight = None;

            if let Some(asset) = wb.media_map.assets.get(asset_id) {
                let frame = generate_asset_frame_at_time(
                    &asset.media_path,
                    &asset.display_name,
                    target_time,
                    Some(&wb.workspace.root),
                    SOURCE_MONITOR_W,
                    SOURCE_MONITOR_H,
                );
                let bucket = (target_time * 30.0).round() as i64;
                wb.drawers_ui.source_monitor_frame = Some((
                    asset_id.to_string(),
                    bucket,
                    rgba_frame_to_gpui_image(&frame),
                ));
            }
        }
        "koda_markdown_editor" => {
            seed_project_documents(&wb.workspace.root);
            wb.shell.layout.drawer_open = true;
            wb.shell.layout.active_drawer = DrawerKind::Documents;
            wb.left_tab = LeftTab::Documents;
            wb.test_refresh_project_documents();
            wb.test_open_project_document("AGENTS.md", window, cx);
            wb.status_banner.clear();
        }
        "koda_point_to_fix_and_inspector" => {
            wb.test_open_inspector_overlay(cx);
            wb.shell.canvas.tool_mode = CanvasToolMode::PointToFix;
            wb.shell.canvas.ptf_card = Some(PointToFixPendingCard {
                image_path: wb
                    .workspace
                    .root
                    .join(".viva")
                    .join("annotations")
                    .join("ptf_snapshot.png"),
                time_sec: 1.2,
                rect_norm: [0.10, 0.20, 0.34, 0.38],
                hit_clip_id: Some("title-hero".to_string()),
            });
            wb.status_banner.clear();
        }
        "koda_timeline_blade_context_menu" => {
            wb.test_set_timeline_tool_mode(TimelineToolMode::Blade, cx);
            wb.timeline_ui.blade_hover = Some(BladeHoverPreview {
                track_id: "video-1".to_string(),
                clip_id: "shot-a".to_string(),
                time_sec: 2.0,
            });
            wb.timeline_ui.context_menu = Some(TimelineClipContextMenu {
                clip_id: "shot-a".to_string(),
                track_id: "video-1".to_string(),
                time_sec: 2.0,
                x_px: 344.0,
                y_px: 8.0,
            });
            wb.status_banner.clear();
        }
        "koda_agent_tabs_quick_chat_ticks" => {
            let sess1_id = "sess-snap-1".to_string();
            let sess2_id = "sess-snap-2".to_string();

            wb.chat_ui.saved_sessions = vec![SavedChatSession {
                version: 1,
                id: sess2_id.clone(),
                title: "片头调色微调".to_string(),
                title_is_custom: true,
                created_at_epoch_sec: 1_700_000_000,
                updated_at_epoch_sec: 1_700_000_120,
                agent_id: "fx".to_string(),
                agent_display_name: "fx CLI (ACP Native)".to_string(),
                acp_remote_session_id: None,
                messages: Vec::new(),
                change_cards: Vec::new(),
                in_flight_turn: None,
            }];
            wb.chat_ui.active_session_id = sess1_id.clone();
            wb.chat_ui.active_session_title = "节奏粗剪与字幕".to_string();
            wb.chat_ui.active_session_title_is_custom = true;
            wb.chat_ui.active_session_created_at = 1_700_000_000;
            wb.chat_ui.open_tab_ids = vec![sess1_id, sess2_id];

            let messages = vec![
                ChatMessage {
                    id: 1,
                    role: ChatMessageRole::User,
                    header: String::new(),
                    body: "把开场镜头稍微提亮并加上胶片质感 LUT".to_string(),
                    streaming: false,
                    meta: ChatMessageMeta::User {
                        agent_id: "fx".to_string(),
                    },
                },
                ChatMessage {
                    id: 2,
                    role: ChatMessageRole::Assistant,
                    header: String::new(),
                    body:
                        "已为 shot-a 调整曝光 (+0.15) 与对比度 (+12)，并启用 Apple SDR LUT 预设。"
                            .to_string(),
                    streaming: false,
                    meta: ChatMessageMeta::Assistant {
                        agent_name: "fx CLI (ACP Native)".to_string(),
                        agent_version: None,
                        turn_no: Some(1),
                        stop_reason: Some("end_turn".to_string()),
                        cancelled: false,
                    },
                },
                ChatMessage {
                    id: 3,
                    role: ChatMessageRole::User,
                    header: String::new(),
                    body: "再检查一下两段镜头衔接处的转场时长".to_string(),
                    streaming: false,
                    meta: ChatMessageMeta::User {
                        agent_id: "fx".to_string(),
                    },
                },
                ChatMessage {
                    id: 4,
                    role: ChatMessageRole::Assistant,
                    header: String::new(),
                    body: "当前 shot-a 与 shot-b 之间已配置 1.0s 平滑叠化转场，画面过渡自然。"
                        .to_string(),
                    streaming: false,
                    meta: ChatMessageMeta::Assistant {
                        agent_name: "fx CLI (ACP Native)".to_string(),
                        agent_version: None,
                        turn_no: Some(2),
                        stop_reason: Some("end_turn".to_string()),
                        cancelled: false,
                    },
                },
            ];
            wb.chat.replace_messages(messages);

            let region = TimelineChangeRegion {
                start_sec: 0.0,
                end_sec: 5.0,
                kind: ChangeKind::Changed,
                track_id: Some("video-1".to_string()),
                clip_id: Some("shot-a".to_string()),
            };
            let summary = TimelineChangeSummary {
                modified_clips: 1,
                effects_added: 1,
                regions: vec![region],
                ..Default::default()
            };
            let highlight = summary.to_highlight(Some("rev-0002".to_string()));
            let card_id = wb.chat_ui.alloc_card_id();
            wb.chat_ui.set_change_cards(vec![ChangeCardEntry {
                id: card_id,
                anchor_msg_id: 2,
                pre_revision_id: Some("rev-0001".to_string()),
                post_revision_id: Some("rev-0002".to_string()),
                title: "开场镜头提亮与 LUT 调色".to_string(),
                summary,
                highlight,
                restored: false,
            }]);
            wb.chat_ui.active_highlight_card_id = Some(card_id);

            wb.chat_ui.quick_chat_open = true;
            let q1 = wb.chat_ui.alloc_quick_msg_id();
            let a1 = wb.chat_ui.alloc_quick_msg_id();
            wb.chat_ui.quick_chat_messages = vec![
                QuickChatMessage {
                    id: q1,
                    is_user: true,
                    text: "当前帧主体构图和标题留白是否平衡？".to_string(),
                    frame_sec: Some(1.2),
                },
                QuickChatMessage {
                    id: a1,
                    is_user: false,
                    text: "构图居中稳固，主标题与底部字幕均位于安全框内，可读性清晰。".to_string(),
                    frame_sec: None,
                },
            ];
            wb.status_banner.clear();
        }
        other => panic!("unknown workbench snapshot scenario: {other}"),
    }

    // Focus the workbench root rather than any text input so blinking text carets never cause jitter.
    let root_fh = wb.focus_handle(cx);
    window.focus(&root_fh, cx);
    cx.notify();
}

fn settle_and_capture(
    cx: &mut VisualTestAppContext,
    handle: gpui::AnyWindowHandle,
    view: &Entity<VivaWorkbench>,
    scenario: &str,
) -> anyhow::Result<image::RgbaImage> {
    cx.update_window(handle, |_, win, cx| {
        VivaTheme::set_accent_override(Some(fallback_accent()), cx);
        VivaTheme::set_reduce_motion_override(Some(true), cx);
        VivaTheme::set_mode(Some(ThemeMode::Dark), Some(win), cx);
        view.update(cx, |this, cx| {
            configure_scenario(scenario, this, win, cx);
        });
        win.refresh();
    })?;
    cx.run_until_parked();

    // Warm-up capture ensures prepaint bounds (`stage_bounds`, `ruler_bounds`, etc.) are populated
    // before the final deterministic frame capture.
    let _ = cx.capture_screenshot(handle)?;

    cx.update_window(handle, |_, win, cx| {
        view.update(cx, |this, cx| {
            let root_fh = this.focus_handle(cx);
            win.focus(&root_fh, cx);
        });
        win.refresh();
    })?;
    cx.run_until_parked();

    cx.capture_screenshot(handle)
}

fn main() -> ExitCode {
    if !has_usable_display() {
        println!(
            "SKIP: workbench_snapshots (no macOS display available or VIVA_SKIP_SNAPSHOTS set)"
        );
        return ExitCode::SUCCESS;
    }

    let update_mode = std::env::var("VIVA_UPDATE_SNAPSHOTS").as_deref() == Ok("1");
    let dir = baseline_dir();

    if update_mode && let Err(err) = std::fs::create_dir_all(&dir) {
        eprintln!("ERROR: failed to create {}: {err}", dir.display());
        return ExitCode::FAILURE;
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_root = std::env::temp_dir().join(format!(
        "viva-workbench-snapshots-{}-{nanos}",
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

    // Isolate persisted shell layout JSON strictly inside temp_root before initializing GPUI.
    let isolated_layout_path = temp_root.join("shell_layout.json");
    // SAFETY: invoked at single-threaded process startup prior to GPUI worker initialization.
    unsafe {
        std::env::set_var("VIVA_SHELL_LAYOUT_PATH", &isolated_layout_path);
    }

    set_locale(AppLocale::ZhCn);

    let init_result = std::panic::catch_unwind(|| {
        VisualTestAppContext::with_asset_source(
            gpui_platform::current_platform(false),
            Arc::new(gpui_kit_assets::AllAssets),
        )
    });

    let mut cx = match init_result {
        Ok(ctx) => ctx,
        Err(_) => {
            println!("SKIP: workbench_snapshots (GPUI platform failed to initialize in CI)");
            return ExitCode::SUCCESS;
        }
    };

    cx.update(|cx| {
        gpui_component::init(cx);
        VivaTheme::init(cx);
        VivaTheme::set_accent_override(Some(fallback_accent()), cx);
        VivaTheme::set_reduce_motion_override(Some(true), cx);
    });

    let project_root = temp_root.join("koda-snapshot-project");
    let mut wb_entity: Option<Entity<VivaWorkbench>> = None;
    let window = match cx.open_offscreen_window(
        size(px(WORKBENCH_WIDTH), px(WORKBENCH_HEIGHT)),
        |window, cx| {
            VivaTheme::set_mode(Some(ThemeMode::Dark), Some(window), cx);
            let view = cx.new(|cx| {
                let mut wb = VivaWorkbench::new_isolated_for_test(project_root.clone(), false, cx);
                wb.apply_deterministic_snapshot_env();
                wb
            });
            wb_entity = Some(view.clone());
            cx.new(|cx| gpui_component::Root::new(view, window, cx))
        },
    ) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("SKIP/ERROR opening offscreen workbench window: {err:#}");
            if std::env::var_os("CI").is_some() {
                println!(
                    "SKIP: workbench_snapshots (offscreen Metal capture unavailable in headless CI)"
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

    let mut failures = Vec::new();

    for &scenario in SCENARIOS {
        let rendered = match settle_and_capture(&mut cx, handle, &view, scenario) {
            Ok(img) => img,
            Err(err) => {
                eprintln!("SKIP/ERROR rendering {scenario}: {err:#}");
                if std::env::var_os("CI").is_some() {
                    println!("SKIP: workbench_snapshots (offscreen Metal capture unavailable)");
                    return ExitCode::SUCCESS;
                }
                failures.push(format!("{scenario}: render failed: {err:#}"));
                continue;
            }
        };

        let baseline_path = dir.join(format!("{scenario}.png"));
        if update_mode {
            let Some((normalized, scale)) =
                normalize_capture_to_size(&rendered, LOGICAL_WIDTH, LOGICAL_HEIGHT)
            else {
                failures.push(format!(
                    "{scenario}: unexpected capture dimensions {}x{} (expected integer multiple of {}x{})",
                    rendered.width(),
                    rendered.height(),
                    LOGICAL_WIDTH,
                    LOGICAL_HEIGHT
                ));
                continue;
            };
            let scale_tag = if scale == 1 {
                "1x".to_string()
            } else {
                format!("{scale}x->1x")
            };
            if let Err(err) = normalized.save(&baseline_path) {
                failures.push(format!("{scenario}: failed to save baseline: {err}"));
            } else {
                println!(
                    "UPDATED: {} ({}x{}, {scale_tag})",
                    baseline_path.display(),
                    normalized.width(),
                    normalized.height()
                );
            }
            continue;
        }

        if !baseline_path.exists() {
            failures.push(format!(
                "{scenario}: missing baseline {} (run VIVA_UPDATE_SNAPSHOTS=1 cargo test -p viva-app --test workbench_snapshots)",
                baseline_path.display()
            ));
            continue;
        }

        let expected = match image::open(&baseline_path) {
            Ok(img) => img.into_rgba8(),
            Err(err) => {
                failures.push(format!("{scenario}: failed to load baseline: {err}"));
                continue;
            }
        };

        match compare_rgba_dpi_aware(&rendered, &expected) {
            Ok((report, scale)) => {
                let scale_tag = if scale == 1 {
                    "1x".to_string()
                } else {
                    format!("{scale}x->1x")
                };
                println!(
                    "PASS: {scenario} ({}x{}, {scale_tag}, diff {}/{} px, {:.3}%, max delta {}, mean delta {:.3})",
                    report.width,
                    report.height,
                    report.differing_pixels,
                    report.total_pixels,
                    report.diff_ratio() * 100.0,
                    report.max_channel_delta,
                    report.mean_abs_delta
                );
            }
            Err(mismatch) => {
                let actual_path = dir.join(format!("{scenario}.actual.png"));
                let _ = rendered.save(&actual_path);
                failures.push(format!(
                    "{scenario}: {mismatch} (saved actual to {})",
                    actual_path.display()
                ));
            }
        }
    }

    let _ = cx.update_window(handle, |_, win, _| {
        win.remove_window();
    });
    cx.run_until_parked();

    if failures.is_empty() {
        println!(
            "workbench_snapshots: all {} Koda scenarios passed.",
            SCENARIOS.len()
        );
        ExitCode::SUCCESS
    } else {
        for f in &failures {
            eprintln!("FAIL: {f}");
        }
        ExitCode::FAILURE
    }
}
