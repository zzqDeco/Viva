//! Real-window GPUI `VisualTestAppContext` interactive E2E integration tests for the Viva
//! Koda 3-column workbench (`1440×900` offscreen Metal window).
//!
//! Exercises 8 full end-to-end interactive user journeys through live pointer, keyboard, scroll,
//! and action dispatch:
//! 1. Three-column drawers, Source Monitor In/Out marking + insert at playhead, Markdown editor
//!    typing & `⌘S` save to disk, and Compositions drawer switching.
//! 2. Interactive video canvas pointer hit-testing, drag-move, `SE` corner handle scaling, and
//!    `UndoEdit` revision rollback.
//! 3. `⌥ Option + drag` Point-to-Fix marquee burning a highlight PNG under `.viva/annotations/`
//!    and attaching a `FrameRegion` context chip to chat.
//! 4. Read-only `Hold V` before/after revision compare (`KeyDownEvent` swap + `KeyUpEvent`
//!    restore) verifying zero bytes mutated in `source/flova.html`.
//! 5. Two-stage clip HUD (`HudPopover`) + Slide-Over Contextual Inspector (`⌘I`) leaving the
//!    Right Chat Column untouched + strict Escape stack unwind priority.
//! 6. Timeline Razor Blade (`B`) hover & click-to-split without moving playhead, Select (`A`)
//!    magnetic snap + `Shift` bypass, and cross-track vertical clip transfer.
//! 7. Timeline right-click context menu, clip duplicate & mute toggle, and `⌘ + Scroll`
//!    cursor-anchored horizontal zoom with `< 0.05s` drift.
//! 8. Multi-session Agent chat tabs, read-only Quick Chat panel, and unified
//!    `is_any_text_input_focused` hotkey shield (`a`, `b`, `v`, space).
//!
//! Requires `harness = false` in `Cargo.toml` because `MacPlatform::new` asserts the macOS main
//! thread. Gracefully prints `SKIP: workbench_e2e (...)` and exits `0` when `VIVA_SKIP_SNAPSHOTS`
//! is set or GPUI cannot initialize on headless CI.

use anyhow::{Context as _, Result, ensure};
use gpui::{
    AnyWindowHandle, AppContext, Bounds, Entity, Focusable, KeyDownEvent, KeyUpEvent, Keystroke,
    Modifiers, MouseButton, Pixels, ScrollDelta, ScrollEvent, ScrollSource, TouchPhase,
    VisualTestAppContext, point, px, size,
};
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use viva_acp::{
    AcpAgentDescriptor, AcpConfigChoice, AcpConfigOption, AcpSteerProtocol, AcpStreamEvent,
    AcpTurnResult, PermissionMode, save_media_map,
};
use viva_app::chat_composer::{ChatMessage, ChatMessageMeta, ChatMessageRole};
use viva_app::timeline_view::is_clip_muted;
use viva_app::ui::chat::{
    ContextChipKind, PersistedInFlightTurn, PersistedQueuedPrompt, SavedChatSession,
    compose_prompt_with_context, compute_visible_window_start_turn_aware, load_project_sessions,
    save_project_session, scroll_distance_from_bottom_px,
};
use viva_app::ui::drawers::{
    AssetUiMeta, CenterSurface, create_project_document, generate_asset_thumbnail_frame,
    save_assets_meta,
};
use viva_app::ui::i18n::{AppLocale, current_locale, set_locale};
use viva_app::ui::palette::{
    AppActionId, CatalogLocale, CatalogPayload, PaletteFilter, ProjectContext, StaticCatalog,
};
use viva_app::ui::shell::layout_store::{
    ShellLayoutState, allocate_isolated_project_dir, is_auto_allocated_project_dir,
    is_scratch_or_demo_project_dir, migrate_legacy_default_workspace,
    project_display_label_for_dir,
};
use viva_app::ui::shell::{
    CanvasToolMode, DrawerKind, HudPopover, SavedWindowMode, SavedWindowPlacement,
    clip_canvas_rect_norm, compute_fitted_video_rect,
};
use viva_app::ui::theme::{ActiveVivaTheme, ThemeMode, VivaTheme, fallback_accent};
use viva_app::ui::timeline::style::{LANE_HEIGHT_PX, LANE_ROW_HEIGHT_PX, RULER_HEIGHT_PX};
use viva_app::ui::timeline::{BottomPanelTab, TimelineToolMode, total_clip_count};
use viva_app::workbench::{VivaWorkbench, preview_dimensions_for_doc, rgba_frame_to_gpui_image};
use viva_app::{
    ExportMp4, FocusInspectorTab, OpenSettings, SetLocaleEn, SetLocaleZhCn, SetThemeDark,
    SetThemeLight, SetThemeSystem, ToggleCompositionsDrawer, ToggleDocumentsDrawer, UndoEdit,
    build_macos_keybindings,
};
use viva_coreai::MediaAssetEntry;
use viva_render::ExportFormat;
use viva_timeline::{ClipKind, Track, parse_clip_overrides};

const WORKBENCH_WIDTH: f32 = 1440.0;
const WORKBENCH_HEIGHT: f32 = 900.0;
const ASSET_THUMB_W: u32 = 320;
const ASSET_THUMB_H: u32 = 180;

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

struct E2eHarness {
    handle: AnyWindowHandle,
    view: Entity<VivaWorkbench>,
    project_root: PathBuf,
}

fn open_workbench_window(
    cx: &mut VisualTestAppContext,
    temp_root: &std::path::Path,
    scenario_name: &str,
) -> Result<E2eHarness> {
    let project_root = temp_root.join(scenario_name);
    let mut wb_entity: Option<Entity<VivaWorkbench>> = None;
    let window = cx.open_offscreen_window(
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
    )?;

    let view = wb_entity.context("VivaWorkbench entity missing after window open")?;
    let handle: AnyWindowHandle = window.into();
    cx.run_until_parked();

    focus_workbench_root(cx, handle, &view)?;
    pump_frame(cx, handle)?;

    Ok(E2eHarness {
        handle,
        view,
        project_root,
    })
}

fn close_workbench_window(cx: &mut VisualTestAppContext, handle: AnyWindowHandle) {
    let _ = cx.update_window(handle, |_, win, _| {
        win.remove_window();
    });
    cx.run_until_parked();
}

/// Refreshes layout and paints an offscreen frame so GPUI populates hitboxes and prepaint bounds
/// (`stage_bounds`, `ruler_bounds`, `timeline_container_bounds`, `lanes_scroll_handle.bounds()`).
fn pump_frame(cx: &mut VisualTestAppContext, handle: AnyWindowHandle) -> Result<()> {
    cx.update_window(handle, |_, win, _| {
        win.refresh();
    })?;
    cx.run_until_parked();
    let _ = cx.capture_screenshot(handle)?;
    cx.run_until_parked();
    Ok(())
}

fn focus_workbench_root(
    cx: &mut VisualTestAppContext,
    handle: AnyWindowHandle,
    view: &Entity<VivaWorkbench>,
) -> Result<()> {
    cx.update_window(handle, |_, win, cx| {
        let fh = view.read(cx).focus_handle(cx);
        win.focus(&fh, cx);
    })?;
    cx.run_until_parked();
    Ok(())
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
        wb.drawers_ui.asset_thumbs.insert(
            asset.asset_id.clone(),
            rgba_frame_to_gpui_image(&thumb_rgba),
        );
        wb.media_map.assets.insert(asset.asset_id.clone(), asset);
    }

    let _ = save_media_map(&wb.workspace.root, &wb.media_map);
    save_assets_meta(&wb.workspace.root, &wb.drawers_ui.assets_meta);
}

fn read_stage_bounds(
    cx: &VisualTestAppContext,
    view: &Entity<VivaWorkbench>,
) -> Result<Bounds<Pixels>> {
    let bounds = cx.read_entity(view, |wb, _| *wb.shell.canvas.stage_bounds.lock());
    let bounds = bounds.context("shell.canvas.stage_bounds was not populated after paint")?;
    ensure!(
        f32::from(bounds.size.width) > 100.0 && f32::from(bounds.size.height) > 100.0,
        "unexpected stage_bounds size: {:?}",
        bounds
    );
    Ok(bounds)
}

fn read_ruler_and_timeline_bounds(
    cx: &VisualTestAppContext,
    view: &Entity<VivaWorkbench>,
) -> Result<(Bounds<Pixels>, Bounds<Pixels>)> {
    let (ruler, container) = cx.read_entity(view, |wb, _| {
        (
            *wb.ruler_bounds.lock(),
            *wb.timeline_ui.timeline_container_bounds.lock(),
        )
    });
    let ruler = ruler.context("ruler_bounds was not populated after paint")?;
    let container = container.context("timeline_container_bounds was not populated after paint")?;
    ensure!(
        f32::from(ruler.size.width) > 100.0 && f32::from(container.size.height) > 100.0,
        "unexpected timeline bounds: ruler={ruler:?}, container={container:?}"
    );
    Ok((ruler, container))
}

fn lane_center_y(ruler_bounds: Bounds<Pixels>, track_idx: usize) -> f32 {
    f32::from(ruler_bounds.origin.y)
        + RULER_HEIGHT_PX
        + (track_idx as f32) * LANE_HEIGHT_PX
        + LANE_HEIGHT_PX * 0.5
}

fn send_key_down(
    cx: &mut VisualTestAppContext,
    handle: AnyWindowHandle,
    key_spec: &'static str,
) -> Result<()> {
    let keystroke = Keystroke::parse(key_spec)
        .map_err(|err| anyhow::anyhow!("invalid keystroke '{key_spec}': {err}"))?;
    cx.simulate_event(
        handle,
        KeyDownEvent {
            keystroke,
            is_held: false,
            prefer_character_input: false,
        },
    );
    Ok(())
}

fn send_key_up(
    cx: &mut VisualTestAppContext,
    handle: AnyWindowHandle,
    key_spec: &'static str,
) -> Result<()> {
    let keystroke = Keystroke::parse(key_spec)
        .map_err(|err| anyhow::anyhow!("invalid keystroke '{key_spec}': {err}"))?;
    cx.simulate_event(handle, KeyUpEvent { keystroke });
    Ok(())
}

/// Scenario 1:
/// Three-column drawers (`ToggleDocumentsDrawer`, `ToggleCompositionsDrawer`), Source Monitor
/// In/Out marking + insert at playhead (`duration ≈ 3.0s`), and Markdown `AGENTS.md` typing +
/// `⌘S` save verification on disk.
fn e2e_01_three_column_drawers_source_monitor_io_insert_and_markdown_save(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    let (before_clips, insert_playhead) = cx.update_entity(&h.view, |wb, _| {
        seed_deterministic_assets(wb);
        wb.playhead_sec = 15.0;
        (total_clip_count(&wb.doc), wb.playhead_sec)
    });
    pump_frame(cx, h.handle)?;

    // Verify Assets drawer search input accepts live printable text via simulate_input without
    // swallowing characters or triggering timeline shortcuts.
    let assets_focus_shielded = cx.update_window(h.handle, |_, win, cx| {
        let input = h
            .view
            .read(cx)
            .drawers_ui
            .assets_input
            .clone()
            .expect("assets_input must be initialized in Assets drawer");
        let fh = input.read(cx).focus_handle(cx);
        win.focus(&fh, cx);
        h.view.read(cx).is_any_text_input_focused(win, cx)
    })?;
    ensure!(
        assets_focus_shielded,
        "expected is_any_text_input_focused == true when assets_input is focused"
    );
    pump_frame(cx, h.handle)?;

    cx.simulate_input(h.handle, "aroll");
    pump_frame(cx, h.handle)?;

    let (assets_input_val, assets_query, tool_after_search) = cx.read_entity(&h.view, |wb, cx| {
        let val = wb
            .drawers_ui
            .assets_input
            .as_ref()
            .map(|i| i.read(cx).value().to_string())
            .unwrap_or_default();
        (
            val,
            wb.drawers_ui.assets_search_query.clone(),
            wb.timeline_ui.tool_mode,
        )
    });
    ensure!(
        assets_input_val == "aroll" && assets_query == "aroll",
        "expected Assets search input to receive 'aroll', got input={assets_input_val:?}, query={assets_query:?}"
    );
    ensure!(
        tool_after_search == TimelineToolMode::Select,
        "typing 'a' in Assets search must stay in Select mode"
    );

    // Clear search box, open asset in Source Monitor, and proceed.
    cx.update_window(h.handle, |_, win, cx| {
        if let Some(input) = h.view.read(cx).drawers_ui.assets_input.clone() {
            input.update(cx, |s, cx| s.set_value(String::new(), win, cx));
        }
        h.view.update(cx, |wb, cx| {
            wb.drawers_ui.assets_search_query.clear();
            wb.test_open_asset_in_source_monitor("aroll-01", cx);
        });
    })?;
    pump_frame(cx, h.handle)?;

    // Verify Source Monitor opened, mark In = 1.0s & Out = 4.0s, and insert at playhead.
    let active_surface =
        cx.read_entity(&h.view, |wb, _| wb.drawers_ui.active_center_surface.clone());
    ensure!(
        active_surface
            == CenterSurface::AssetPreview {
                asset_id: "aroll-01".to_string()
            },
        "expected AssetPreview for aroll-01, got {active_surface:?}"
    );

    cx.update_entity(&h.view, |wb, cx| {
        wb.drawers_ui.assets_meta.insert(
            "aroll-01".to_string(),
            AssetUiMeta {
                liked: true,
                in_sec: Some(1.0),
                out_sec: Some(4.0),
            },
        );
        save_assets_meta(&wb.workspace.root, &wb.drawers_ui.assets_meta);
        wb.test_insert_asset_at_playhead("aroll-01", Some(1.0), Some(4.0), cx);
    });
    pump_frame(cx, h.handle)?;

    let (after_clips, inserted_clip, post_playhead, post_surface) =
        cx.read_entity(&h.view, |wb, _| {
            let sel_id = wb.selected_clip_id.clone();
            let clip = sel_id.as_deref().and_then(|id| {
                wb.doc
                    .tracks
                    .iter()
                    .flat_map(|t| t.clips.iter())
                    .find(|c| c.id == id)
                    .cloned()
            });
            (
                total_clip_count(&wb.doc),
                clip,
                wb.playhead_sec,
                wb.drawers_ui.active_center_surface.clone(),
            )
        });
    ensure!(
        after_clips == before_clips + 1,
        "expected clip count {} -> {}, got {after_clips}",
        before_clips,
        before_clips + 1
    );
    let inserted = inserted_clip.context("newly inserted clip not found in doc")?;
    ensure!(
        (inserted.duration - 3.0).abs() < 1e-3,
        "expected inserted clip duration ≈ 3.0s, got {}",
        inserted.duration
    );
    ensure!(
        (inserted.start - insert_playhead).abs() < 1e-3
            && (inserted.start - post_playhead).abs() < 1e-3,
        "expected clip to land at playhead {insert_playhead:.2}s, got start={:.2}s playhead={post_playhead:.2}s",
        inserted.start
    );
    if let ClipKind::Video { media_start, .. } = inserted.kind {
        ensure!(
            (media_start - 1.0).abs() < 1e-3,
            "expected media_start == 1.0s, got {media_start}"
        );
    } else {
        anyhow::bail!("expected inserted clip to be ClipKind::Video");
    }
    ensure!(
        post_surface == CenterSurface::Composition,
        "expected return to Composition after insert, got {post_surface:?}"
    );

    // Dispatch ToggleDocumentsDrawer (⌘2) and open AGENTS.md in DocumentEditor.
    focus_workbench_root(cx, h.handle, &h.view)?;
    cx.dispatch_action(h.handle, ToggleDocumentsDrawer);
    pump_frame(cx, h.handle)?;

    let (drawer_open, active_drawer) = cx.read_entity(&h.view, |wb, _| {
        (wb.shell.layout.drawer_open, wb.shell.layout.active_drawer)
    });
    ensure!(
        drawer_open && active_drawer == DrawerKind::Documents,
        "expected Documents drawer open, got open={drawer_open}, active={active_drawer:?}"
    );

    create_project_document(&h.project_root, "AGENTS.md", Some("# Viva E2E Rules\n"))?;
    cx.update_window(h.handle, |_, win, cx| {
        h.view.update(cx, |wb, cx| {
            wb.test_refresh_project_documents();
            wb.test_open_project_document("AGENTS.md", win, cx);
        });
    })?;
    pump_frame(cx, h.handle)?;

    let editor_surface =
        cx.read_entity(&h.view, |wb, _| wb.drawers_ui.active_center_surface.clone());
    ensure!(
        editor_surface
            == CenterSurface::DocumentEditor {
                rel_path: "AGENTS.md".to_string()
            },
        "expected DocumentEditor for AGENTS.md, got {editor_surface:?}"
    );

    // Focus doc_editor_state, move cursor to end, type rule text via simulate_input, and save via ⌘S.
    cx.update_window(h.handle, |_, win, cx| {
        let editor = h
            .view
            .read(cx)
            .drawers_ui
            .doc_editor_state
            .clone()
            .expect("doc_editor_state must be initialized");
        let end = editor.read(cx).value().len();
        editor.update(cx, |s, cx| {
            s.set_selected_range(end..end, cx);
        });
        let fh = editor.read(cx).focus_handle(cx);
        win.focus(&fh, cx);
    })?;
    pump_frame(cx, h.handle)?;

    cx.simulate_input(h.handle, "\n- E2E Verified Rule");
    pump_frame(cx, h.handle)?;

    let (editor_val, is_dirty) = cx.read_entity(&h.view, |wb, cx| {
        let val = wb
            .drawers_ui
            .doc_editor_state
            .as_ref()
            .map(|s| s.read(cx).value().to_string())
            .unwrap_or_default();
        (val, wb.drawers_ui.doc_editor_dirty)
    });
    ensure!(
        editor_val.contains("E2E Verified Rule"),
        "expected doc_editor_state to receive simulated input, got: {editor_val:?}"
    );
    ensure!(is_dirty, "expected doc_editor_dirty == true after typing");

    // Trigger save via real ⌘S keydown inside DocumentEditor wrapper.
    send_key_down(cx, h.handle, "cmd-s")?;
    pump_frame(cx, h.handle)?;

    let dirty_after_save = cx.read_entity(&h.view, |wb, _| wb.drawers_ui.doc_editor_dirty);
    ensure!(
        !dirty_after_save,
        "expected doc_editor_dirty == false after ⌘S save"
    );
    let on_disk = std::fs::read_to_string(h.project_root.join("AGENTS.md"))?;
    ensure!(
        on_disk.contains("E2E Verified Rule"),
        "expected on-disk AGENTS.md to contain 'E2E Verified Rule', got:\n{on_disk}"
    );

    // Focus root, dispatch ToggleCompositionsDrawer (⌘3), and return to Composition surface.
    focus_workbench_root(cx, h.handle, &h.view)?;
    cx.dispatch_action(h.handle, ToggleCompositionsDrawer);
    cx.update_entity(&h.view, |wb, cx| {
        wb.drawers_ui.active_center_surface = CenterSurface::Composition;
        cx.notify();
    });
    pump_frame(cx, h.handle)?;

    let (comp_drawer, final_surface) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.shell.layout.active_drawer,
            wb.drawers_ui.active_center_surface.clone(),
        )
    });
    ensure!(
        comp_drawer == DrawerKind::Compositions && final_surface == CenterSurface::Composition,
        "expected Compositions drawer + Composition surface, got {comp_drawer:?} / {final_surface:?}"
    );
    Ok(())
}

/// Scenario 2:
/// Real pointer hit-test on the interactive video canvas, 3-step mouse drag-move, `SE` corner
/// scale handle drag, and `UndoEdit` action reverting `clip.style` (`CanvasOverrideSet`).
fn e2e_02_canvas_pointer_hit_test_drag_move_corner_scale_and_undo(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    // At playhead_sec = 1.2, `title-hero` sits cleanly in the center of the fitted video frame
    // (`[0.15, 0.25, 0.70, 0.28]`), with all 4 corner handles well inside `#preview-stage-viewport`.
    let (doc_w, doc_h, initial_revs) = cx.read_entity(&h.view, |wb, _| {
        let revs = wb.workspace.list_revisions().map(|r| r.len()).unwrap_or(0);
        (wb.doc.width, wb.doc.height, revs)
    });
    let stage_bounds = read_stage_bounds(cx, &h.view)?;
    let fitted = compute_fitted_video_rect(
        f32::from(stage_bounds.size.width),
        f32::from(stage_bounds.size.height),
        doc_w,
        doc_h,
    );

    let title_rect_before = cx.read_entity(&h.view, |wb, _| {
        let clip = wb
            .doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == "title-hero")
            .expect("title-hero clip exists");
        clip_canvas_rect_norm(&wb.doc, clip)
    });
    let center_x = f32::from(stage_bounds.origin.x)
        + fitted.left
        + (title_rect_before[0] + title_rect_before[2] * 0.5) * fitted.width;
    let center_y = f32::from(stage_bounds.origin.y)
        + fitted.top
        + (title_rect_before[1] + title_rect_before[3] * 0.5) * fitted.height;

    // 1. Real pointer hit-test + 3-step drag-move (+40px, +25px) -> mouse-up commits revision.
    let mods = Modifiers::default();
    cx.simulate_mouse_down(
        h.handle,
        point(px(center_x), px(center_y)),
        MouseButton::Left,
        mods,
    );
    for step in 1..=3 {
        let frac = step as f32 / 3.0;
        cx.simulate_mouse_move(
            h.handle,
            point(px(center_x + 40.0 * frac), px(center_y + 25.0 * frac)),
            Some(MouseButton::Left),
            mods,
        );
    }
    cx.simulate_mouse_up(
        h.handle,
        point(px(center_x + 40.0), px(center_y + 25.0)),
        MouseButton::Left,
        mods,
    );
    pump_frame(cx, h.handle)?;

    let (selected_after_hit, ov_after_move, revs_after_move, moved_rect) =
        cx.read_entity(&h.view, |wb, _| {
            let clip = wb
                .doc
                .tracks
                .iter()
                .flat_map(|t| t.clips.iter())
                .find(|c| c.id == "title-hero")
                .expect("title-hero exists");
            let ov = parse_clip_overrides(clip).ok().flatten();
            let revs = wb.workspace.list_revisions().map(|r| r.len()).unwrap_or(0);
            let rect = clip_canvas_rect_norm(&wb.doc, clip);
            (wb.selected_clip_id.clone(), ov, revs, rect)
        });
    ensure!(
        selected_after_hit.as_deref() == Some("title-hero"),
        "expected canvas hit-test to select 'title-hero', got {selected_after_hit:?}"
    );
    let ov_move = ov_after_move.context("expected CanvasOverrideSet after move drag")?;
    ensure!(
        ov_move.x.is_some_and(|x| x > 10.0) && ov_move.y.is_some_and(|y| y > 10.0),
        "expected positive x/y overrides after (+40,+25) drag, got {ov_move:?}"
    );
    ensure!(
        revs_after_move == initial_revs + 1,
        "expected revision count to increment after move drag ({initial_revs} -> {revs_after_move})"
    );

    // 2. Real mouse drag on the repainted `SE` corner scale handle -> scales uniformly.
    let stage_bounds = read_stage_bounds(cx, &h.view)?;
    let fitted = compute_fitted_video_rect(
        f32::from(stage_bounds.size.width),
        f32::from(stage_bounds.size.height),
        doc_w,
        doc_h,
    );
    let bx = fitted.left + moved_rect[0] * fitted.width;
    let by = fitted.top + moved_rect[1] * fitted.height;
    let bw = (moved_rect[2] * fitted.width).max(20.0);
    let bh = (moved_rect[3] * fitted.height).max(20.0);
    let se_x = f32::from(stage_bounds.origin.x) + bx + bw + 1.0;
    let se_y = f32::from(stage_bounds.origin.y) + by + bh + 1.0;

    cx.simulate_mouse_down(h.handle, point(px(se_x), px(se_y)), MouseButton::Left, mods);
    for step in 1..=3 {
        let frac = step as f32 / 3.0;
        cx.simulate_mouse_move(
            h.handle,
            point(px(se_x + 36.0 * frac), px(se_y + 24.0 * frac)),
            Some(MouseButton::Left),
            mods,
        );
    }
    cx.simulate_mouse_up(
        h.handle,
        point(px(se_x + 36.0), px(se_y + 24.0)),
        MouseButton::Left,
        mods,
    );
    pump_frame(cx, h.handle)?;

    let (ov_after_scale, revs_after_scale) = cx.read_entity(&h.view, |wb, _| {
        let clip = wb
            .doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == "title-hero")
            .expect("title-hero exists");
        let ov = parse_clip_overrides(clip).ok().flatten();
        let revs = wb.workspace.list_revisions().map(|r| r.len()).unwrap_or(0);
        (ov, revs)
    });
    let ov_scale = ov_after_scale.context("expected CanvasOverrideSet after SE scale drag")?;
    ensure!(
        ov_scale.scale_x.is_some_and(|sx| sx > 1.05)
            && ov_scale.scale_y.is_some_and(|sy| sy > 1.05),
        "expected scale_x/scale_y > 1.05 after outward SE corner drag, got {ov_scale:?}"
    );
    ensure!(
        revs_after_scale == revs_after_move + 1,
        "expected revision count to increment after scale drag ({revs_after_move} -> {revs_after_scale})"
    );

    // 3. Dispatch UndoEdit twice to verify scale reverts first, then move reverts cleanly.
    focus_workbench_root(cx, h.handle, &h.view)?;
    cx.dispatch_action(h.handle, UndoEdit);
    pump_frame(cx, h.handle)?;

    let ov_after_undo1 = cx.read_entity(&h.view, |wb, _| {
        let clip = wb
            .doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == "title-hero")
            .expect("title-hero exists");
        parse_clip_overrides(clip).ok().flatten()
    });
    let ov_u1 = ov_after_undo1.context("expected move overrides to remain after 1st undo")?;
    ensure!(
        ov_u1.scale_x.unwrap_or(1.0) <= 1.01 && ov_u1.x == ov_move.x && ov_u1.y == ov_move.y,
        "expected 1st UndoEdit to revert scale while keeping move ({ov_u1:?} vs {ov_move:?})"
    );

    cx.dispatch_action(h.handle, UndoEdit);
    pump_frame(cx, h.handle)?;

    let style_after_undo2 = cx.read_entity(&h.view, |wb, _| {
        wb.doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == "title-hero")
            .and_then(|c| c.style.clone())
    });
    ensure!(
        style_after_undo2.is_none(),
        "expected 2nd UndoEdit to restore original clip.style == None, got {style_after_undo2:?}"
    );
    Ok(())
}

/// Scenario 3:
/// `⌥ Option + drag` Point-to-Fix marquee across a `140×90` region inside `FittedVideoRect` burns
/// a highlight PNG on disk under `.viva/annotations/ptf_*.png` and attaches a `FrameRegion` chip.
fn e2e_03_point_to_fix_alt_drag_burns_png_and_attaches_region_chip(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    let (doc_w, doc_h, tool_mode) = cx.read_entity(&h.view, |wb, _| {
        (wb.doc.width, wb.doc.height, wb.shell.canvas.tool_mode)
    });
    ensure!(
        tool_mode == CanvasToolMode::Pointer,
        "expected default Pointer tool mode before Option+drag"
    );

    let stage_bounds = read_stage_bounds(cx, &h.view)?;
    let fitted = compute_fitted_video_rect(
        f32::from(stage_bounds.size.width),
        f32::from(stage_bounds.size.height),
        doc_w,
        doc_h,
    );

    let x0 = f32::from(stage_bounds.origin.x) + fitted.left + fitted.width * 0.22;
    let y0 = f32::from(stage_bounds.origin.y) + fitted.top + fitted.height * 0.22;
    let x1 = (x0 + 140.0).min(f32::from(stage_bounds.origin.x) + fitted.left + fitted.width - 8.0);
    let y1 = (y0 + 90.0).min(f32::from(stage_bounds.origin.y) + fitted.top + fitted.height - 8.0);

    let alt_mods = Modifiers {
        alt: true,
        ..Default::default()
    };
    cx.simulate_mouse_down(h.handle, point(px(x0), px(y0)), MouseButton::Left, alt_mods);
    for step in 1..=3 {
        let frac = step as f32 / 3.0;
        cx.simulate_mouse_move(
            h.handle,
            point(px(x0 + (x1 - x0) * frac), px(y0 + (y1 - y0) * frac)),
            Some(MouseButton::Left),
            alt_mods,
        );
    }
    cx.simulate_mouse_up(h.handle, point(px(x1), px(y1)), MouseButton::Left, alt_mods);
    pump_frame(cx, h.handle)?;

    let card = cx
        .read_entity(&h.view, |wb, _| wb.shell.canvas.ptf_card.clone())
        .context("expected shell.canvas.ptf_card to be populated after Option+drag marquee")?;

    ensure!(
        card.image_path.is_file(),
        "expected burned Point-to-Fix PNG at {}",
        card.image_path.display()
    );
    let file_name = card
        .image_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    ensure!(
        file_name.starts_with("ptf_") && file_name.ends_with(".png"),
        "unexpected annotation filename: {file_name}"
    );
    ensure!(
        card.image_path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            == Some("annotations"),
        "expected PNG under .viva/annotations/, got {}",
        card.image_path.display()
    );

    let rgba = image::open(&card.image_path)
        .with_context(|| format!("failed to decode {}", card.image_path.display()))?
        .into_rgba8();
    ensure!(
        rgba.width() >= 100 && rgba.height() >= 60,
        "unexpected burned PNG dimensions {}x{}",
        rgba.width(),
        rgba.height()
    );
    let burned_highlight_pixels = rgba.pixels().filter(|p| p.0 == [255, 72, 66, 255]).count();
    ensure!(
        burned_highlight_pixels > 100,
        "expected >100 burned highlight border pixels in PNG, got {burned_highlight_pixels}"
    );

    // Verify floating Point-to-Fix prompt input accepts printable typing via simulate_input
    // without triggering Blade ('b') or Playback (' ') shortcuts.
    let ptf_shielded = cx.update_window(h.handle, |_, win, cx| {
        let input = h
            .view
            .read(cx)
            .shell
            .canvas
            .ptf_prompt_input
            .clone()
            .expect("ptf_prompt_input must be initialized when Point-to-Fix card is open");
        let fh = input.read(cx).focus_handle(cx);
        win.focus(&fh, cx);
        h.view.read(cx).is_any_text_input_focused(win, cx)
    })?;
    ensure!(
        ptf_shielded,
        "expected is_any_text_input_focused == true when ptf_prompt_input is focused"
    );
    pump_frame(cx, h.handle)?;

    cx.simulate_input(h.handle, "brighten logo");
    pump_frame(cx, h.handle)?;

    let (ptf_val, ptf_tool, ptf_playing) = cx.read_entity(&h.view, |wb, cx| {
        let val = wb
            .shell
            .canvas
            .ptf_prompt_input
            .as_ref()
            .map(|i| i.read(cx).value().to_string())
            .unwrap_or_default();
        (val, wb.timeline_ui.tool_mode, wb.is_playing)
    });
    ensure!(
        ptf_val == "brighten logo",
        "expected ptf_prompt_input to receive 'brighten logo', got {ptf_val:?}"
    );
    ensure!(
        ptf_tool == TimelineToolMode::Select && !ptf_playing,
        "typing 'brighten logo' in Point-to-Fix card must not trigger Blade/Play shortcuts"
    );

    // Attach the pending Point-to-Fix region card to chat and verify FrameRegion context chip.
    cx.update_entity(&h.view, |wb, cx| {
        wb.test_attach_point_to_fix_chip(
            card.image_path.clone(),
            card.time_sec,
            card.rect_norm,
            card.hit_clip_id.clone(),
            cx,
        );
        wb.shell.canvas.ptf_card = None;
    });
    pump_frame(cx, h.handle)?;

    let has_region_chip = cx.read_entity(&h.view, |wb, _| {
        wb.chat_ui.attached_chips.iter().any(|chip| {
            chip.kind == ContextChipKind::FrameRegion
                && chip.reference.contains("frame_region(")
                && chip.reference.contains("ptf_")
        })
    });
    ensure!(
        has_region_chip,
        "expected ContextChipKind::FrameRegion in chat_ui.attached_chips"
    );
    Ok(())
}

/// Scenario 4:
/// Hold `V` before/after compare (`KeyDownEvent` -> `KeyUpEvent`) swaps the preview image to the
/// preceding revision without ever mutating a single byte of `source/flova.html` on disk.
fn e2e_04_hold_v_compare_keydown_readonly_swap_and_keyup_restore(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    // Mutate a clip and commit a second revision so at least 2 revisions exist.
    let (rev_count, flova_path) = cx.update_entity(&h.view, |wb, cx| {
        if let Some(clip) = wb
            .doc
            .tracks
            .iter_mut()
            .flat_map(|t| t.clips.iter_mut())
            .find(|c| c.id == "shot-a")
        {
            clip.label = Some("E2E Hold-V Edited Shot".to_string());
        }
        wb.commit_doc("e2e hold-v compare mutation");
        cx.notify();
        let revs = wb.workspace.list_revisions().map(|r| r.len()).unwrap_or(0);
        (revs, wb.workspace.active_timeline_path())
    });
    ensure!(
        rev_count >= 2,
        "expected at least 2 revisions for Hold-V compare, got {rev_count}"
    );
    let flova_bytes_before = std::fs::read(&flova_path)?;

    focus_workbench_root(cx, h.handle, &h.view)?;
    pump_frame(cx, h.handle)?;

    // KeyDown "v" -> activates strictly read-only compare mode.
    send_key_down(cx, h.handle, "v")?;
    pump_frame(cx, h.handle)?;

    let (active_during, has_before_img, has_rev_label) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.shell.canvas.compare_before_active,
            wb.shell.canvas.compare_before_image.is_some(),
            wb.shell.canvas.compare_before_rev_label.is_some(),
        )
    });
    ensure!(
        active_during,
        "expected compare_before_active == true on KeyDown 'v'"
    );
    ensure!(
        has_before_img && has_rev_label,
        "expected compare_before_image and compare_before_rev_label to be populated"
    );
    let flova_bytes_during = std::fs::read(&flova_path)?;
    ensure!(
        flova_bytes_during == flova_bytes_before,
        "Hold-V compare MUST be strictly read-only: source/flova.html changed on KeyDown 'v'"
    );

    // KeyUp "v" -> restores live frame cleanly.
    send_key_up(cx, h.handle, "v")?;
    pump_frame(cx, h.handle)?;

    let active_after = cx.read_entity(&h.view, |wb, _| wb.shell.canvas.compare_before_active);
    ensure!(
        !active_after,
        "expected compare_before_active == false on KeyUp 'v'"
    );
    let flova_bytes_after = std::fs::read(&flova_path)?;
    ensure!(
        flova_bytes_after == flova_bytes_before,
        "source/flova.html changed after KeyUp 'v'"
    );
    Ok(())
}

/// Scenario 5:
/// Two-stage clip inspection: Stage 1 Quick HUD + popover without opening Inspector, Stage 2
/// Slide-Over Inspector (`FocusInspectorTab` / `⌘I`) keeping Right Chat Column open, and layered
/// Escape key priority (`HudPopover` closes first, then `inspector_overlay_open`).
fn e2e_05_two_stage_clip_hud_slide_over_inspector_and_escape_stack(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    // Stage 1: clip selected -> Inspector stays closed while Quick HUD & EffectPicker popover open.
    let (sel_id, insp_init, right_dock_init) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.selected_clip_id.clone(),
            wb.shell.inspector_overlay_open,
            wb.shell.layout.right_dock_open,
        )
    });
    ensure!(sel_id.is_some(), "expected an active clip selected");
    ensure!(
        !insp_init,
        "expected Stage 2 inspector_overlay_open == false initially"
    );
    ensure!(right_dock_init, "expected Right Chat Column open initially");

    cx.update_entity(&h.view, |wb, cx| {
        wb.shell.canvas.hud_popover = Some(HudPopover::EffectPicker);
        cx.notify();
    });
    pump_frame(cx, h.handle)?;

    let popover_stage1 = cx.read_entity(&h.view, |wb, _| wb.shell.canvas.hud_popover);
    ensure!(
        popover_stage1 == Some(HudPopover::EffectPicker),
        "expected HudPopover::EffectPicker open in Stage 1"
    );

    // Stage 2: dispatch FocusInspectorTab (⌘I) -> opens Slide-Over Inspector while Chat stays open.
    focus_workbench_root(cx, h.handle, &h.view)?;
    cx.dispatch_action(h.handle, FocusInspectorTab);
    pump_frame(cx, h.handle)?;

    let (insp_open, right_dock_still_open) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.shell.inspector_overlay_open,
            wb.shell.layout.right_dock_open,
        )
    });
    ensure!(
        insp_open,
        "expected inspector_overlay_open == true after FocusInspectorTab"
    );
    ensure!(
        right_dock_still_open,
        "expected Right Chat Column to stay open untouched when Inspector overlays stage"
    );

    // Open a non-text Stage 1 HUD popover alongside the open Inspector to verify Escape stack order:
    // workbench.rs priority: ptf_card -> hud_popover -> context_menu -> inspector_overlay_open.
    cx.update_entity(&h.view, |wb, cx| {
        wb.shell.canvas.hud_popover = Some(HudPopover::SmartActions);
        cx.notify();
    });
    focus_workbench_root(cx, h.handle, &h.view)?;
    pump_frame(cx, h.handle)?;

    // Escape #1 closes HudPopover while Inspector remains open.
    send_key_down(cx, h.handle, "escape")?;
    pump_frame(cx, h.handle)?;

    let (popover_after_esc1, insp_after_esc1) = cx.read_entity(&h.view, |wb, _| {
        (wb.shell.canvas.hud_popover, wb.shell.inspector_overlay_open)
    });
    ensure!(
        popover_after_esc1.is_none(),
        "expected 1st Escape to close HudPopover, got {popover_after_esc1:?}"
    );
    ensure!(
        insp_after_esc1,
        "expected Inspector overlay to remain open after 1st Escape closed HudPopover"
    );

    // Escape #2 closes the Slide-Over Inspector while Right Chat Column stays untouched.
    send_key_down(cx, h.handle, "escape")?;
    pump_frame(cx, h.handle)?;

    let (insp_after_esc2, right_dock_final) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.shell.inspector_overlay_open,
            wb.shell.layout.right_dock_open,
        )
    });
    ensure!(
        !insp_after_esc2,
        "expected 2nd Escape to close inspector_overlay_open"
    );
    ensure!(
        right_dock_final,
        "expected Right Chat Column to remain open after closing Inspector"
    );
    Ok(())
}

/// Scenario 6:
/// Timeline Razor Blade (`B`) hover preview + click split without moving playhead, Select (`A`)
/// mode magnetic snap near playhead vs `Shift` snap bypass, and cross-track vertical clip drag
/// onto an unlocked compatible track.
fn e2e_06_timeline_blade_b_split_magnetic_snap_shift_bypass_and_cross_track_drag(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    focus_workbench_root(cx, h.handle, &h.view)?;

    // 1. Press 'b' -> enters Razor Blade mode.
    send_key_down(cx, h.handle, "b")?;
    pump_frame(cx, h.handle)?;

    let tool_after_b = cx.read_entity(&h.view, |wb, _| wb.timeline_ui.tool_mode);
    ensure!(
        tool_after_b == TimelineToolMode::Blade,
        "expected TimelineToolMode::Blade after pressing 'b', got {tool_after_b:?}"
    );

    let (ruler_bounds, _container_bounds) = read_ruler_and_timeline_bounds(cx, &h.view)?;
    let (video_track_idx, pps, before_clips, before_playhead) = cx.read_entity(&h.view, |wb, _| {
        let idx = wb
            .doc
            .tracks
            .iter()
            .position(|t| t.id == "video-1")
            .expect("video-1 track exists");
        (
            idx,
            wb.timeline_px_per_sec,
            total_clip_count(&wb.doc),
            wb.playhead_sec,
        )
    });

    // Hover over `shot-a` (`0.0..5.0`) at t = 2.5s (far from playhead 1.2s).
    let blade_x = f32::from(ruler_bounds.origin.x) + 2.5 * pps;
    let blade_y = lane_center_y(ruler_bounds, video_track_idx);
    cx.simulate_mouse_move(
        h.handle,
        point(px(blade_x), px(blade_y)),
        None,
        Modifiers::default(),
    );
    pump_frame(cx, h.handle)?;

    let hover = cx
        .read_entity(&h.view, |wb, _| wb.timeline_ui.blade_hover.clone())
        .context(
            "expected timeline_ui.blade_hover.is_some() while hovering shot-a in Blade mode",
        )?;
    ensure!(
        hover.clip_id == "shot-a" && (hover.time_sec - 2.5).abs() < 0.15,
        "unexpected blade_hover target: {hover:?}"
    );

    // Real mouse click splits `shot-a` WITHOUT moving `playhead_sec`.
    cx.simulate_click(
        h.handle,
        point(px(blade_x), px(blade_y)),
        Modifiers::default(),
    );
    pump_frame(cx, h.handle)?;

    let (after_clips, after_playhead) = cx.read_entity(&h.view, |wb, _| {
        (total_clip_count(&wb.doc), wb.playhead_sec)
    });
    ensure!(
        after_clips == before_clips + 1,
        "expected blade click to split clip ({before_clips} -> {after_clips})"
    );
    ensure!(
        (after_playhead - before_playhead).abs() < 1e-6,
        "blade click must NOT move playhead: before={before_playhead}, after={after_playhead}"
    );

    // 2. Press 'a' -> returns to Select mode.
    focus_workbench_root(cx, h.handle, &h.view)?;
    send_key_down(cx, h.handle, "a")?;
    pump_frame(cx, h.handle)?;

    let tool_after_a = cx.read_entity(&h.view, |wb, _| wb.timeline_ui.tool_mode);
    ensure!(
        tool_after_a == TimelineToolMode::Select,
        "expected TimelineToolMode::Select after pressing 'a', got {tool_after_a:?}"
    );

    // 3. Magnetic snap near playhead vs Shift bypass on `title-hero` (track 0, non-magnet track).
    let (title_track_idx, title_start, pps) = cx.update_entity(&h.view, |wb, cx| {
        // Insert an unlocked empty compatible video track right below `video-1` for step 4.
        let v1_idx = wb
            .doc
            .tracks
            .iter()
            .position(|t| t.id == "video-1")
            .expect("video-1 exists");
        wb.doc.tracks.insert(
            v1_idx + 1,
            Track {
                id: "video-2".to_string(),
                name: "B-Roll V2".to_string(),
                hidden: false,
                muted: false,
                locked: false,
                duck_spans: Vec::new(),
                clips: Vec::new(),
            },
        );
        wb.playhead_sec = 3.0;
        cx.notify();
        let t0_start = wb.doc.tracks[0]
            .clips
            .iter()
            .find(|c| c.id == "title-hero")
            .expect("title-hero exists")
            .start;
        (0_usize, t0_start, wb.timeline_px_per_sec)
    });
    pump_frame(cx, h.handle)?;

    let (ruler_bounds, _) = read_ruler_and_timeline_bounds(cx, &h.view)?;
    let grab_offset_sec = 1.0_f32;
    let grab_x = f32::from(ruler_bounds.origin.x) + (title_start as f32 + grab_offset_sec) * pps;
    let title_y = lane_center_y(ruler_bounds, title_track_idx);

    // Drag `title-hero` so raw_new_start = 2.95s (within 8px magnetic threshold of playhead 3.0s).
    let near_playhead_x = f32::from(ruler_bounds.origin.x) + (2.95 + grab_offset_sec) * pps;
    cx.simulate_mouse_down(
        h.handle,
        point(px(grab_x), px(title_y)),
        MouseButton::Left,
        Modifiers::default(),
    );
    cx.simulate_mouse_move(
        h.handle,
        point(px(near_playhead_x), px(title_y)),
        Some(MouseButton::Left),
        Modifiers::default(),
    );

    let (snap_guide, snapped_start) = cx.read_entity(&h.view, |wb, _| {
        let start = wb.doc.tracks[title_track_idx]
            .clips
            .iter()
            .find(|c| c.id == "title-hero")
            .map(|c| c.start)
            .unwrap_or(-1.0);
        (wb.timeline_ui.active_snap_guide_sec, start)
    });
    ensure!(
        snap_guide.is_some_and(|t| (t - 3.0).abs() < 1e-4),
        "expected magnetic snap guide at playhead 3.0s, got {snap_guide:?}"
    );
    ensure!(
        (snapped_start - 3.0).abs() < 1e-4,
        "expected title-hero to snap to 3.0s, got {snapped_start}"
    );

    // Hold Shift while dragging near 3.0s -> disables snap cleanly!
    let shift_mods = Modifiers {
        shift: true,
        ..Default::default()
    };
    let bypass_x = f32::from(ruler_bounds.origin.x) + (2.93 + grab_offset_sec) * pps;
    cx.simulate_mouse_move(
        h.handle,
        point(px(bypass_x), px(title_y)),
        Some(MouseButton::Left),
        shift_mods,
    );

    let (guide_with_shift, unsnapped_start) = cx.read_entity(&h.view, |wb, _| {
        let start = wb.doc.tracks[title_track_idx]
            .clips
            .iter()
            .find(|c| c.id == "title-hero")
            .map(|c| c.start)
            .unwrap_or(-1.0);
        (wb.timeline_ui.active_snap_guide_sec, start)
    });
    ensure!(
        guide_with_shift.is_none(),
        "expected Shift modifier to bypass magnetic snap, got guide={guide_with_shift:?}"
    );
    ensure!(
        (unsnapped_start - 3.0).abs() > 0.03,
        "expected unsnapped start away from 3.0s while holding Shift, got {unsnapped_start}"
    );

    cx.simulate_mouse_up(
        h.handle,
        point(px(bypass_x), px(title_y)),
        MouseButton::Left,
        shift_mods,
    );
    pump_frame(cx, h.handle)?;

    // 4. Cross-track vertical drag: drag `shot-a` (`0.0..2.5` on `video-1`) down 1 row onto `video-2`.
    let (ruler_bounds, _) = read_ruler_and_timeline_bounds(cx, &h.view)?;
    let (v1_idx, v2_idx, shot_a_mid, pps) = cx.read_entity(&h.view, |wb, _| {
        let v1 = wb
            .doc
            .tracks
            .iter()
            .position(|t| t.id == "video-1")
            .expect("video-1 exists");
        let v2 = wb
            .doc
            .tracks
            .iter()
            .position(|t| t.id == "video-2")
            .expect("video-2 exists");
        let clip = wb.doc.tracks[v1]
            .clips
            .iter()
            .find(|c| c.id == "shot-a")
            .expect("shot-a exists on video-1");
        (
            v1,
            v2,
            clip.start + clip.duration * 0.5,
            wb.timeline_px_per_sec,
        )
    });
    ensure!(
        v2_idx == v1_idx + 1,
        "expected video-2 directly below video-1"
    );

    let drag_x = f32::from(ruler_bounds.origin.x) + (shot_a_mid as f32) * pps;
    let start_y = lane_center_y(ruler_bounds, v1_idx);
    let end_y = start_y + LANE_ROW_HEIGHT_PX;

    cx.simulate_mouse_down(
        h.handle,
        point(px(drag_x), px(start_y)),
        MouseButton::Left,
        Modifiers::default(),
    );
    for step in 1..=3 {
        let frac = step as f32 / 3.0;
        cx.simulate_mouse_move(
            h.handle,
            point(px(drag_x), px(start_y + LANE_ROW_HEIGHT_PX * frac)),
            Some(MouseButton::Left),
            Modifiers::default(),
        );
    }
    cx.simulate_mouse_up(
        h.handle,
        point(px(drag_x), px(end_y)),
        MouseButton::Left,
        Modifiers::default(),
    );
    pump_frame(cx, h.handle)?;

    let (on_v1, on_v2) = cx.read_entity(&h.view, |wb, _| {
        let in_v1 = wb.doc.tracks[v1_idx].clips.iter().any(|c| c.id == "shot-a");
        let in_v2 = wb.doc.tracks[v2_idx].clips.iter().any(|c| c.id == "shot-a");
        (in_v1, in_v2)
    });
    ensure!(
        !on_v1 && on_v2,
        "expected cross-track drag to transfer 'shot-a' from video-1 to video-2 (in_v1={on_v1}, in_v2={on_v2})"
    );
    Ok(())
}

/// Scenario 7:
/// Right-click context menu on a timeline clip, duplicate & mute toggle operations, and 8×
/// `⌘ + Scroll` events verifying significant zoom-in with `< 0.05s` cursor-anchored time drift.
fn e2e_07_timeline_right_click_context_menu_and_cmd_scroll_anchored_zoom(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    let (ruler_bounds, _) = read_ruler_and_timeline_bounds(cx, &h.view)?;
    let (video_track_idx, pps, before_clips, muted_before) = cx.read_entity(&h.view, |wb, _| {
        let idx = wb
            .doc
            .tracks
            .iter()
            .position(|t| t.id == "video-1")
            .expect("video-1 exists");
        let shot_a = wb.doc.tracks[idx]
            .clips
            .iter()
            .find(|c| c.id == "shot-a")
            .expect("shot-a exists");
        (
            idx,
            wb.timeline_px_per_sec,
            total_clip_count(&wb.doc),
            is_clip_muted(shot_a),
        )
    });

    // 1. Right-click on `shot-a` at t = 2.0s -> opens floating clip context menu.
    let click_x = f32::from(ruler_bounds.origin.x) + 2.0 * pps;
    let click_y = lane_center_y(ruler_bounds, video_track_idx);
    cx.simulate_mouse_down(
        h.handle,
        point(px(click_x), px(click_y)),
        MouseButton::Right,
        Modifiers::default(),
    );
    cx.simulate_mouse_up(
        h.handle,
        point(px(click_x), px(click_y)),
        MouseButton::Right,
        Modifiers::default(),
    );
    pump_frame(cx, h.handle)?;

    let ctx_menu = cx
        .read_entity(&h.view, |wb, _| wb.timeline_ui.context_menu.clone())
        .context("expected timeline_ui.context_menu.is_some() after right-clicking clip")?;
    ensure!(
        ctx_menu.clip_id == "shot-a",
        "expected context menu for 'shot-a', got {:?}",
        ctx_menu.clip_id
    );

    // 2. Duplicate & toggle mute on `shot-a`.
    cx.update_entity(&h.view, |wb, cx| {
        wb.test_duplicate_clip_in_timeline("shot-a", cx);
        wb.test_toggle_clip_mute_in_timeline("shot-a", cx);
    });
    pump_frame(cx, h.handle)?;

    let (after_clips, muted_after) = cx.read_entity(&h.view, |wb, _| {
        let shot_a = wb
            .doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == "shot-a")
            .expect("shot-a exists");
        (total_clip_count(&wb.doc), is_clip_muted(shot_a))
    });
    ensure!(
        after_clips == before_clips + 1,
        "expected duplicate to increase clip count ({before_clips} -> {after_clips})"
    );
    ensure!(
        muted_after != muted_before,
        "expected mute state on shot-a to toggle ({muted_before} -> {muted_after})"
    );

    // 3. Cursor-anchored ⌘+Scroll zoom (8 positive pixel-delta scroll events at fixed cursor X).
    let (ruler_bounds, _) = read_ruler_and_timeline_bounds(cx, &h.view)?;
    let (initial_pps, initial_offset, lanes_bounds) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.timeline_px_per_sec,
            wb.timeline_ui.lanes_scroll_handle.offset(),
            wb.timeline_ui.lanes_scroll_handle.bounds(),
        )
    });
    let viewport_origin_x = f32::from(lanes_bounds.origin.x);
    let viewport_width = f32::from(lanes_bounds.size.width);
    ensure!(
        viewport_width > 200.0,
        "expected valid timeline lanes viewport width, got {viewport_width}"
    );

    let cursor_viewport_x = (viewport_width * 0.45).clamp(120.0, 300.0);
    let cursor_x = viewport_origin_x + cursor_viewport_x;
    let cursor_y = lane_center_y(ruler_bounds, video_track_idx);

    let old_scroll_x = (-f32::from(initial_offset.x)).max(0.0);
    let anchor_sec_before = ((old_scroll_x + cursor_viewport_x) / initial_pps) as f64;

    let cmd_mods = Modifiers {
        platform: true,
        ..Default::default()
    };
    for _ in 0..8 {
        cx.simulate_event(
            h.handle,
            ScrollEvent {
                position: point(px(cursor_x), px(cursor_y)),
                delta: ScrollDelta::Pixels(point(px(0.0), px(24.0))),
                modifiers: cmd_mods,
                touch_phase: TouchPhase::Moved,
                source: ScrollSource::Pointer,
            },
        );
    }
    pump_frame(cx, h.handle)?;

    let (final_pps, final_offset) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.timeline_px_per_sec,
            wb.timeline_ui.lanes_scroll_handle.offset(),
        )
    });
    let new_scroll_x = (-f32::from(final_offset.x)).max(0.0);
    let anchor_sec_after = ((new_scroll_x + cursor_viewport_x) / final_pps) as f64;
    let drift_sec = (anchor_sec_after - anchor_sec_before).abs();

    ensure!(
        final_pps > initial_pps * 1.5,
        "expected significant zoom-in after 8x Cmd+Scroll: {initial_pps:.2} -> {final_pps:.2} px/s"
    );
    ensure!(
        drift_sec < 0.05,
        "expected anchored cursor timestamp drift < 0.05s, got {drift_sec:.4}s (before={anchor_sec_before:.4}s, after={anchor_sec_after:.4}s, scroll_x={new_scroll_x:.2}, pps={final_pps:.2})"
    );
    Ok(())
}

/// Scenario 8:
/// Multi-session Agent chat tabs (`test_start_new_chat_session`, `test_switch_to_chat_tab`),
/// read-only Quick Chat panel, and unified `is_any_text_input_focused` hotkey shield preventing
/// `"a"`, `"b"`, `"v"`, and `" "` / `"space"` from triggering timeline/canvas/playback shortcuts.
fn e2e_08_agent_multi_session_tabs_readonly_quick_chat_and_focus_hotkey_shield(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    // Commit a second revision upfront so Hold-V compare WOULD trigger if 'v' were not shielded!
    let (session_1_id, doc_html_before) = cx.update_window(h.handle, |_, win, cx| {
        h.view.update(cx, |wb, cx| {
            wb.doc.title = "E2E Shield Baseline".to_string();
            wb.commit_doc("e2e shield baseline rev");

            // Give Session 1 a user message so starting Session 2 preserves Tab 1 cleanly.
            wb.chat.replace_messages(vec![ChatMessage {
                id: 1,
                role: ChatMessageRole::User,
                header: String::new(),
                body: "Session 1 prompt".to_string(),
                streaming: false,
                meta: ChatMessageMeta::User {
                    agent_id: "fx".to_string(),
                },
            }]);
            let s1 = wb.chat_ui.active_session_id.clone();

            wb.test_start_new_chat_session(Some(win), cx);
            wb.chat.replace_messages(vec![ChatMessage {
                id: 1,
                role: ChatMessageRole::User,
                header: String::new(),
                body: "Session 2 prompt".to_string(),
                streaming: false,
                meta: ChatMessageMeta::User {
                    agent_id: "fx".to_string(),
                },
            }]);
            (s1, wb.doc.to_html())
        })
    })?;
    pump_frame(cx, h.handle)?;

    let (session_2_id, open_tabs) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.chat_ui.active_session_id.clone(),
            wb.chat_ui.open_tab_ids.clone(),
        )
    });
    ensure!(
        session_2_id != session_1_id && open_tabs.len() >= 2,
        "expected >= 2 distinct open session tabs, got active={session_2_id}, tabs={open_tabs:?}"
    );

    // Switch back to Session 1 and verify its message restores, then switch back to Session 2.
    cx.update_entity(&h.view, |wb, cx| {
        wb.test_switch_to_chat_tab(&session_1_id, cx);
    });
    pump_frame(cx, h.handle)?;
    let (cur_id_1, msg_body_1) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.chat_ui.active_session_id.clone(),
            wb.chat
                .messages
                .first()
                .map(|m| m.body.clone())
                .unwrap_or_default(),
        )
    });
    ensure!(
        cur_id_1 == session_1_id && msg_body_1 == "Session 1 prompt",
        "expected switch back to Session 1 with its prompt restored, got id={cur_id_1}, body={msg_body_1:?}"
    );

    cx.update_entity(&h.view, |wb, cx| {
        wb.test_switch_to_chat_tab(&session_2_id, cx);
    });
    pump_frame(cx, h.handle)?;
    let cur_id_2 = cx.read_entity(&h.view, |wb, _| wb.chat_ui.active_session_id.clone());
    ensure!(
        cur_id_2 == session_2_id,
        "expected switch back to Session 2 ({session_2_id}), got {cur_id_2}"
    );

    // Open Quick Chat, render a frame so quick_chat_input mounts, and explicitly focus it.
    cx.update_window(h.handle, |_, win, cx| {
        h.view.update(cx, |wb, cx| {
            wb.test_toggle_quick_chat(win, cx);
        });
    })?;
    pump_frame(cx, h.handle)?;

    let shield_active = cx.update_window(h.handle, |_, win, cx| {
        let input = h
            .view
            .read(cx)
            .chat_ui
            .quick_chat_input
            .clone()
            .expect("quick_chat_input must exist once Quick Chat is open");
        let fh = input.read(cx).focus_handle(cx);
        win.focus(&fh, cx);
        h.view.read(cx).is_any_text_input_focused(win, cx)
    })?;
    ensure!(
        shield_active,
        "expected is_any_text_input_focused == true when quick_chat_input is focused"
    );
    pump_frame(cx, h.handle)?;

    // Type "abv " into focused quick_chat_input, then also send a "space" keystroke.
    cx.simulate_input(h.handle, "abv ");
    pump_frame(cx, h.handle)?;

    let quick_input_after_abv = cx.read_entity(&h.view, |wb, cx| {
        wb.chat_ui
            .quick_chat_input
            .as_ref()
            .map(|i| i.read(cx).value().to_string())
            .unwrap_or_default()
    });
    ensure!(
        quick_input_after_abv == "abv ",
        "expected quick_chat_input to receive exact 'abv ', got {quick_input_after_abv:?}"
    );

    cx.simulate_keystrokes(h.handle, "space");
    pump_frame(cx, h.handle)?;

    let (is_playing, tool_mode, compare_active, doc_html_after) =
        cx.read_entity(&h.view, |wb, _| {
            (
                wb.is_playing,
                wb.timeline_ui.tool_mode,
                wb.shell.canvas.compare_before_active,
                wb.doc.to_html(),
            )
        });

    ensure!(
        !is_playing,
        "Space inside quick_chat_input MUST NOT start playback"
    );
    ensure!(
        tool_mode == TimelineToolMode::Select,
        "Typing 'a'/'b' inside quick_chat_input MUST NOT change timeline tool_mode (got {tool_mode:?})"
    );
    ensure!(
        !compare_active,
        "Typing 'v' inside quick_chat_input MUST NOT activate Hold-V compare"
    );
    ensure!(
        doc_html_after == doc_html_before,
        "expected TimelineDocument to remain 100% untouched during read-only Quick Chat typing"
    );
    Ok(())
}

/// Scenario 9:
/// Viva v0.5.0 creator closed-loop integration:
/// - `ExportMp4` opens native Export Settings modal, shields stage hotkeys, and `Escape` closes it.
/// - Inline project title rename (`begin_inline_project_rename` / `commit_inline_project_rename`)
///   shields stage `Space` playback while editing, updates `doc.title`, and creates a new revision.
/// - Pro NLE `J / K / L` shuttle playback steps `1× -> 2×`, reverses `-1×`, and stops at `0×`.
/// - Test isolation leaves `timeline_ui.auto_ingest_enabled == false`, and `toggle_auto_ingest_enabled`
///   flips it cleanly.
fn e2e_09_v050_export_modal_inline_project_rename_and_jkl_shuttle(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    focus_workbench_root(cx, h.handle, &h.view)?;

    // 1. Export modal opens via ExportMp4 action, shields hotkeys, and closes cleanly on Escape.
    cx.dispatch_action(h.handle, ExportMp4);
    pump_frame(cx, h.handle)?;

    let (modal_open, modal_fmt, shielded_by_modal) = cx.update_window(h.handle, |_, win, cx| {
        let wb = h.view.read(cx);
        (
            wb.export_ui.is_open,
            wb.export_ui.format,
            wb.is_any_text_input_focused(win, cx),
        )
    })?;
    ensure!(
        modal_open && modal_fmt == ExportFormat::Mp4,
        "expected ExportMp4 action to open Export modal for Mp4, got open={modal_open}, fmt={modal_fmt:?}"
    );
    ensure!(
        shielded_by_modal,
        "expected open Export modal to shield stage hotkeys via is_any_text_input_focused"
    );

    send_key_down(cx, h.handle, "escape")?;
    pump_frame(cx, h.handle)?;

    let modal_after_esc = cx.read_entity(&h.view, |wb, _| wb.export_ui.is_open);
    ensure!(
        !modal_after_esc,
        "expected Escape key to close Export modal"
    );

    // 2. Inline project rename shields Space playback and commits a new revision on rename.
    let revs_before_rename = cx.read_entity(&h.view, |wb, _| {
        wb.workspace.list_revisions().map(|r| r.len()).unwrap_or(0)
    });
    cx.update_window(h.handle, |_, win, cx| {
        h.view.update(cx, |wb, cx| {
            wb.begin_inline_project_rename(win, cx);
        });
    })?;
    pump_frame(cx, h.handle)?;

    let (renaming_now, shielded_by_rename) = cx.update_window(h.handle, |_, win, cx| {
        let wb = h.view.read(cx);
        (
            wb.shell.project.renaming_title,
            wb.is_any_text_input_focused(win, cx),
        )
    })?;
    ensure!(
        renaming_now && shielded_by_rename,
        "expected inline project rename to be active and shield stage hotkeys"
    );

    // Space while renaming MUST NOT trigger playback.
    send_key_down(cx, h.handle, "space")?;
    pump_frame(cx, h.handle)?;
    let playing_while_renaming = cx.read_entity(&h.view, |wb, _| wb.is_playing);
    ensure!(
        !playing_while_renaming,
        "Space while renaming project title MUST NOT start playback"
    );

    cx.update_window(h.handle, |_, win, cx| {
        let input = h
            .view
            .read(cx)
            .shell
            .project
            .rename_input
            .clone()
            .expect("rename_input must be initialized");
        input.update(cx, |state, cx| {
            state.set_value("Viva v0.5.0 Master".to_string(), win, cx);
        });
        h.view.update(cx, |wb, cx| {
            wb.commit_inline_project_rename(Some(win), cx);
        });
    })?;
    pump_frame(cx, h.handle)?;

    let (renamed_title, still_renaming, revs_after_rename) = cx.read_entity(&h.view, |wb, _| {
        let revs = wb.workspace.list_revisions().map(|r| r.len()).unwrap_or(0);
        (wb.doc.title.clone(), wb.shell.project.renaming_title, revs)
    });
    ensure!(
        renamed_title == "Viva v0.5.0 Master" && !still_renaming,
        "expected committed title 'Viva v0.5.0 Master' and renaming_title=false, got {renamed_title:?} / {still_renaming}"
    );
    ensure!(
        revs_after_rename == revs_before_rename + 1,
        "expected inline project rename to record a revision ({revs_before_rename} -> {revs_after_rename})"
    );

    // 3. Pro NLE J / K / L multi-speed shuttle playback on focused workbench root.
    focus_workbench_root(cx, h.handle, &h.view)?;
    send_key_down(cx, h.handle, "l")?;
    pump_frame(cx, h.handle)?;
    send_key_down(cx, h.handle, "l")?;
    pump_frame(cx, h.handle)?;

    let (playing_2x, rate_2x) = cx.read_entity(&h.view, |wb, _| {
        (wb.is_playing, wb.shell.project.shuttle_rate)
    });
    ensure!(
        playing_2x && (rate_2x - 2.0).abs() < 0.05,
        "expected double 'l' press to reach 2× shuttle playback, got playing={playing_2x}, rate={rate_2x}"
    );

    send_key_down(cx, h.handle, "j")?;
    pump_frame(cx, h.handle)?;
    let (playing_rev, rate_rev) = cx.read_entity(&h.view, |wb, _| {
        (wb.is_playing, wb.shell.project.shuttle_rate)
    });
    ensure!(
        playing_rev && (rate_rev - (-1.0)).abs() < 0.05,
        "expected 'j' press to switch to -1× reverse shuttle, got playing={playing_rev}, rate={rate_rev}"
    );

    send_key_down(cx, h.handle, "k")?;
    pump_frame(cx, h.handle)?;
    let (playing_stopped, rate_stopped) = cx.read_entity(&h.view, |wb, _| {
        (wb.is_playing, wb.shell.project.shuttle_rate)
    });
    ensure!(
        !playing_stopped && rate_stopped.abs() < 0.05,
        "expected 'k' press to stop playback and reset shuttle_rate=0, got playing={playing_stopped}, rate={rate_stopped}"
    );

    // 4. Test isolation invariant for auto-ingest + clean runtime toggle.
    let initial_auto_ingest = cx.read_entity(&h.view, |wb, _| wb.timeline_ui.auto_ingest_enabled);
    ensure!(
        !initial_auto_ingest,
        "expected new_isolated_for_test to disable auto_ingest_enabled for deterministic CI"
    );
    cx.update_entity(&h.view, |wb, cx| {
        wb.toggle_auto_ingest_enabled(cx);
    });
    pump_frame(cx, h.handle)?;
    let toggled_auto_ingest = cx.read_entity(&h.view, |wb, _| wb.timeline_ui.auto_ingest_enabled);
    ensure!(
        toggled_auto_ingest,
        "expected toggle_auto_ingest_enabled to enable auto-ingest"
    );
    cx.update_entity(&h.view, |wb, cx| {
        wb.toggle_auto_ingest_enabled(cx);
    });
    pump_frame(cx, h.handle)?;
    Ok(())
}

/// Scenario 10:
/// Viva v0.5.1 verification of:
/// - Full Retina `1920×1080` resting preview frame dimensions (`preview_dimensions_for_doc`)
/// - Multi-step ACP turn interleaving (`Assistant -> Tool -> Assistant`), in-place `tool_call_id`
///   deduplication (40 duplicate events collapsed cleanly), GFM tables, horizontal rules, nested
///   bold-code/links, italics, and interactive timecode `StyledText`/`InteractiveText` layout & paint
/// - Turn-aware visible windowing keeping User + Assistant turns visible despite heavy tool bursts
/// - Structured diagnostics summary clipboard export (`copy_diagnostics_summary`)
fn e2e_10_v051_agent_harness_gfm_retina_preview_and_diagnostics(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    // 1. Resting preview matches native 1920×1080 Retina resolution.
    let (doc_preview_dims, img_size) = cx.read_entity(&h.view, |wb, _| {
        (
            preview_dimensions_for_doc(&wb.doc),
            wb.preview_image.size(0),
        )
    });
    ensure!(
        doc_preview_dims == (1920, 1080),
        "expected 1920x1080 preview dimensions, got {doc_preview_dims:?}"
    );
    ensure!(
        img_size.width.0 == 1920 && img_size.height.0 == 1080,
        "expected resting preview RenderImage to be 1920x1080, got {}x{}",
        img_size.width.0,
        img_size.height.0
    );

    // 2. Multi-step ACP turn with 40 duplicate tool events + rich GFM Markdown + timecode pill.
    cx.update_entity(&h.view, |wb, cx| {
        wb.chat.replace_messages(Vec::new());
        wb.chat.push_user("fx", "请生成 Singee 六幕 1080p 动画短片");
        wb.chat.begin_assistant_stream("fx");
        wb.chat.apply_stream_event(AcpStreamEvent::AgentConnected {
            name: "fx".into(),
            version: "0.0.21".into(),
        });
        wb.chat
            .apply_stream_event(AcpStreamEvent::ThoughtDelta("分析 Singee 项目结构与配色。".into()));
        wb.chat
            .apply_stream_event(AcpStreamEvent::TextDelta("我先查看当前时间线与项目资产。".into()));
        for i in 0..40 {
            wb.chat.apply_stream_event(AcpStreamEvent::ToolCallUpdated {
                tool_call_id: "tc-render-1".into(),
                title: if i == 39 {
                    "Rendered 6 scenes".into()
                } else {
                    "Running".into()
                },
                kind: Some("execute".into()),
                status: if i == 39 {
                    "completed".into()
                } else {
                    "in_progress".into()
                },
                locations: vec!["source/timelines/landscape-main.html".into()],
            });
        }
        wb.chat.apply_stream_event(AcpStreamEvent::TextDelta(
            "### 交付总结\n\n| 幕次 | 时长 | 说明 |\n| :--- | :--- | :--- |\n| **01 · 品牌亮相** | `05.5s` | *录歌，本该如此纯粹* |\n\n---\n\n- **主时间线**：`landscape-main.html`\n  - 详见 **[Singee (`v0.8.0`)](https://github.com/zzqDeco/singee)** 并在 [00:02] 复核。\n"
                .into(),
        ));
        wb.chat.finish_assistant_turn(&AcpTurnResult {
            agent_name: "fx".into(),
            agent_version: "0.0.21".into(),
            session_id: "sess-v051".into(),
            turn_index: 0,
            reply_text: String::new(),
            stop_reason: "end_turn".into(),
            tool_calls: Vec::new(),
            permission_decisions: Vec::new(),
            cancelled: false,
            unconsumed_steers: Vec::new(),
        });
        cx.notify();
    });

    // Pump real Metal frame to verify StyledText + InteractiveText + GFM Table layout & paint.
    pump_frame(cx, h.handle)?;

    let (tool_count, assistant_count, window_start, roles) = cx.read_entity(&h.view, |wb, _| {
        let tools = wb
            .chat
            .messages
            .iter()
            .filter(|m| m.role == ChatMessageRole::Tool)
            .count();
        let assistants = wb
            .chat
            .messages
            .iter()
            .filter(|m| m.role == ChatMessageRole::Assistant)
            .count();
        let ws = compute_visible_window_start_turn_aware(&wb.chat.messages, 80);
        let roles: Vec<ChatMessageRole> = wb.chat.messages.iter().map(|m| m.role).collect();
        (tools, assistants, ws, roles)
    });
    ensure!(
        tool_count == 1,
        "expected 40 updates for same tool_call_id to deduplicate to 1 Tool row, got {tool_count}"
    );
    ensure!(
        assistant_count == 2,
        "expected chronological interleaving to create 2 Assistant segments, got {assistant_count} ({roles:?})"
    );
    ensure!(
        window_start == 0,
        "expected turn-aware visible windowing to preserve full turn from index 0, got {window_start}"
    );

    // 3. Copy diagnostics summary reports version 0.5.1 and logs directory.
    let summary = cx.update_entity(&h.view, |wb, cx| wb.copy_diagnostics_summary(cx));
    pump_frame(cx, h.handle)?;
    ensure!(
        summary.contains("Viva v0.5.1") && summary.contains("Logs:"),
        "expected diagnostics summary to contain version and Logs path, got:\n{summary}"
    );
    Ok(())
}

/// Scenario 11: Native `Settings… (⌘,)` modal, live appearance/locale switching via Settings &
/// macOS menu actions, Escape dismissal, and decluttered Command Palette (`⌘K`).
fn e2e_11_settings_modal_theme_locale_and_creator_palette(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    focus_workbench_root(cx, h.handle, &h.view)?;

    // 1. OpenSettings action opens the native Settings modal and shields stage hotkeys.
    cx.dispatch_action(h.handle, OpenSettings);
    pump_frame(cx, h.handle)?;

    let (settings_open, shielded, persist_disabled) =
        cx.update_window(h.handle, |_, win, cx| {
            let wb = h.view.read(cx);
            (
                wb.shell.settings_open,
                wb.is_any_text_input_focused(win, cx),
                !wb.shell.persist_to_disk,
            )
        })?;
    ensure!(
        settings_open && shielded && persist_disabled,
        "expected OpenSettings to open modal with hotkey shield and isolated test persistence (open={settings_open}, shielded={shielded}, isolated={persist_disabled})"
    );

    // 2. Switching appearance via Settings / menu actions updates VivaTheme & ShellLayoutState live.
    cx.dispatch_action(h.handle, SetThemeLight);
    pump_frame(cx, h.handle)?;
    let (light_mode, light_pref) = cx.update_window(h.handle, |_, _, cx| {
        (
            cx.viva_theme().mode,
            h.view.read(cx).shell.layout.preferred_theme.clone(),
        )
    })?;
    ensure!(
        light_mode == ThemeMode::Light && light_pref.as_deref() == Some("light"),
        "expected SetThemeLight to switch to Light mode, got mode={light_mode:?}, pref={light_pref:?}"
    );

    cx.dispatch_action(h.handle, SetThemeSystem);
    pump_frame(cx, h.handle)?;
    let (sys_override, sys_pref) = cx.update_window(h.handle, |_, _, cx| {
        (
            cx.viva_theme().appearance_override,
            h.view.read(cx).shell.layout.preferred_theme.clone(),
        )
    })?;
    ensure!(
        sys_override.is_none() && sys_pref.as_deref() == Some("system"),
        "expected SetThemeSystem to clear appearance override, got override={sys_override:?}, pref={sys_pref:?}"
    );

    cx.dispatch_action(h.handle, SetThemeDark);
    pump_frame(cx, h.handle)?;
    let dark_mode = cx.update_window(h.handle, |_, _, cx| cx.viva_theme().mode)?;
    ensure!(
        dark_mode == ThemeMode::Dark,
        "expected SetThemeDark to restore Dark mode, got {dark_mode:?}"
    );

    // 3. Switching language via Settings / menu actions updates locale and ShellLayoutState live.
    cx.dispatch_action(h.handle, SetLocaleEn);
    pump_frame(cx, h.handle)?;
    let en_pref = cx.read_entity(&h.view, |wb, _| wb.shell.layout.preferred_locale.clone());
    ensure!(
        current_locale() == AppLocale::En && en_pref.as_deref() == Some("en"),
        "expected SetLocaleEn to switch locale to en, got {:?} / {en_pref:?}",
        current_locale()
    );

    cx.dispatch_action(h.handle, SetLocaleZhCn);
    pump_frame(cx, h.handle)?;
    let zh_pref = cx.read_entity(&h.view, |wb, _| wb.shell.layout.preferred_locale.clone());
    ensure!(
        current_locale() == AppLocale::ZhCn && zh_pref.as_deref() == Some("zh-CN"),
        "expected SetLocaleZhCn to restore zh-CN, got {:?} / {zh_pref:?}",
        current_locale()
    );

    // 4. Escape dismisses the Settings modal cleanly.
    send_key_down(cx, h.handle, "escape")?;
    pump_frame(cx, h.handle)?;
    let still_open = cx.read_entity(&h.view, |wb, _| wb.shell.settings_open);
    ensure!(!still_open, "expected Escape key to close Settings modal");

    // 5. Command Palette catalog exposes OpenSettings (⌘,) and omits raw theme/locale rows.
    let project = ProjectContext::default();
    let cat_zh = StaticCatalog::build(CatalogLocale::ZhCn);
    ensure!(
        !cat_zh.entries().iter().any(
            |e| e.id.starts_with("action:set_theme_") || e.id.starts_with("action:set_locale_")
        ),
        "Command Palette must not list raw SetTheme/SetLocale actions"
    );
    let hits = cat_zh.search("外观", PaletteFilter::Actions, &project, &[], 10);
    ensure!(
        hits.iter().any(|hit| {
            hit.entry.payload == CatalogPayload::Action(AppActionId::OpenSettings)
                && hit.entry.shortcut.as_deref() == Some("⌘,")
        }),
        "searching '外观' in Command Palette should route to OpenSettings (⌘,)"
    );
    Ok(())
}

/// Scenario 12: Smart sticky-to-bottom auto-scroll in `#chat-thread-scroll` + upward wheel unpin +
/// re-pin, AND unified collapsed-by-default reasoning + tool `ActivityGroup` during live execution.
fn e2e_12_agent_sticky_bottom_scroll_and_collapsed_activity_group(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    focus_workbench_root(cx, h.handle, &h.view)?;

    // 1. Seed a tall multi-turn conversation + active streaming turn with interleaved thoughts & tools.
    cx.update_entity(&h.view, |wb, cx| {
        wb.chat.replace_messages(Vec::new());
        wb.chat_ui.clear_thread_ui();
        wb.test_set_acp_busy(true);

        for i in 1..=8 {
            wb.chat
                .push_user("fx", &format!("Turn #{i}: analyze clip timing and audio levels."));
            wb.chat.begin_assistant_stream("fx CLI (ACP Native)");
            wb.chat.apply_stream_event(AcpStreamEvent::TextDelta(format!(
                "Turn #{i} completed.\n\n- Checked main video track V1 and audio track A1\n- Verified loudness target at -14 LUFS\n- Ready for the next adjustment step.\n"
            )));
            wb.chat.finish_assistant_turn(&AcpTurnResult {
                agent_name: "fx CLI (ACP Native)".into(),
                agent_version: "0.0.21".into(),
                session_id: "sess-sticky".into(),
                turn_index: i,
                reply_text: String::new(),
                stop_reason: "end_turn".into(),
                tool_calls: Vec::new(),
                permission_decisions: Vec::new(),
                cancelled: false,
                unconsumed_steers: Vec::new(),
            });
        }

        // Start a live executing turn with interleaved Thought -> Tool -> Thought -> Tool.
        wb.chat.push_user("fx", "Run full timeline polish now");
        wb.chat.begin_assistant_stream("fx CLI (ACP Native)");
        wb.chat.apply_stream_event(AcpStreamEvent::ThoughtDelta(
            "Inspecting current timeline structure and silence gaps...\nPlanning 3 steps.".into(),
        ));
        wb.chat.apply_stream_event(AcpStreamEvent::ToolCallUpdated {
            tool_call_id: "call_info".into(),
            title: "get_project_info".into(),
            kind: Some("read".into()),
            status: "completed".into(),
            locations: vec![],
        });
        wb.chat.apply_stream_event(AcpStreamEvent::ThoughtDelta(
            "Detected 4 pauses longer than 0.5s, trimming now...".into(),
        ));
        wb.chat.apply_stream_event(AcpStreamEvent::ToolCallUpdated {
            tool_call_id: "call_cut".into(),
            title: "cut_ranges".into(),
            kind: Some("edit".into()),
            status: "in_progress".into(),
            locations: vec!["source/flova.html".into()],
        });
        wb.chat_ui.pin_thread_to_bottom();
        cx.notify();
    });

    pump_frame(cx, h.handle)?;
    pump_frame(cx, h.handle)?;

    // 2. Verify collapsed-by-default activity group and automatic pin to bottom on overflow.
    let (pinned, expanded_empty, offset_y, max_y, scroll_bounds) =
        cx.read_entity(&h.view, |wb, _| {
            (
                wb.chat_ui.thread_stick_to_bottom,
                wb.chat_ui.expanded_tool_groups.is_empty(),
                f32::from(wb.chat_ui.thread_scroll.offset().y),
                f32::from(wb.chat_ui.thread_scroll.max_offset().y),
                wb.chat_ui.thread_scroll.bounds(),
            )
        });
    ensure!(
        expanded_empty,
        "interleaved thoughts & tools must remain collapsed by default during execution"
    );
    ensure!(
        max_y > 100.0,
        "expected overflowing chat thread (max_y > 100px), got max_y={max_y}"
    );
    let dist_pinned = scroll_distance_from_bottom_px(offset_y, max_y);
    ensure!(
        pinned && dist_pinned <= 2.0,
        "expected thread auto-pinned to bottom (pinned={pinned}, offset_y={offset_y}, max_y={max_y}, dist={dist_pinned})"
    );

    // 3. Upward wheel scroll over `#chat-thread-scroll` disengages stickiness and reveals jump pill.
    cx.simulate_event(
        h.handle,
        ScrollEvent {
            position: scroll_bounds.center(),
            delta: ScrollDelta::Pixels(point(px(0.0), px(220.0))),
            modifiers: Modifiers::default(),
            touch_phase: TouchPhase::Moved,
            source: ScrollSource::Pointer,
        },
    );
    pump_frame(cx, h.handle)?;

    let (pinned_after_up, offset_after_up, max_after_up) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.chat_ui.thread_stick_to_bottom,
            f32::from(wb.chat_ui.thread_scroll.offset().y),
            f32::from(wb.chat_ui.thread_scroll.max_offset().y),
        )
    });
    let dist_after_up = scroll_distance_from_bottom_px(offset_after_up, max_after_up);
    ensure!(
        !pinned_after_up && dist_after_up > 100.0,
        "expected upward scroll to disengage sticky-bottom (pinned={pinned_after_up}, dist={dist_after_up})"
    );

    // 4. Subsequent streaming chunks MUST NOT yank the user back to bottom while unpinned.
    cx.update_entity(&h.view, |wb, cx| {
        wb.chat.apply_stream_event(AcpStreamEvent::TextDelta(
            "Streaming reply line 1.\n\nStreaming reply line 2.\n\nStreaming reply line 3.\n"
                .into(),
        ));
        wb.chat_ui.follow_thread_bottom_if_pinned();
        cx.notify();
    });
    pump_frame(cx, h.handle)?;

    let (pinned_while_reading, offset_while_reading, max_while_reading) =
        cx.read_entity(&h.view, |wb, _| {
            (
                wb.chat_ui.thread_stick_to_bottom,
                f32::from(wb.chat_ui.thread_scroll.offset().y),
                f32::from(wb.chat_ui.thread_scroll.max_offset().y),
            )
        });
    let dist_while_reading =
        scroll_distance_from_bottom_px(offset_while_reading, max_while_reading);
    ensure!(
        !pinned_while_reading && dist_while_reading > 100.0,
        "streaming must not yank user back to bottom after scrolling up (pinned={pinned_while_reading}, dist={dist_while_reading})"
    );

    // 5. Re-pinning snaps back to bottom and follows new output again.
    cx.update_entity(&h.view, |wb, cx| {
        wb.test_set_acp_busy(false);
        wb.chat_ui.pin_thread_to_bottom();
        cx.notify();
    });
    pump_frame(cx, h.handle)?;
    let (pinned_restored, offset_restored, max_restored) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.chat_ui.thread_stick_to_bottom,
            f32::from(wb.chat_ui.thread_scroll.offset().y),
            f32::from(wb.chat_ui.thread_scroll.max_offset().y),
        )
    });
    let dist_restored = scroll_distance_from_bottom_px(offset_restored, max_restored);
    ensure!(
        pinned_restored && dist_restored <= 2.0,
        "expected re-pinning to snap straight back to bottom (pinned={pinned_restored}, dist={dist_restored})"
    );
    Ok(())
}

/// Scenario 13: Mid-turn direct steering (`Enter`), non-interrupting queue (`⌥Enter`), queue
/// strip promote/remove, and native ACP Model / Provider / Effort selector persistence.
fn e2e_13_mid_turn_steer_queue_and_acp_model_selector(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    // 1. Seed realistic ACP configOptions (provider + grouped/flat model + thought_level).
    cx.update_entity(&h.view, |wb, cx| {
        wb.shell.layout.right_dock_open = true;
        wb.shell.layout.right_dock_tab = viva_app::ui::shell::RightDockTab::Assistant;
        wb.chat_ui.acp_config_options = vec![
            AcpConfigOption {
                id: "provider".into(),
                name: "Provider".into(),
                category: Some("model_config".into()),
                description: None,
                current_value: "gateway".into(),
                options: vec![
                    AcpConfigChoice {
                        value: "gateway".into(),
                        name: "Gateway".into(),
                        description: None,
                        group: None,
                    },
                    AcpConfigChoice {
                        value: "google".into(),
                        name: "Google".into(),
                        description: None,
                        group: None,
                    },
                ],
            },
            AcpConfigOption {
                id: "model".into(),
                name: "Model".into(),
                category: Some("model".into()),
                description: None,
                current_value: "gemini-4-neon".into(),
                options: vec![
                    AcpConfigChoice {
                        value: "gemini-4-neon".into(),
                        name: "Gemini 4 Neon".into(),
                        description: Some("Fast balanced reasoning".into()),
                        group: Some("Google".into()),
                    },
                    AcpConfigChoice {
                        value: "gemini-4-hydrogen".into(),
                        name: "Gemini 4 Hydrogen".into(),
                        description: Some("Deep creative planning".into()),
                        group: Some("Google".into()),
                    },
                ],
            },
            AcpConfigOption {
                id: "effort".into(),
                name: "Effort".into(),
                category: Some("thought_level".into()),
                description: None,
                current_value: "medium".into(),
                options: vec![
                    AcpConfigChoice {
                        value: "low".into(),
                        name: "Low".into(),
                        description: None,
                        group: None,
                    },
                    AcpConfigChoice {
                        value: "medium".into(),
                        name: "Medium".into(),
                        description: None,
                        group: None,
                    },
                    AcpConfigChoice {
                        value: "high".into(),
                        name: "High".into(),
                        description: None,
                        group: None,
                    },
                ],
            },
        ];
        cx.notify();
    });
    pump_frame(cx, h.handle)?;

    // 2. Select a different model while idle -> updates active value and persists in layout store.
    cx.update_entity(&h.view, |wb, cx| {
        wb.test_select_acp_config_option("model".into(), "gemini-4-hydrogen".into(), cx);
    });
    pump_frame(cx, h.handle)?;
    let (model_val, persisted_model) = cx.read_entity(&h.view, |wb, _| {
        let cur = wb
            .chat_ui
            .acp_config_options
            .iter()
            .find(|o| o.id == "model")
            .map(|o| o.current_value.clone());
        let saved = wb
            .shell
            .layout
            .preferred_agent_configs
            .get("fx")
            .and_then(|m| m.get("model"))
            .cloned();
        (cur, saved)
    });
    ensure!(
        model_val.as_deref() == Some("gemini-4-hydrogen")
            && persisted_model.as_deref() == Some("gemini-4-hydrogen"),
        "expected model switch to update active option and persist per agent (cur={model_val:?}, saved={persisted_model:?})"
    );

    // 3. Pure ACP v1 agent (`AcpSteerProtocol::None`): pressing Enter while busy MUST queue
    //    losslessly (`steer_now == false`, `pending_steer_cancel == false`), reserving hard
    //    cancellation strictly for explicit `[打断发送]` / `[■ 停止]` clicks.
    cx.update_window(h.handle, |_, window, cx| {
        h.view.update(cx, |wb, cx| {
            wb.chat_ui.active_steer_protocol = AcpSteerProtocol::None;
            wb.test_set_acp_busy(true);
            if let Some(ref composer) = wb.chat_ui.composer_state {
                composer.update(cx, |s, cx| {
                    s.set_value("Make the intro cut twice as snappy", window, cx);
                });
            }
            cx.notify();
        });
    })?;
    pump_frame(cx, h.handle)?;

    cx.update_window(h.handle, |_, window, cx| {
        h.view.update(cx, |wb, cx| {
            wb.test_submit_composer_with_mode(true, window, cx);
        });
    })?;
    pump_frame(cx, h.handle)?;

    let (draft_after_enter, pending_cancel, queue_count, first_is_steer) =
        cx.read_entity(&h.view, |wb, cx| {
            let draft = wb
                .chat_ui
                .composer_state
                .as_ref()
                .map(|s| s.read(cx).value().to_string())
                .unwrap_or_default();
            (
                draft,
                wb.chat_ui.pending_steer_cancel,
                wb.chat_ui.queued_prompts.len(),
                wb.chat_ui
                    .queued_prompts
                    .first()
                    .is_some_and(|q| q.steer_now),
            )
        });
    ensure!(
        draft_after_enter.is_empty() && !pending_cancel && queue_count == 1 && !first_is_steer,
        "expected Enter on pure ACP v1 agent to queue losslessly without session/cancel (draft={draft_after_enter:?}, pending_cancel={pending_cancel}, len={queue_count}, steer={first_is_steer})"
    );

    // 4. Queue a second follow-up prompt using real Option+Enter keystroke.
    cx.update_window(h.handle, |_, window, cx| {
        h.view.update(cx, |wb, cx| {
            if let Some(ref composer) = wb.chat_ui.composer_state {
                composer.update(cx, |s, cx| {
                    s.set_value("Also lower background music by 4dB", window, cx);
                });
                let fh = composer.read(cx).focus_handle(cx);
                window.focus(&fh, cx);
            }
            cx.notify();
        });
    })?;
    pump_frame(cx, h.handle)?;
    cx.simulate_event(
        h.handle,
        KeyDownEvent {
            keystroke: Keystroke {
                modifiers: Modifiers {
                    alt: true,
                    ..Modifiers::default()
                },
                key: "enter".into(),
                key_char: None,
            },
            is_held: false,
            prefer_character_input: false,
        },
    );
    pump_frame(cx, h.handle)?;

    let (queue_len, second_id, second_is_steer) = cx.read_entity(&h.view, |wb, _| {
        let len = wb.chat_ui.queued_prompts.len();
        let second = wb.chat_ui.queued_prompts.get(1);
        (
            len,
            second.map(|q| q.id).unwrap_or(0),
            second.is_some_and(|q| q.steer_now),
        )
    });
    ensure!(
        queue_len == 2 && second_id > 0 && !second_is_steer,
        "expected Option+Enter while busy to append non-interrupting queued prompt (len={queue_len}, second_is_steer={second_is_steer})"
    );

    // 5. Mid-turn effort switch queues pending_config_updates cleanly without dropping the turn.
    cx.update_entity(&h.view, |wb, cx| {
        wb.test_select_acp_config_option("effort".into(), "high".into(), cx);
    });
    pump_frame(cx, h.handle)?;
    let pending_cfg = cx.read_entity(&h.view, |wb, _| wb.chat_ui.pending_config_updates.clone());
    ensure!(
        pending_cfg == vec![("effort".to_string(), "high".to_string())],
        "expected mid-turn effort switch to queue pending_config_updates, got {pending_cfg:?}"
    );

    // 6. Explicit `[打断发送]` promote triggers hard-interrupt steering on pure ACP v1, then remove both.
    let first_id = cx.read_entity(&h.view, |wb, _| wb.chat_ui.queued_prompts[0].id);
    cx.update_entity(&h.view, |wb, cx| {
        wb.test_promote_queued_prompt_and_steer(second_id, cx);
    });
    pump_frame(cx, h.handle)?;
    let (promoted_cancel, promoted_head_id) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.chat_ui.pending_steer_cancel,
            wb.chat_ui.queued_prompts.first().map(|q| q.id),
        )
    });
    ensure!(
        promoted_cancel && promoted_head_id == Some(second_id),
        "expected explicit interrupt promote on pure ACP v1 to set pending_steer_cancel and move item to head"
    );

    cx.update_entity(&h.view, |wb, cx| {
        wb.test_remove_queued_prompt_item(first_id, cx);
        wb.test_remove_queued_prompt_item(second_id, cx);
        cx.notify();
    });
    pump_frame(cx, h.handle)?;
    let (final_queue_len, final_pending_cancel) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.chat_ui.queued_prompts.len(),
            wb.chat_ui.pending_steer_cancel,
        )
    });
    ensure!(
        final_queue_len == 0 && !final_pending_cancel,
        "expected removing all queued items to clear queue and reset pending_steer_cancel"
    );

    // 7. Protocol-negotiated lossless steering (`_meta.fx.steering` / `_session/steering`):
    //    Enter injects losslessly WITHOUT setting `pending_steer_cancel`, while Option+Enter
    //    still queues cleanly and clicking `[立即插入]` injects losslessly without cancellation.
    cx.update_window(h.handle, |_, window, cx| {
        h.view.update(cx, |wb, cx| {
            wb.chat_ui.active_steer_protocol = AcpSteerProtocol::FxMetaPromptSteer;
            if let Some(ref composer) = wb.chat_ui.composer_state {
                composer.update(cx, |s, cx| {
                    s.set_value("Keep total duration under 15 seconds", window, cx);
                });
            }
            cx.notify();
        });
    })?;
    pump_frame(cx, h.handle)?;
    cx.update_window(h.handle, |_, window, cx| {
        h.view.update(cx, |wb, cx| {
            wb.test_submit_composer_with_mode(true, window, cx);
        });
    })?;
    pump_frame(cx, h.handle)?;
    let (early_steers_len, fx_cancel, fx_queue_len) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.chat_ui.pending_early_steers.len(),
            wb.chat_ui.pending_steer_cancel,
            wb.chat_ui.queued_prompts.len(),
        )
    });
    ensure!(
        early_steers_len == 1 && !fx_cancel && fx_queue_len == 0,
        "expected lossless Enter on FxMetaPromptSteer to inject without session/cancel (early={early_steers_len}, cancel={fx_cancel}, queue={fx_queue_len})"
    );

    cx.update_window(h.handle, |_, window, cx| {
        h.view.update(cx, |wb, cx| {
            if let Some(ref composer) = wb.chat_ui.composer_state {
                composer.update(cx, |s, cx| {
                    s.set_value("Export at 1080p60 when done", window, cx);
                });
            }
            wb.test_submit_composer_with_mode(false, window, cx);
        });
    })?;
    pump_frame(cx, h.handle)?;
    let queued_fx_id = cx.read_entity(&h.view, |wb, _| wb.chat_ui.queued_prompts[0].id);
    cx.update_entity(&h.view, |wb, cx| {
        wb.test_promote_queued_prompt_and_steer(queued_fx_id, cx);
    });
    pump_frame(cx, h.handle)?;
    let (early_after_promote, cancel_after_promote, queue_after_promote) =
        cx.read_entity(&h.view, |wb, _| {
            (
                wb.chat_ui.pending_early_steers.len(),
                wb.chat_ui.pending_steer_cancel,
                wb.chat_ui.queued_prompts.len(),
            )
        });
    ensure!(
        early_after_promote == 2 && !cancel_after_promote && queue_after_promote == 0,
        "expected promote on FxMetaPromptSteer to inject losslessly without session/cancel (early={early_after_promote}, cancel={cancel_after_promote}, queue={queue_after_promote})"
    );

    cx.update_entity(&h.view, |wb, cx| {
        wb.chat_ui.pending_early_steers.clear();
        wb.chat_ui.active_steer_protocol = AcpSteerProtocol::None;
        wb.test_set_acp_busy(false);
        cx.notify();
    });
    pump_frame(cx, h.handle)?;

    Ok(())
}

/// Scenario 14: Bidirectional living `DESIGN.md` editing blueprint — one-click open/create in
/// `ProjectDocCategory::Design`, live disk hot-reload when clean after AI edits, and unsaved
/// manual edit conflict preservation when dirty.
fn e2e_14_design_blueprint_bidirectional_live_sync(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    // 1. Open/create DESIGN.md blueprint -> appears first in Documents drawer & opens in editor.
    cx.update_window(h.handle, |_, window, cx| {
        h.view.update(cx, |wb, cx| {
            wb.test_open_or_create_design_blueprint(window, cx);
        });
    })?;
    pump_frame(cx, h.handle)?;

    let (first_rel, first_cat, active_surface, initial_body) = cx.read_entity(&h.view, |wb, cx| {
        let first = wb.drawers_ui.doc_files.first();
        let body = wb
            .drawers_ui
            .doc_editor_state
            .as_ref()
            .map(|s| s.read(cx).value().to_string())
            .unwrap_or_default();
        (
            first.map(|d| d.rel_path.clone()),
            first.map(|d| d.category),
            wb.drawers_ui.active_center_surface.clone(),
            body,
        )
    });
    ensure!(
        first_rel.as_deref() == Some("DESIGN.md")
            && first_cat == Some(viva_app::ui::drawers::ProjectDocCategory::Design)
            && active_surface
                == CenterSurface::DocumentEditor {
                    rel_path: "DESIGN.md".to_string()
                }
            && initial_body.contains("AI_CONTRACT:"),
        "expected DESIGN.md created & opened as Design category row #0 (first={first_rel:?}/{first_cat:?}, surface={active_surface:?})"
    );

    // 2. Simulate AI updating DESIGN.md on disk while the editor is clean -> live hot-reload.
    let ai_updated = "# Editing Blueprint\n\n## 2. Hard Creative Constraints\n- Keep intro under 3s\n\n## 4. Decision Log\n- AI tightened opening hook to 2.8s\n";
    viva_timeline::write_design_doc_atomic(&h.project_root, ai_updated)?;
    cx.update_entity(&h.view, |wb, cx| {
        wb.test_sync_project_documents_from_disk(cx);
    });
    pump_frame(cx, h.handle)?;

    let (reloaded_body, dirty_after_reload, conflict_after_reload) =
        cx.read_entity(&h.view, |wb, cx| {
            let body = wb
                .drawers_ui
                .doc_editor_state
                .as_ref()
                .map(|s| s.read(cx).value().to_string())
                .unwrap_or_default();
            (
                body,
                wb.drawers_ui.doc_editor_dirty,
                wb.drawers_ui.doc_editor_disk_conflict,
            )
        });
    ensure!(
        reloaded_body.contains("AI tightened opening hook to 2.8s")
            && !dirty_after_reload
            && !conflict_after_reload,
        "expected clean DESIGN.md editor to hot-reload AI disk update (dirty={dirty_after_reload}, conflict={conflict_after_reload})"
    );

    // 3. Simulate user typing unsaved manual constraint, then AI writing on disk -> must NOT
    //    clobber user's unsaved buffer and must flag `doc_editor_disk_conflict == true`.
    cx.update_window(h.handle, |_, window, cx| {
        h.view.update(cx, |wb, cx| {
            if let Some(ref editor) = wb.drawers_ui.doc_editor_state {
                editor.update(cx, |s, cx| {
                    s.set_value(
                        "# Manual Unsaved Constraint\n- Never cut speaker smile\n",
                        window,
                        cx,
                    );
                });
            }
            wb.drawers_ui.doc_editor_dirty = true;
            cx.notify();
        });
    })?;
    pump_frame(cx, h.handle)?;

    viva_timeline::write_design_doc_atomic(
        &h.project_root,
        "# External AI Update\n- Added B-roll beat sync\n",
    )?;
    cx.update_entity(&h.view, |wb, cx| {
        wb.test_sync_project_documents_from_disk(cx);
    });
    pump_frame(cx, h.handle)?;

    let (preserved_body, still_dirty, has_conflict) = cx.read_entity(&h.view, |wb, cx| {
        let body = wb
            .drawers_ui
            .doc_editor_state
            .as_ref()
            .map(|s| s.read(cx).value().to_string())
            .unwrap_or_default();
        (
            body,
            wb.drawers_ui.doc_editor_dirty,
            wb.drawers_ui.doc_editor_disk_conflict,
        )
    });
    ensure!(
        preserved_body.contains("Never cut speaker smile") && still_dirty && has_conflict,
        "expected dirty editor to preserve user draft and set doc_editor_disk_conflict=true (dirty={still_dirty}, conflict={has_conflict})"
    );

    Ok(())
}

/// Scenario 15: Multi-monitor window placement capture/resolve, full per-project internal
/// workbench state restore (`.viva/workbench_state.json`), and automatic continuation of an
/// interrupted ACP agent turn (with loop guard and queued follow-up draining).
fn e2e_15_window_placement_workbench_restore_and_interrupted_turn_resume(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    // 1. Multi-monitor window placement capture + fullscreen & unplugged display fallback.
    let (live_placement, resolved_fullscreen, unplugged_resolved) =
        cx.update_window(h.handle, |_, window, cx| {
            let live = SavedWindowPlacement::from_gpui(
                window.window_bounds(),
                window.display(cx).map(|d| d.id()),
                None,
                WORKBENCH_WIDTH,
                WORKBENCH_HEIGHT,
            );
            let mut fs = live;
            fs.mode = SavedWindowMode::Fullscreen;
            let resolved_fs = fs.resolve_for_open(WORKBENCH_WIDTH, WORKBENCH_HEIGHT, cx);

            let unplugged = SavedWindowPlacement {
                display_id: Some(0xDEAD_BEEF_CAFE_0001),
                mode: SavedWindowMode::Fullscreen,
                x: 4000.0,
                y: 2500.0,
                width: 1280.0,
                height: 800.0,
            };
            let resolved_unplugged =
                unplugged.resolve_for_open(WORKBENCH_WIDTH, WORKBENCH_HEIGHT, cx);
            (live, resolved_fs, resolved_unplugged)
        })?;
    ensure!(
        live_placement.width >= 320.0 && live_placement.height >= 240.0,
        "expected valid captured window placement, got {live_placement:?}"
    );
    ensure!(
        matches!(resolved_fullscreen.1, gpui::WindowBounds::Fullscreen(_)),
        "expected fullscreen mode to be preserved on resolve, got {:?}",
        resolved_fullscreen.1
    );
    ensure!(
        unplugged_resolved.0.is_none()
            && matches!(unplugged_resolved.1, gpui::WindowBounds::Fullscreen(_)),
        "expected unplugged monitor fallback to primary display keeping fullscreen, got {:?}",
        unplugged_resolved
    );

    // 2. Seed custom internal workbench state + two saved sessions (one interrupted mid-turn).
    let sess_a = SavedChatSession {
        version: 1,
        id: "sess-restore-a".into(),
        title: "Color pass".into(),
        title_is_custom: true,
        created_at_epoch_sec: 1_700_000_000,
        updated_at_epoch_sec: 1_700_000_100,
        agent_id: "mock-resume".into(),
        agent_display_name: "Mock Resume Agent".into(),
        acp_remote_session_id: Some("remote-a".into()),
        messages: vec![ChatMessage {
            id: 1,
            role: ChatMessageRole::User,
            header: String::new(),
            body: "Warm up highlights".into(),
            streaming: false,
            meta: ChatMessageMeta::User {
                agent_id: "mock-resume".into(),
            },
        }],
        change_cards: Vec::new(),
        in_flight_turn: None,
    };
    let interrupted_turn = PersistedInFlightTurn {
        full_prompt: "Tighten opening pacing and verify rhythm".into(),
        display_prompt: "Tighten opening pacing and verify rhythm".into(),
        injected_steers: vec!["Keep total intro under 3s".into()],
        queued_followups: vec![PersistedQueuedPrompt {
            full_prompt: "Then double-check loudness target".into(),
            display_prompt: "Then double-check loudness target".into(),
        }],
        pre_revision_id: None,
        started_at_epoch_sec: 1_700_000_200,
        auto_resume_count: 0,
    };
    let sess_b = SavedChatSession {
        version: 1,
        id: "sess-restore-b".into(),
        title: "Pacing polish".into(),
        title_is_custom: true,
        created_at_epoch_sec: 1_700_000_150,
        updated_at_epoch_sec: 1_700_000_250,
        agent_id: "mock-resume".into(),
        agent_display_name: "Mock Resume Agent".into(),
        acp_remote_session_id: Some("remote-b".into()),
        messages: vec![
            ChatMessage {
                id: 1,
                role: ChatMessageRole::User,
                header: String::new(),
                body: "Tighten opening pacing and verify rhythm".into(),
                streaming: false,
                meta: ChatMessageMeta::User {
                    agent_id: "mock-resume".into(),
                },
            },
            ChatMessage {
                id: 2,
                role: ChatMessageRole::Tool,
                header: String::new(),
                body: "Inspecting timeline".into(),
                streaming: false,
                meta: ChatMessageMeta::Tool {
                    tool_call_id: "tc-1".into(),
                    kind: Some("read".into()),
                    status: "completed".into(),
                    locations: vec![],
                    repeat_count: 1,
                },
            },
        ],
        change_cards: Vec::new(),
        in_flight_turn: Some(interrupted_turn.clone()),
    };
    save_project_session(&h.project_root, &sess_a)?;
    save_project_session(&h.project_root, &sess_b)?;

    cx.update_window(h.handle, |_, window, cx| {
        h.view.update(cx, |wb, cx| {
            wb.test_open_or_create_design_blueprint(window, cx);
            wb.playhead_sec = 3.25;
            wb.timeline_px_per_sec = 98.0;
            wb.selected_clip_id = Some("shot-a".into());
            wb.show_safe_zones = true;
            wb.shell.inspector_overlay_open = true;
            wb.timeline_ui.active_tab = BottomPanelTab::Transcript;
            wb.timeline_ui.snap_enabled = false;
            wb.timeline_ui.show_change_highlights = false;
            wb.acp_permission_mode = PermissionMode::ReadOnly;
            wb.chat_ui.open_tab_ids = vec!["sess-restore-a".into(), "sess-restore-b".into()];
            wb.chat_ui.active_session_id = "sess-restore-b".into();
            if let Some(ref composer) = wb.chat_ui.composer_state {
                composer.update(cx, |s, cx| {
                    s.set_value("下一次把尾声淡出延长到 1.5s", window, cx);
                });
            }
            wb.test_capture_and_save_workbench_state(cx);
        });
    })?;
    pump_frame(cx, h.handle)?;

    // Reset all live state to simulate a cold app relaunch, then restore from disk.
    cx.update_window(h.handle, |_, window, cx| {
        h.view.update(cx, |wb, cx| {
            wb.playhead_sec = 0.0;
            wb.timeline_px_per_sec = 56.0;
            wb.selected_clip_id = None;
            wb.show_safe_zones = false;
            wb.shell.inspector_overlay_open = false;
            wb.timeline_ui.active_tab = BottomPanelTab::Timeline;
            wb.timeline_ui.snap_enabled = true;
            wb.timeline_ui.show_change_highlights = true;
            wb.acp_permission_mode = PermissionMode::AutoApproveWorkspace;
            wb.drawers_ui.active_center_surface = CenterSurface::Composition;
            wb.chat.replace_messages(Vec::new());
            wb.chat_ui.clear_thread_ui();
            wb.chat_ui.loaded_project_root = None;
            wb.chat_ui.open_tab_ids.clear();
            if let Some(ref composer) = wb.chat_ui.composer_state {
                composer.update(cx, |s, cx| {
                    s.set_value(String::new(), window, cx);
                });
            }
            wb.test_restore_project_workbench_state(Some(window), cx);
            cx.notify();
        });
    })?;
    pump_frame(cx, h.handle)?;

    let restored_ok = cx.read_entity(&h.view, |wb, cx| {
        let draft = wb
            .chat_ui
            .composer_state
            .as_ref()
            .map(|s| s.read(cx).value().to_string())
            .unwrap_or_default();
        (wb.playhead_sec - 3.25).abs() < 0.01
            && (wb.timeline_px_per_sec - 98.0).abs() < 0.1
            && wb.selected_clip_id.as_deref() == Some("shot-a")
            && wb.show_safe_zones
            && wb.shell.inspector_overlay_open
            && wb.timeline_ui.active_tab == BottomPanelTab::Transcript
            && !wb.timeline_ui.snap_enabled
            && !wb.timeline_ui.show_change_highlights
            && wb.acp_permission_mode == PermissionMode::ReadOnly
            && wb.drawers_ui.active_center_surface
                == CenterSurface::DocumentEditor {
                    rel_path: "DESIGN.md".into(),
                }
            && wb.chat_ui.open_tab_ids
                == vec!["sess-restore-a".to_string(), "sess-restore-b".to_string()]
            && wb.chat_ui.active_session_id == "sess-restore-b"
            && draft == "下一次把尾声淡出延长到 1.5s"
            && wb.chat_ui.active_in_flight_turn == Some(interrupted_turn.clone())
    });
    ensure!(
        restored_ok,
        "expected restore_project_workbench_state to recover all playhead/zoom/surface/tabs/draft/interrupted-turn fields"
    );

    // 3. Verify infinite-loop guard when auto_resume_count >= 1.
    let guard_started = cx.update_entity(&h.view, |wb, cx| {
        if let Some(ref mut turn) = wb.chat_ui.active_in_flight_turn {
            turn.auto_resume_count = 1;
        }
        wb.test_maybe_auto_resume_interrupted_turn(cx)
    });
    pump_frame(cx, h.handle)?;
    let (guard_busy, guard_cleared) = cx.read_entity(&h.view, |wb, _| {
        (
            wb.acp_busy_for_test(),
            wb.chat_ui.active_in_flight_turn.is_none(),
        )
    });
    ensure!(
        !guard_started && !guard_busy && guard_cleared,
        "expected auto_resume_count >= 1 to stop automatic restart (started={guard_started}, busy={guard_busy}, cleared={guard_cleared})"
    );

    // 4. Verify real end-to-end automatic continuation + queued follow-up draining using a fast
    //    local mock ACP agent running under Viva's real macOS Seatbelt sandbox.
    let mock_script_path = h.project_root.join(".viva").join("mock_resume_agent.py");
    std::fs::create_dir_all(mock_script_path.parent().unwrap())?;
    std::fs::write(
        &mock_script_path,
        r#"import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "MockResume", "version": "1.0.0"},
                "agentCapabilities": {"loadSession": True},
            },
        }
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    elif method in ("session/load", "session/new"):
        sid = msg.get("params", {}).get("sessionId") or "remote-b"
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"sessionId": sid}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    elif method == "session/prompt":
        prompt_items = msg.get("params", {}).get("prompt") or []
        text = " ".join(p.get("text", "") for p in prompt_items if isinstance(p, dict))
        reply = (
            "Auto-resumed and completed."
            if "[Viva Auto-Resume]" in text
            else "Follow-up completed."
        )
        note = {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": msg.get("params", {}).get("sessionId", "remote-b"),
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": reply},
                },
            },
        }
        sys.stdout.write(json.dumps(note) + "\n")
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn"}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
"#,
    )?;

    let auto_resumed = cx.update_entity(&h.view, |wb, cx| {
        wb.acp_permission_mode = PermissionMode::AutoApproveWorkspace;
        wb.acp_agents = vec![AcpAgentDescriptor {
            id: "mock-resume".into(),
            display_name: "Mock Resume Agent".into(),
            binary_path: PathBuf::from("/usr/bin/python3"),
            acp_args: vec!["-u".into(), mock_script_path.display().to_string()],
            env: Default::default(),
            is_custom: true,
        }];
        wb.selected_acp_idx = 0;
        wb.chat_ui.active_in_flight_turn = Some(interrupted_turn);
        wb.test_maybe_auto_resume_interrupted_turn(cx)
    });
    ensure!(
        auto_resumed,
        "expected maybe_auto_resume_interrupted_turn to dispatch continuation turn"
    );

    // Wait up to 8 seconds for the resumed turn + queued follow-up to complete cleanly.
    let wait_start = Instant::now();
    while wait_start.elapsed().as_secs() < 8 {
        pump_frame(cx, h.handle)?;
        let (busy, q_len) = cx.read_entity(&h.view, |wb, _| {
            (wb.acp_busy_for_test(), wb.chat_ui.queued_prompts.len())
        });
        if !busy && q_len == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(30));
    }

    let (still_busy, user_msgs, assistant_bodies) = cx.read_entity(&h.view, |wb, _| {
        let users: Vec<String> = wb
            .chat
            .messages
            .iter()
            .filter(|m| m.role == ChatMessageRole::User)
            .map(|m| m.body.clone())
            .collect();
        let assistants: Vec<String> = wb
            .chat
            .messages
            .iter()
            .filter(|m| m.role == ChatMessageRole::Assistant)
            .map(|m| m.body.clone())
            .collect();
        (wb.acp_busy_for_test(), users, assistants)
    });
    ensure!(
        !still_busy,
        "expected auto-resumed mock ACP turn + follow-up to finish within timeout"
    );
    ensure!(
        user_msgs.len() == 2
            && user_msgs[0].contains("Tighten opening pacing")
            && user_msgs[1].contains("double-check loudness target"),
        "expected original user prompt not duplicated plus queued follow-up dispatched, got {user_msgs:?}"
    );
    ensure!(
        assistant_bodies
            .iter()
            .any(|b| b.contains("Auto-resumed and completed."))
            && assistant_bodies
                .iter()
                .any(|b| b.contains("Follow-up completed.")),
        "expected both auto-resumed reply and queued follow-up reply, got {assistant_bodies:?}"
    );

    let reloaded_sessions = load_project_sessions(&h.project_root);
    let saved_b = reloaded_sessions
        .iter()
        .find(|s| s.id == "sess-restore-b")
        .context("missing persisted sess-restore-b")?;
    ensure!(
        saved_b.in_flight_turn.is_none(),
        "expected completed auto-resumed session to clear in_flight_turn on disk, got {:?}",
        saved_b.in_flight_turn
    );

    Ok(())
}

/// Scenario 16: Selectable/quotable chat context (`SelectableRichText` + `ContextChipKind::Quote` +
/// transcript copy), modern multi-session parallel background execution tabs (`DetachedSessionSlot`
/// parking/unparking + reorder/cycle/bulk-close), and zero-default-workspace isolated allocation &
/// legacy Singee migration.
fn e2e_16_chat_quote_chips_parallel_background_tabs_and_isolated_workspaces(
    cx: &mut VisualTestAppContext,
    h: &E2eHarness,
) -> Result<()> {
    focus_workbench_root(cx, h.handle, &h.view)?;

    // 1. Render rich markdown + code block via SelectableRichText, verify copy + quote chip + transcript copy.
    let tab1_id = cx.update_window(h.handle, |_, win, cx| {
        h.view.update(cx, |wb, cx| {
            wb.shell.layout.right_dock_open = true;
            wb.shell.layout.right_dock_tab = viva_app::ui::shell::RightDockTab::Assistant;
            wb.chat.replace_messages(Vec::new());
            wb.chat_ui.clear_thread_ui();
            wb.chat.push_user("fx", "Review Singee opening piano prelude");
            wb.chat.begin_assistant_stream("fx CLI");
            wb.chat.apply_stream_event(AcpStreamEvent::TextDelta(
                "### Pacing Notes\n\nKeep the **1.3s piano prelude** intact around 00:02.\n\n```rust\nlet prelude_sec = 1.3;\n```"
                    .into(),
            ));
            wb.chat.finish_assistant_turn(&AcpTurnResult {
                agent_name: "fx CLI".into(),
                agent_version: "0.0.21".into(),
                session_id: "sess-quote-1".into(),
                turn_index: 1,
                reply_text: String::new(),
                stop_reason: "end_turn".into(),
                tool_calls: Vec::new(),
                permission_decisions: Vec::new(),
                cancelled: false,
                unconsumed_steers: Vec::new(),
            });
            wb.copy_chat_text_to_clipboard("Singee intro hook", cx);
            wb.quote_text_into_composer(
                "Keep the 1.3s piano prelude intact",
                Some("fx CLI"),
                Some(win),
                cx,
            );
            wb.chat_ui.active_session_id.clone()
        })
    })?;
    pump_frame(cx, h.handle)?;

    let (copied_clip, chips_after_quote) = cx.update(|cx| {
        let clip_text = cx
            .read_from_clipboard()
            .and_then(|item| item.text())
            .unwrap_or_default();
        let chips = h.view.read(cx).chat_ui.attached_chips.clone();
        (clip_text, chips)
    });
    ensure!(
        copied_clip == "Singee intro hook",
        "expected clipboard to contain copied chat text, got {copied_clip:?}"
    );
    ensure!(
        chips_after_quote
            .iter()
            .any(|c| c.kind == ContextChipKind::Quote),
        "expected ContextChipKind::Quote to attach into composer, got {chips_after_quote:?}"
    );
    let composed = compose_prompt_with_context("Tighten transition", &chips_after_quote);
    ensure!(
        composed.contains("<quoted_context source=\"fx CLI\">")
            && composed.contains("Keep the 1.3s piano prelude intact")
            && composed.ends_with("\nTighten transition"),
        "unexpected composed prompt with quote chip:\n{composed}"
    );

    cx.update_entity(&h.view, |wb, cx| {
        wb.copy_session_transcript(&tab1_id, cx);
    });
    let transcript = cx.update(|cx| {
        cx.read_from_clipboard()
            .and_then(|item| item.text())
            .unwrap_or_default()
    });
    ensure!(
        transcript.contains("Review Singee opening piano prelude")
            && transcript.contains("Keep the **1.3s piano prelude** intact"),
        "expected Markdown transcript on clipboard, got:\n{transcript}"
    );

    // 2. Parallel background session execution: mark Tab 1 busy, click `+` -> Tab 1 parks instead of cancelling!
    let tab2_id = cx.update_window(h.handle, |_, win, cx| {
        h.view.update(cx, |wb, cx| {
            wb.test_set_acp_busy(true);
            wb.start_new_chat_session(Some(win), cx);
            wb.chat_ui.active_session_id.clone()
        })
    })?;
    pump_frame(cx, h.handle)?;

    let (tab2_busy, tab1_still_busy_in_bg, tab1_parked, open_count_2) =
        cx.read_entity(&h.view, |wb, _| {
            (
                wb.acp_busy_for_test(),
                wb.chat_ui.is_session_busy(&tab1_id, wb.acp_busy_for_test()),
                wb.chat_ui.detached_sessions.contains_key(&tab1_id),
                wb.chat_ui.open_tab_ids.len(),
            )
        });
    ensure!(
        !tab2_busy && tab1_still_busy_in_bg && tab1_parked && open_count_2 == 2,
        "expected Tab 1 parked running in background while Tab 2 starts idle (tab2_busy={tab2_busy}, tab1_bg={tab1_still_busy_in_bg}, parked={tab1_parked}, tabs={open_count_2})"
    );

    // Switch back to Tab 1 -> unparks live busy state + messages seamlessly.
    cx.update_entity(&h.view, |wb, cx| {
        wb.switch_to_chat_tab(&tab1_id, cx);
    });
    pump_frame(cx, h.handle)?;
    let (tab1_active_again, tab1_busy_restored, tab1_msg_count) =
        cx.read_entity(&h.view, |wb, _| {
            (
                wb.chat_ui.active_session_id == tab1_id,
                wb.acp_busy_for_test(),
                wb.chat.messages.len(),
            )
        });
    ensure!(
        tab1_active_again && tab1_busy_restored && tab1_msg_count >= 2,
        "expected switching back to Tab 1 to restore live busy state & messages (active={tab1_active_again}, busy={tab1_busy_restored}, msgs={tab1_msg_count})"
    );

    // Tab reorder, cycle (NextChatTab / PrevChatTab), and close-other-tabs.
    cx.update_entity(&h.view, |wb, cx| {
        wb.test_set_acp_busy(false);
        wb.reorder_chat_session_tab(&tab2_id, &tab1_id, cx);
    });
    pump_frame(cx, h.handle)?;
    let reordered = cx.read_entity(&h.view, |wb, _| wb.chat_ui.open_tab_ids.clone());
    ensure!(
        reordered == vec![tab2_id.clone(), tab1_id.clone()],
        "expected reorder_chat_session_tab to place tab2 before tab1, got {reordered:?}"
    );

    cx.update_entity(&h.view, |wb, cx| {
        wb.cycle_open_chat_tab(1, cx);
    });
    pump_frame(cx, h.handle)?;
    let cycled_active = cx.read_entity(&h.view, |wb, _| wb.chat_ui.active_session_id.clone());
    ensure!(
        cycled_active == tab2_id,
        "expected cycle_open_chat_tab(+1) to wrap back to tab2, got {cycled_active}"
    );

    cx.update_entity(&h.view, |wb, cx| {
        wb.close_other_chat_tabs(&tab2_id, cx);
    });
    pump_frame(cx, h.handle)?;
    let remaining_tabs = cx.read_entity(&h.view, |wb, _| wb.chat_ui.open_tab_ids.clone());
    ensure!(
        remaining_tabs == vec![tab2_id],
        "expected close_other_chat_tabs to leave only tab2, got {remaining_tabs:?}"
    );

    // 3. Isolated per-project workspace allocation & legacy Singee migration end-to-end.
    let ws_sandbox = h.project_root.join("_e2e_ws_isolation");
    let projects_base = ws_sandbox.join("VivaProjects");
    let legacy_ws = ws_sandbox.join("Application Support/Viva/workspace");

    let alloc_a = allocate_isolated_project_dir(&projects_base);
    let alloc_b = allocate_isolated_project_dir(&projects_base);
    ensure!(
        alloc_a != alloc_b
            && alloc_a.is_dir()
            && alloc_b.is_dir()
            && is_auto_allocated_project_dir(&alloc_a)
            && !is_scratch_or_demo_project_dir(&alloc_a),
        "expected unique auto-allocated project directories"
    );

    std::fs::create_dir_all(legacy_ws.join("source"))?;
    std::fs::create_dir_all(legacy_ws.join("outputs/exports"))?;
    std::fs::create_dir_all(legacy_ws.join(".viva/sessions"))?;
    std::fs::create_dir_all(legacy_ws.join(".viva/scratch"))?;
    std::fs::write(
        legacy_ws.join("source/flova.html"),
        "<!DOCTYPE html><html><head><title>Singee — 录歌，本该如此纯粹</title></head></html>",
    )?;
    std::fs::write(legacy_ws.join("DESIGN.md"), "# Singee Design\n")?;
    std::fs::write(legacy_ws.join("outputs/exports/singee.mp4"), b"mp4-data")?;
    std::fs::write(legacy_ws.join(".viva/sessions/s1.json"), r#"{"id":"s1"}"#)?;
    std::fs::write(legacy_ws.join(".viva/scratch/tmp.pcm"), b"junk")?;
    std::fs::write(legacy_ws.join(".viva/preview-mix-0.wav"), b"wav")?;

    let mut layout = ShellLayoutState::default();
    let migrated = migrate_legacy_default_workspace(&legacy_ws, &projects_base, &mut layout)
        .context("expected legacy Singee workspace migration to succeed")?;
    ensure!(
        migrated == projects_base.join("singee-showcase")
            && !legacy_ws.exists()
            && migrated.join("DESIGN.md").is_file()
            && migrated.join("outputs/exports/singee.mp4").is_file()
            && migrated.join(".viva/sessions/s1.json").is_file()
            && !migrated.join(".viva/scratch").exists()
            && !migrated.join(".viva/preview-mix-0.wav").exists()
            && layout.last_project_dir.as_ref() == Some(&migrated)
            && project_display_label_for_dir(&migrated)
                == "Singee — 录歌，本该如此纯粹 (singee-showcase)",
        "migrated workspace assertions failed for {}",
        migrated.display()
    );
    let _ = std::fs::remove_dir_all(&ws_sandbox);

    Ok(())
}

type ScenarioFn = fn(&mut VisualTestAppContext, &E2eHarness) -> Result<()>;

const E2E_SCENARIOS: &[(&str, ScenarioFn)] = &[
    (
        "e2e_01_three_column_drawers_source_monitor_io_insert_and_markdown_save",
        e2e_01_three_column_drawers_source_monitor_io_insert_and_markdown_save,
    ),
    (
        "e2e_02_canvas_pointer_hit_test_drag_move_corner_scale_and_undo",
        e2e_02_canvas_pointer_hit_test_drag_move_corner_scale_and_undo,
    ),
    (
        "e2e_03_point_to_fix_alt_drag_burns_png_and_attaches_region_chip",
        e2e_03_point_to_fix_alt_drag_burns_png_and_attaches_region_chip,
    ),
    (
        "e2e_04_hold_v_compare_keydown_readonly_swap_and_keyup_restore",
        e2e_04_hold_v_compare_keydown_readonly_swap_and_keyup_restore,
    ),
    (
        "e2e_05_two_stage_clip_hud_slide_over_inspector_and_escape_stack",
        e2e_05_two_stage_clip_hud_slide_over_inspector_and_escape_stack,
    ),
    (
        "e2e_06_timeline_blade_b_split_magnetic_snap_shift_bypass_and_cross_track_drag",
        e2e_06_timeline_blade_b_split_magnetic_snap_shift_bypass_and_cross_track_drag,
    ),
    (
        "e2e_07_timeline_right_click_context_menu_and_cmd_scroll_anchored_zoom",
        e2e_07_timeline_right_click_context_menu_and_cmd_scroll_anchored_zoom,
    ),
    (
        "e2e_08_agent_multi_session_tabs_readonly_quick_chat_and_focus_hotkey_shield",
        e2e_08_agent_multi_session_tabs_readonly_quick_chat_and_focus_hotkey_shield,
    ),
    (
        "e2e_09_v050_export_modal_inline_project_rename_and_jkl_shuttle",
        e2e_09_v050_export_modal_inline_project_rename_and_jkl_shuttle,
    ),
    (
        "e2e_10_v051_agent_harness_gfm_retina_preview_and_diagnostics",
        e2e_10_v051_agent_harness_gfm_retina_preview_and_diagnostics,
    ),
    (
        "e2e_11_settings_modal_theme_locale_and_creator_palette",
        e2e_11_settings_modal_theme_locale_and_creator_palette,
    ),
    (
        "e2e_12_agent_sticky_bottom_scroll_and_collapsed_activity_group",
        e2e_12_agent_sticky_bottom_scroll_and_collapsed_activity_group,
    ),
    (
        "e2e_13_mid_turn_steer_queue_and_acp_model_selector",
        e2e_13_mid_turn_steer_queue_and_acp_model_selector,
    ),
    (
        "e2e_14_design_blueprint_bidirectional_live_sync",
        e2e_14_design_blueprint_bidirectional_live_sync,
    ),
    (
        "e2e_15_window_placement_workbench_restore_and_interrupted_turn_resume",
        e2e_15_window_placement_workbench_restore_and_interrupted_turn_resume,
    ),
    (
        "e2e_16_chat_quote_chips_parallel_background_tabs_and_isolated_workspaces",
        e2e_16_chat_quote_chips_parallel_background_tabs_and_isolated_workspaces,
    ),
];

fn main() -> ExitCode {
    if !has_usable_display() {
        println!("SKIP: workbench_e2e (no macOS display available or VIVA_SKIP_SNAPSHOTS set)");
        return ExitCode::SUCCESS;
    }

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_root =
        std::env::temp_dir().join(format!("viva-workbench-e2e-{}-{nanos}", std::process::id()));
    let _cleanup_guard = TempDirGuard(temp_root.clone());
    if let Err(err) = std::fs::create_dir_all(&temp_root) {
        eprintln!(
            "ERROR: failed to create temp dir {}: {err}",
            temp_root.display()
        );
        return ExitCode::FAILURE;
    }

    let isolated_layout_path = temp_root.join("shell_layout.json");
    // SAFETY: invoked at single-threaded startup before initializing GPUI platform workers.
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
            println!("SKIP: workbench_e2e (GPUI platform failed to initialize in CI)");
            return ExitCode::SUCCESS;
        }
    };

    cx.update(|cx| {
        gpui_component::init(cx);
        VivaTheme::init(cx);
        VivaTheme::set_accent_override(Some(fallback_accent()), cx);
        VivaTheme::set_reduce_motion_override(Some(true), cx);
        cx.bind_keys(build_macos_keybindings());
    });

    let suite_start = Instant::now();
    let mut failures = Vec::new();

    for &(name, scenario_fn) in E2E_SCENARIOS {
        let t0 = Instant::now();
        let harness = match open_workbench_window(&mut cx, &temp_root, name) {
            Ok(h) => h,
            Err(err) => {
                eprintln!("SKIP/ERROR opening offscreen window for {name}: {err:#}");
                if std::env::var_os("CI").is_some() {
                    println!(
                        "SKIP: workbench_e2e (offscreen Metal capture unavailable in headless CI)"
                    );
                    return ExitCode::SUCCESS;
                }
                failures.push(format!("{name}: window open failed: {err:#}"));
                continue;
            }
        };

        let result = scenario_fn(&mut cx, &harness);
        close_workbench_window(&mut cx, harness.handle);
        let elapsed_ms = t0.elapsed().as_millis();

        match result {
            Ok(()) => {
                println!("PASS: {name} ({elapsed_ms} ms)");
            }
            Err(err) => {
                eprintln!("FAIL: {name} ({elapsed_ms} ms): {err:#}");
                failures.push(format!("{name}: {err:#}"));
            }
        }
    }

    let total_ms = suite_start.elapsed().as_millis();
    if failures.is_empty() {
        println!(
            "workbench_e2e: all {}/{} real-window GPUI E2E scenarios passed ({total_ms} ms).",
            E2E_SCENARIOS.len(),
            E2E_SCENARIOS.len()
        );
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "workbench_e2e: {}/{} scenarios failed ({total_ms} ms).",
            failures.len(),
            E2E_SCENARIOS.len()
        );
        ExitCode::FAILURE
    }
}
