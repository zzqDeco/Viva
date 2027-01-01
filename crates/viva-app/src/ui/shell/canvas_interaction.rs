//! Interactive Video Canvas state, pure headless geometry / transform / annotation math,
//! Point-to-Fix spatial markup, and read-only `Hold V` before/after revision comparison.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use gpui::{
    AppContext as _, Bounds, Context, Entity, FocusHandle, Focusable, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, Pixels, RenderImage, Subscription, Window,
};
use gpui_component::input::{InputEvent, InputState};
use parking_lot::Mutex;
use rust_i18n::t;
use viva_effects::RgbaFrame;
use viva_render::{CompositorOptions, is_caption_clip, is_caption_track, save_frame_png};
use viva_timeline::{
    Clip, ClipKind, ProjectWorkspace, TimelineDocument, parse_clip_overrides, set_clip_overrides,
};

use crate::workbench::{VivaWorkbench, preview_dimensions_for_doc, rgba_frame_into_gpui_image};

/// Minimum marquee selection edge length (in logical stage pixels) required to trigger Point-to-Fix.
const PTF_MIN_MARQUEE_PX: f32 = 10.0;
/// Minimum pointer drag movement (in logical pixels) before treating a click as a move/scale drag.
const CANVAS_DRAG_THRESHOLD_PX: f32 = 3.0;
/// Edge margin when clamping the floating Point-to-Fix prompt card inside `#preview-stage`.
const FLOATING_CARD_MARGIN_PX: f32 = 10.0;

/// Active interaction tool on the Composition Video Canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CanvasToolMode {
    /// Standard direct manipulation: select, drag-move, corner-scale visual layers.
    #[default]
    Pointer,
    /// Spatial box annotation mode: drag any region to capture & prompt the Agent (`⌥ + drag`).
    PointToFix,
}

impl CanvasToolMode {
    pub const fn as_index(self) -> usize {
        match self {
            Self::Pointer => 0,
            Self::PointToFix => 1,
        }
    }

    pub const fn from_index(idx: usize) -> Self {
        match idx {
            1 => Self::PointToFix,
            _ => Self::Pointer,
        }
    }
}

/// Draggable corner handle identifier for uniform layer scaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleCorner {
    Nw,
    Ne,
    Sw,
    Se,
}

/// Active popover anchored above the Stage 1 Quick Property HUD strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudPopover {
    EffectPicker,
    SmartActions,
    InlineTextEdit,
}

/// Active pointer gesture in progress on the interactive canvas.
#[derive(Debug, Clone)]
pub enum CanvasDragState {
    MoveLayer {
        clip_id: String,
        start_mouse_x: f32,
        start_mouse_y: f32,
        orig_x_px: f64,
        orig_y_px: f64,
        orig_scale_x: f64,
        orig_scale_y: f64,
        moved: bool,
    },
    ScaleCorner {
        clip_id: String,
        #[allow(dead_code)]
        corner: ScaleCorner,
        orig_x_px: f64,
        orig_y_px: f64,
        orig_scale_x: f64,
        orig_scale_y: f64,
        center_stage_x: f32,
        center_stage_y: f32,
        start_dist: f32,
        start_mouse_x: f32,
        start_mouse_y: f32,
        moved: bool,
    },
    PointToFixMarquee {
        start_norm_x: f32,
        start_norm_y: f32,
        cur_norm_x: f32,
        cur_norm_y: f32,
    },
}

/// Anchored inline prompt card opened after drawing a `Point-to-Fix` selection box.
#[derive(Debug, Clone, PartialEq)]
pub struct PointToFixPendingCard {
    pub image_path: PathBuf,
    pub time_sec: f64,
    pub rect_norm: [f32; 4],
    pub hit_clip_id: Option<String>,
}

/// Exact `ObjectFit::Contain` rendered video rectangle in stage-local coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FittedVideoRect {
    pub left: f32,
    pub top: f32,
    pub width: f32,
    pub height: f32,
}

impl FittedVideoRect {
    pub fn contains(&self, local_x: f32, local_y: f32) -> bool {
        self.width > 0.0
            && self.height > 0.0
            && local_x >= self.left
            && local_x <= self.left + self.width
            && local_y >= self.top
            && local_y <= self.top + self.height
    }

    pub fn to_norm(&self, local_x: f32, local_y: f32) -> (f32, f32) {
        if self.width <= 0.0 || self.height <= 0.0 {
            return (0.0, 0.0);
        }
        let nx = ((local_x - self.left) / self.width).clamp(0.0, 1.0);
        let ny = ((local_y - self.top) / self.height).clamp(0.0, 1.0);
        (nx, ny)
    }
}

/// Runtime state for the dual-mode interactive video canvas, Quick HUD popovers, and Hold-V compare.
pub struct CanvasInteractionState {
    pub tool_mode: CanvasToolMode,
    /// Prepainted window-space bounds of `#preview-stage-viewport` (inner frame container).
    pub stage_bounds: Arc<Mutex<Option<Bounds<Pixels>>>>,
    pub drag: Option<CanvasDragState>,
    pub ptf_card: Option<PointToFixPendingCard>,
    pub ptf_prompt_input: Option<Entity<InputState>>,
    pub ptf_prompt_sub: Option<Subscription>,
    pub ptf_prompt_focus: Option<FocusHandle>,
    pub hud_popover: Option<HudPopover>,
    pub quick_hud_text_input: Option<Entity<InputState>>,
    pub quick_hud_text_sub: Option<Subscription>,
    pub quick_hud_text_focus: Option<FocusHandle>,
    pub quick_hud_text_clip_id: Option<String>,
    pub compare_before_active: bool,
    pub compare_before_image: Option<Arc<RenderImage>>,
    pub compare_before_rev_label: Option<String>,
}

impl Default for CanvasInteractionState {
    fn default() -> Self {
        Self {
            tool_mode: CanvasToolMode::Pointer,
            stage_bounds: Arc::new(Mutex::new(None)),
            drag: None,
            ptf_card: None,
            ptf_prompt_input: None,
            ptf_prompt_sub: None,
            ptf_prompt_focus: None,
            hud_popover: None,
            quick_hud_text_input: None,
            quick_hud_text_sub: None,
            quick_hud_text_focus: None,
            quick_hud_text_clip_id: None,
            compare_before_active: false,
            compare_before_image: None,
            compare_before_rev_label: None,
        }
    }
}

impl CanvasInteractionState {
    /// Clears transient canvas gestures, popovers, Point-to-Fix cards, and compare preview state.
    pub fn reset_transient(&mut self) {
        self.drag = None;
        self.ptf_card = None;
        self.hud_popover = None;
        self.quick_hud_text_clip_id = None;
        self.compare_before_active = false;
        self.compare_before_image = None;
        self.compare_before_rev_label = None;
    }

    /// Returns the normalized marquee rectangle `[x, y, w, h]` while dragging in Point-to-Fix mode.
    pub fn active_marquee_norm(&self) -> Option<[f32; 4]> {
        if let Some(CanvasDragState::PointToFixMarquee {
            start_norm_x,
            start_norm_y,
            cur_norm_x,
            cur_norm_y,
        }) = self.drag
        {
            let x0 = start_norm_x.min(cur_norm_x).clamp(0.0, 1.0);
            let y0 = start_norm_y.min(cur_norm_y).clamp(0.0, 1.0);
            let x1 = start_norm_x.max(cur_norm_x).clamp(0.0, 1.0);
            let y1 = start_norm_y.max(cur_norm_y).clamp(0.0, 1.0);
            Some([x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)])
        } else {
            None
        }
    }
}

// ===========================================================================
// Pure Headless Geometry, Hit-Test, Override & Compare Helpers
// ===========================================================================

/// Computes exact `ObjectFit::Contain` placement of a `doc_w × doc_h` frame inside a
/// `stage_w × stage_h` container, matching GPUI's `img(...).size_full().object_fit(Contain)`.
pub fn compute_fitted_video_rect(
    stage_w: f32,
    stage_h: f32,
    doc_w: u32,
    doc_h: u32,
) -> FittedVideoRect {
    let sw = if stage_w.is_finite() {
        stage_w.max(0.0)
    } else {
        0.0
    };
    let sh = if stage_h.is_finite() {
        stage_h.max(0.0)
    } else {
        0.0
    };
    if sw <= 0.0 || sh <= 0.0 || doc_w == 0 || doc_h == 0 {
        return FittedVideoRect {
            left: 0.0,
            top: 0.0,
            width: sw,
            height: sh,
        };
    }

    let doc_aspect = doc_w as f32 / doc_h as f32;
    let stage_aspect = sw / sh;
    if doc_aspect >= stage_aspect {
        let width = sw;
        let height = (sw / doc_aspect).min(sh);
        FittedVideoRect {
            left: 0.0,
            top: (sh - height) * 0.5,
            width,
            height,
        }
    } else {
        let height = sh;
        let width = (sh * doc_aspect).min(sw);
        FittedVideoRect {
            left: (sw - width) * 0.5,
            top: 0.0,
            width,
            height,
        }
    }
}

fn is_caption_like_clip(doc: &TimelineDocument, clip: &Clip) -> bool {
    let on_caption_track = doc
        .tracks
        .iter()
        .find(|tr| tr.clips.iter().any(|c| c.id == clip.id))
        .is_some_and(is_caption_track);
    is_caption_clip(clip, on_caption_track)
}

/// Computes normalized `[x, y, w, h]` inside the composition frame for `clip`, taking ADR-042
/// `CanvasOverrideSet` (`x`, `y`, `width`, `height`, `scaleX`, `scaleY`) into account in exact
/// lockstep with `RouteCCompositor::apply_canvas_overrides_to_layer`.
pub fn clip_canvas_rect_norm(doc: &TimelineDocument, clip: &Clip) -> [f32; 4] {
    let doc_w = doc.width.max(1) as f64;
    let doc_h = doc.height.max(1) as f64;

    let [base_x, base_y, base_w, base_h] = match &clip.kind {
        ClipKind::Component { .. } => {
            if is_caption_like_clip(doc, clip) {
                [0.12_f64, 0.74_f64, 0.76_f64, 0.16_f64]
            } else {
                [0.15_f64, 0.25_f64, 0.70_f64, 0.28_f64]
            }
        }
        ClipKind::Video { .. } | ClipKind::Image { .. } | ClipKind::Audio { .. } => {
            [0.0_f64, 0.0_f64, 1.0_f64, 1.0_f64]
        }
    };

    let ov = parse_clip_overrides(clip)
        .ok()
        .flatten()
        .unwrap_or_default();
    let sx = ov
        .scale_x
        .filter(|v| v.is_finite() && v.abs() >= 1e-4)
        .map(f64::abs)
        .unwrap_or(1.0)
        .clamp(0.05, 4.0);
    let sy = ov
        .scale_y
        .filter(|v| v.is_finite() && v.abs() >= 1e-4)
        .map(f64::abs)
        .unwrap_or(1.0)
        .clamp(0.05, 4.0);

    // Match compositor box center & dimensions when width/height overrides exist.
    let box_w_norm = ov
        .width
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|w| (w / doc_w).clamp(0.02, 4.0))
        .unwrap_or(1.0);
    let box_h_norm = ov
        .height
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|h| (h / doc_h).clamp(0.02, 4.0))
        .unwrap_or(1.0);

    let box_left_norm = match ov.x.filter(|v| v.is_finite()) {
        Some(xv) => xv / doc_w,
        None => (1.0 - box_w_norm) * 0.5,
    };
    let box_top_norm = match ov.y.filter(|v| v.is_finite()) {
        Some(yv) => yv / doc_h,
        None => (1.0 - box_h_norm) * 0.5,
    };
    let box_cx = box_left_norm + box_w_norm * 0.5;
    let box_cy = box_top_norm + box_h_norm * 0.5;

    let base_cx = base_x + base_w * 0.5;
    let base_cy = base_y + base_h * 0.5;
    let out_w = (base_w * box_w_norm * sx).max(0.02);
    let out_h = (base_h * box_h_norm * sy).max(0.02);
    let out_cx = box_cx + (base_cx - 0.5) * box_w_norm * sx;
    let out_cy = box_cy + (base_cy - 0.5) * box_h_norm * sy;

    [
        (out_cx - out_w * 0.5) as f32,
        (out_cy - out_h * 0.5) as f32,
        out_w as f32,
        out_h as f32,
    ]
}

fn visual_layer_priority(kind: &ClipKind) -> u8 {
    match kind {
        ClipKind::Component { .. } => 0,
        ClipKind::Image { .. } => 1,
        ClipKind::Video { .. } => 2,
        ClipKind::Audio { .. } => 3,
    }
}

/// Scans non-hidden visual tracks top-to-bottom at `playhead_sec` (`Component` overlays first,
/// then `Image`, then `Video`, preserving Protocol v2 top-to-bottom track order within each tier)
/// and returns the topmost clip ID whose normalized rect contains `(norm_x, norm_y)`.
pub fn hit_test_visual_layers(
    doc: &TimelineDocument,
    playhead_sec: f64,
    norm_x: f32,
    norm_y: f32,
) -> Option<String> {
    if !norm_x.is_finite() || !norm_y.is_finite() {
        return None;
    }

    let mut candidates: Vec<(u8, usize, usize, &Clip)> = Vec::new();
    for (track_idx, track) in doc.tracks.iter().enumerate() {
        if track.hidden {
            continue;
        }
        for (clip_idx, clip) in track.clips.iter().enumerate() {
            if clip.disabled
                || matches!(clip.kind, ClipKind::Audio { .. })
                || playhead_sec < clip.start
                || playhead_sec >= clip.end()
            {
                continue;
            }
            candidates.push((visual_layer_priority(&clip.kind), track_idx, clip_idx, clip));
        }
    }

    // Lower priority tier wins (`Component` < `Image` < `Video`), then higher track (`track_idx`
    // ascending since `doc.tracks[0]` is painted last/topmost), then later clip index.
    candidates.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| b.2.cmp(&a.2))
    });

    for (_, _, _, clip) in candidates {
        let [rx, ry, rw, rh] = clip_canvas_rect_norm(doc, clip);
        if norm_x >= rx && norm_x <= rx + rw && norm_y >= ry && norm_y <= ry + rh {
            return Some(clip.id.clone());
        }
    }
    None
}

/// Updates `clip.style` with valid ADR-042 `CanvasOverrideSet` JSON for translation and scaling
/// while preserving any existing `rotation`, `opacity`, `crop`, `fit_mode`, `width`, `height`,
/// and non-override CSS properties.
pub fn apply_clip_canvas_transform(
    clip: &mut Clip,
    doc_w: u32,
    doc_h: u32,
    new_x_px: f64,
    new_y_px: f64,
    new_scale_x: f64,
    new_scale_y: f64,
) {
    let max_x = (doc_w.max(1) as f64) * 2.0;
    let max_y = (doc_h.max(1) as f64) * 2.0;

    let mut overrides = parse_clip_overrides(clip)
        .ok()
        .flatten()
        .unwrap_or_default();
    if new_x_px.is_finite() {
        overrides.x = Some(new_x_px.clamp(-max_x, max_x).round());
    }
    if new_y_px.is_finite() {
        overrides.y = Some(new_y_px.clamp(-max_y, max_y).round());
    }
    if new_scale_x.is_finite() {
        overrides.scale_x = Some((new_scale_x.clamp(0.1, 4.0) * 100.0).round() / 100.0);
    }
    if new_scale_y.is_finite() {
        overrides.scale_y = Some((new_scale_y.clamp(0.1, 4.0) * 100.0).round() / 100.0);
    }
    let _ = set_clip_overrides(clip, &overrides);
}

/// Burns a crisp 3px high-contrast highlight rectangle (with a subtle 1px dark outer halo) onto
/// `frame` at normalized `rect_norm = [x, y, w, h]` before saving a Point-to-Fix annotation PNG.
pub fn burn_point_to_fix_rect(frame: &mut RgbaFrame, rect_norm: [f32; 4]) {
    if frame.width < 4 || frame.height < 4 {
        return;
    }
    let w = frame.width as i32;
    let h = frame.height as i32;

    let nx0 = rect_norm[0].clamp(0.0, 1.0);
    let ny0 = rect_norm[1].clamp(0.0, 1.0);
    let nx1 = (rect_norm[0] + rect_norm[2].max(0.0)).clamp(nx0, 1.0);
    let ny1 = (rect_norm[1] + rect_norm[3].max(0.0)).clamp(ny0, 1.0);

    let x0 = ((nx0 * (w - 1) as f32).round() as i32).clamp(0, w - 1);
    let y0 = ((ny0 * (h - 1) as f32).round() as i32).clamp(0, h - 1);
    let x1 = ((nx1 * (w - 1) as f32).round() as i32).clamp(x0, w - 1);
    let y1 = ((ny1 * (h - 1) as f32).round() as i32).clamp(y0, h - 1);

    let set_safe = |f: &mut RgbaFrame, x: i32, y: i32, rgba: [u8; 4]| {
        if x >= 0 && y >= 0 && x < f.width as i32 && y < f.height as i32 {
            f.set_pixel(x as u32, y as u32, rgba);
        }
    };

    // 1. Subtle 1px dark outer halo directly outside the rectangle for contrast on bright scenes
    let halo = [12_u8, 14, 20, 240];
    let hx0 = x0 - 1;
    let hx1 = x1 + 1;
    let hy0 = y0 - 1;
    let hy1 = y1 + 1;
    for x in hx0..=hx1 {
        set_safe(frame, x, hy0, halo);
        set_safe(frame, x, hy1, halo);
    }
    for y in hy0..=hy1 {
        set_safe(frame, hx0, y, halo);
        set_safe(frame, hx1, y, halo);
    }

    // 2. Crisp 3px bright highlight border inside/along the rectangle edge
    let highlight = [255_u8, 72, 66, 255];
    for t in 0..3 {
        let ix0 = (x0 + t).min(x1);
        let ix1 = (x1 - t).max(x0);
        let iy0 = (y0 + t).min(y1);
        let iy1 = (y1 - t).max(y0);
        for x in ix0..=ix1 {
            set_safe(frame, x, iy0, highlight);
            set_safe(frame, x, iy1, highlight);
        }
        for y in iy0..=iy1 {
            set_safe(frame, ix0, y, highlight);
            set_safe(frame, ix1, y, highlight);
        }
    }
}

/// Strictly read-only loader for `Hold V` before/after comparison.
///
/// Resolves `preferred_pre_rev_id` first (checking both `<workspace>/.viva/revisions/<id>.html`
/// and persisted `.viva/revisions/*.json` records from `workspace.list_revisions()`), or falls
/// back to the revision immediately preceding the latest when at least two revisions exist.
/// NEVER mutates `source/flova.html` or calls `workspace.restore_revision()`.
pub fn load_compare_before_doc(
    workspace: &ProjectWorkspace,
    preferred_pre_rev_id: Option<&str>,
) -> Option<(String, TimelineDocument)> {
    let rev_dir = workspace.root.join(".viva").join("revisions");

    if let Some(target_id) = preferred_pre_rev_id.filter(|s| !s.trim().is_empty()) {
        // 1. Direct HTML snapshot file if present
        let html_path = rev_dir.join(format!("{target_id}.html"));
        if html_path.is_file()
            && let Ok(html) = std::fs::read_to_string(&html_path)
            && let Ok(doc) = TimelineDocument::from_html(&html)
        {
            return Some((target_id.to_string(), doc));
        }

        // 2. Standard JSON RevisionRecord store under `.viva/revisions/*.json`
        if let Ok(revs) = workspace.list_revisions()
            && let Some(rec) = revs.into_iter().rev().find(|r| r.revision_id == target_id)
            && let Ok(doc) = TimelineDocument::from_html(&rec.timeline_html)
        {
            return Some((rec.revision_id, doc));
        }
    }

    // Fallback: revision immediately preceding the latest revision
    let revs = workspace.list_revisions().ok()?;
    if revs.len() < 2 {
        return None;
    }
    let prev = &revs[revs.len() - 2];
    let doc = TimelineDocument::from_html(&prev.timeline_html).ok()?;
    Some((prev.revision_id.clone(), doc))
}

/// Anchors a floating card (`card_w × card_h`) beside a stage-local box `(box_x, box_y, box_w, box_h)`
/// while clamping strictly inside `(stage_w, stage_h)` margins.
#[allow(clippy::too_many_arguments)]
pub fn clamp_floating_card_pos(
    box_x: f32,
    box_y: f32,
    box_w: f32,
    box_h: f32,
    stage_w: f32,
    stage_h: f32,
    card_w: f32,
    card_h: f32,
) -> (f32, f32) {
    let margin = FLOATING_CARD_MARGIN_PX;
    let max_x = (stage_w - card_w - margin).max(margin);
    let max_y = (stage_h - card_h - margin).max(margin);

    // Prefer right of box, else left of box, else centered horizontally below/above box
    let prefer_right = box_x + box_w + margin;
    let prefer_left = box_x - card_w - margin;
    let (raw_x, raw_y) = if prefer_right + card_w <= stage_w - margin {
        (prefer_right, box_y)
    } else if prefer_left >= margin {
        (prefer_left, box_y)
    } else {
        let below = box_y + box_h + margin;
        let above = box_y - card_h - margin;
        let y = if below + card_h <= stage_h - margin {
            below
        } else {
            above
        };
        (box_x, y)
    };

    (raw_x.clamp(margin, max_x), raw_y.clamp(margin, max_y))
}

// ===========================================================================
// VivaWorkbench Canvas Interaction Methods
// ===========================================================================

impl VivaWorkbench {
    pub(crate) fn set_canvas_tool_mode(&mut self, mode: CanvasToolMode, cx: &mut Context<Self>) {
        self.shell.canvas.tool_mode = mode;
        self.shell.canvas.drag = None;
        if mode == CanvasToolMode::PointToFix {
            self.shell.canvas.hud_popover = None;
        } else {
            self.shell.canvas.ptf_card = None;
        }
        cx.notify();
    }

    pub(crate) fn ensure_ptf_prompt_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<InputState> {
        if let Some(existing) = self.shell.canvas.ptf_prompt_input.clone() {
            return existing;
        }
        let placeholder = t!("shell.ptf.input_placeholder").into_owned();
        let input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
        let fh = input.read(cx).focus_handle(cx);
        let sub = cx.subscribe_in(
            &input,
            window,
            |this, state, ev: &InputEvent, window, cx| {
                if matches!(ev, InputEvent::PressEnter { .. }) {
                    let raw = state.read(cx).value().to_string();
                    this.submit_ptf_card_to_agent(raw, window, cx);
                    state.update(cx, |s, cx| s.set_value(String::new(), window, cx));
                }
            },
        );
        self.shell.canvas.ptf_prompt_input = Some(input.clone());
        self.shell.canvas.ptf_prompt_sub = Some(sub);
        self.shell.canvas.ptf_prompt_focus = Some(fh);
        input
    }

    pub(crate) fn close_ptf_card(&mut self, window: Option<&mut Window>, cx: &mut Context<Self>) {
        if self.shell.canvas.ptf_card.take().is_some() {
            if let Some(w) = window {
                w.focus(&self.focus_handle, cx);
            }
            cx.notify();
        }
    }

    pub(crate) fn submit_ptf_card_to_agent(
        &mut self,
        raw_instruction: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(card) = self.shell.canvas.ptf_card.take() else {
            return;
        };
        let instruction = if raw_instruction.trim().is_empty() {
            t!("shell.ptf.default_instruction").into_owned()
        } else {
            raw_instruction.trim().to_string()
        };
        self.dispatch_point_to_fix_prompt(
            card.image_path,
            card.time_sec,
            card.rect_norm,
            card.hit_clip_id,
            instruction,
            window,
            cx,
        );
        window.focus(&self.focus_handle, cx);
        cx.notify();
    }

    pub(crate) fn attach_ptf_card_to_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(card) = self.shell.canvas.ptf_card.take() else {
            return;
        };
        self.attach_point_to_fix_chip(
            card.image_path,
            card.time_sec,
            card.rect_norm,
            card.hit_clip_id,
            cx,
        );
        self.status_banner = t!("shell.ptf.attached_status").into_owned();
        if let Some(ref composer) = self.chat_ui.composer_state {
            let fh = composer.read(cx).focus_handle(cx);
            window.focus(&fh, cx);
        }
        cx.notify();
    }

    pub(crate) fn begin_canvas_pointer_down(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.focus(&self.focus_handle, cx);
        self.timeline_ui.context_menu = None;
        self.shell.canvas.hud_popover = None;
        self.shell.canvas.ptf_card = None;

        if self.shell.canvas.compare_before_active {
            return;
        }

        let Some(bounds) = *self.shell.canvas.stage_bounds.lock() else {
            return;
        };
        let stage_w = f32::from(bounds.size.width);
        let stage_h = f32::from(bounds.size.height);
        let fitted = compute_fitted_video_rect(stage_w, stage_h, self.doc.width, self.doc.height);
        let local_x = f32::from(event.position.x) - f32::from(bounds.origin.x);
        let local_y = f32::from(event.position.y) - f32::from(bounds.origin.y);

        if !fitted.contains(local_x, local_y) {
            self.selected_clip_id = None;
            self.shell.inspector_overlay_open = false;
            cx.notify();
            return;
        }

        let (norm_x, norm_y) = fitted.to_norm(local_x, local_y);

        if self.shell.canvas.tool_mode == CanvasToolMode::PointToFix || event.modifiers.alt {
            self.shell.canvas.drag = Some(CanvasDragState::PointToFixMarquee {
                start_norm_x: norm_x,
                start_norm_y: norm_y,
                cur_norm_x: norm_x,
                cur_norm_y: norm_y,
            });
            cx.notify();
            return;
        }

        let Some(hit_id) = hit_test_visual_layers(&self.doc, self.playhead_sec, norm_x, norm_y)
        else {
            self.selected_clip_id = None;
            self.shell.inspector_overlay_open = false;
            cx.notify();
            return;
        };

        self.selected_clip_id = Some(hit_id.clone());

        if event.click_count >= 2 {
            self.open_inspector_overlay(cx);
            return;
        }

        let found = self.doc.tracks.iter().find_map(|tr| {
            tr.clips
                .iter()
                .find(|c| c.id == hit_id)
                .map(|c| (c.clone(), tr.locked, tr.name.clone()))
        });
        let Some((clip, locked, track_name)) = found else {
            cx.notify();
            return;
        };

        if locked {
            self.status_banner =
                t!("shell.status.track_locked", name = track_name.as_str()).into_owned();
            cx.notify();
            return;
        }

        let ov = parse_clip_overrides(&clip)
            .ok()
            .flatten()
            .unwrap_or_default();
        self.stop_playback();
        self.shell.canvas.drag = Some(CanvasDragState::MoveLayer {
            clip_id: hit_id,
            start_mouse_x: f32::from(event.position.x),
            start_mouse_y: f32::from(event.position.y),
            orig_x_px: ov.x.unwrap_or(0.0),
            orig_y_px: ov.y.unwrap_or(0.0),
            orig_scale_x: ov.scale_x.unwrap_or(1.0),
            orig_scale_y: ov.scale_y.unwrap_or(1.0),
            moved: false,
        });
        cx.notify();
    }

    pub(crate) fn begin_canvas_scale_corner(
        &mut self,
        clip_id: String,
        corner: ScaleCorner,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.focus(&self.focus_handle, cx);
        self.shell.canvas.hud_popover = None;
        self.shell.canvas.ptf_card = None;

        let Some(bounds) = *self.shell.canvas.stage_bounds.lock() else {
            return;
        };
        let found = self.doc.tracks.iter().find_map(|tr| {
            tr.clips
                .iter()
                .find(|c| c.id == clip_id)
                .map(|c| (c.clone(), tr.locked, tr.name.clone()))
        });
        let Some((clip, locked, track_name)) = found else {
            return;
        };
        if locked {
            self.status_banner =
                t!("shell.status.track_locked", name = track_name.as_str()).into_owned();
            cx.notify();
            return;
        }

        let stage_w = f32::from(bounds.size.width);
        let stage_h = f32::from(bounds.size.height);
        let fitted = compute_fitted_video_rect(stage_w, stage_h, self.doc.width, self.doc.height);
        let [rx, ry, rw, rh] = clip_canvas_rect_norm(&self.doc, &clip);
        let center_stage_x = fitted.left + (rx + rw * 0.5) * fitted.width;
        let center_stage_y = fitted.top + (ry + rh * 0.5) * fitted.height;
        let local_x = f32::from(event.position.x) - f32::from(bounds.origin.x);
        let local_y = f32::from(event.position.y) - f32::from(bounds.origin.y);
        let start_dist = (local_x - center_stage_x)
            .hypot(local_y - center_stage_y)
            .max(8.0);

        let ov = parse_clip_overrides(&clip)
            .ok()
            .flatten()
            .unwrap_or_default();
        self.stop_playback();
        self.shell.canvas.drag = Some(CanvasDragState::ScaleCorner {
            clip_id,
            corner,
            orig_x_px: ov.x.unwrap_or(0.0),
            orig_y_px: ov.y.unwrap_or(0.0),
            orig_scale_x: ov.scale_x.unwrap_or(1.0),
            orig_scale_y: ov.scale_y.unwrap_or(1.0),
            center_stage_x,
            center_stage_y,
            start_dist,
            start_mouse_x: f32::from(event.position.x),
            start_mouse_y: f32::from(event.position.y),
            moved: false,
        });
        cx.notify();
    }

    /// Processes active canvas move, scale, or Point-to-Fix marquee drags from global mouse move.
    /// Returns `true` if a canvas gesture consumed the event.
    pub(crate) fn handle_canvas_mouse_move(
        &mut self,
        event: &MouseMoveEvent,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(mut drag) = self.shell.canvas.drag.take() else {
            return false;
        };
        if !event.dragging() {
            self.shell.canvas.drag = Some(drag);
            return false;
        }
        let Some(bounds) = *self.shell.canvas.stage_bounds.lock() else {
            self.shell.canvas.drag = Some(drag);
            return true;
        };
        let stage_w = f32::from(bounds.size.width);
        let stage_h = f32::from(bounds.size.height);
        let fitted = compute_fitted_video_rect(stage_w, stage_h, self.doc.width, self.doc.height);
        let mouse_x = f32::from(event.position.x);
        let mouse_y = f32::from(event.position.y);

        match &mut drag {
            CanvasDragState::MoveLayer {
                clip_id,
                start_mouse_x,
                start_mouse_y,
                orig_x_px,
                orig_y_px,
                orig_scale_x,
                orig_scale_y,
                moved,
            } => {
                let dx_px = mouse_x - *start_mouse_x;
                let dy_px = mouse_y - *start_mouse_y;
                if dx_px.abs() >= CANVAS_DRAG_THRESHOLD_PX
                    || dy_px.abs() >= CANVAS_DRAG_THRESHOLD_PX
                {
                    *moved = true;
                }
                if *moved && fitted.width > 1.0 && fitted.height > 1.0 {
                    let doc_dx = (dx_px as f64 / fitted.width as f64) * self.doc.width as f64;
                    let doc_dy = (dy_px as f64 / fitted.height as f64) * self.doc.height as f64;
                    let new_x = *orig_x_px + doc_dx;
                    let new_y = *orig_y_px + doc_dy;
                    let target_id = clip_id.clone();
                    let sx = *orig_scale_x;
                    let sy = *orig_scale_y;
                    let doc_w = self.doc.width;
                    let doc_h = self.doc.height;
                    for tr in &mut self.doc.tracks {
                        if !tr.locked
                            && let Some(c) = tr.clips.iter_mut().find(|c| c.id == target_id)
                        {
                            apply_clip_canvas_transform(c, doc_w, doc_h, new_x, new_y, sx, sy);
                            break;
                        }
                    }
                    self.request_preview_async(cx);
                    cx.notify();
                }
            }
            CanvasDragState::ScaleCorner {
                clip_id,
                orig_x_px,
                orig_y_px,
                orig_scale_x,
                orig_scale_y,
                center_stage_x,
                center_stage_y,
                start_dist,
                start_mouse_x,
                start_mouse_y,
                moved,
                ..
            } => {
                let dx_px = mouse_x - *start_mouse_x;
                let dy_px = mouse_y - *start_mouse_y;
                if dx_px.abs() >= CANVAS_DRAG_THRESHOLD_PX
                    || dy_px.abs() >= CANVAS_DRAG_THRESHOLD_PX
                {
                    *moved = true;
                }
                if *moved {
                    let local_x = mouse_x - f32::from(bounds.origin.x);
                    let local_y = mouse_y - f32::from(bounds.origin.y);
                    let cur_dist = (local_x - *center_stage_x)
                        .hypot(local_y - *center_stage_y)
                        .max(4.0);
                    let factor = (cur_dist / start_dist.max(4.0)) as f64;
                    let new_sx = (*orig_scale_x * factor).clamp(0.1, 4.0);
                    let new_sy = (*orig_scale_y * factor).clamp(0.1, 4.0);
                    let target_id = clip_id.clone();
                    let ox = *orig_x_px;
                    let oy = *orig_y_px;
                    let doc_w = self.doc.width;
                    let doc_h = self.doc.height;
                    for tr in &mut self.doc.tracks {
                        if !tr.locked
                            && let Some(c) = tr.clips.iter_mut().find(|c| c.id == target_id)
                        {
                            apply_clip_canvas_transform(c, doc_w, doc_h, ox, oy, new_sx, new_sy);
                            break;
                        }
                    }
                    self.request_preview_async(cx);
                    cx.notify();
                }
            }
            CanvasDragState::PointToFixMarquee {
                cur_norm_x,
                cur_norm_y,
                ..
            } => {
                let local_x = mouse_x - f32::from(bounds.origin.x);
                let local_y = mouse_y - f32::from(bounds.origin.y);
                let (nx, ny) = fitted.to_norm(local_x, local_y);
                *cur_norm_x = nx;
                *cur_norm_y = ny;
                cx.notify();
            }
        }

        self.shell.canvas.drag = Some(drag);
        true
    }

    /// Finalizes active canvas move, scale, or Point-to-Fix marquee drags on global mouse-up.
    /// Returns `true` if a canvas gesture was finalized.
    pub(crate) fn handle_canvas_mouse_up(
        &mut self,
        _event: &MouseUpEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(drag) = self.shell.canvas.drag.take() else {
            return false;
        };
        match drag {
            CanvasDragState::MoveLayer { clip_id, moved, .. }
            | CanvasDragState::ScaleCorner { clip_id, moved, .. } => {
                if moved {
                    let msg = t!("shell.canvas.transform_committed", clip = clip_id.as_str())
                        .into_owned();
                    self.commit_doc(&msg);
                    cx.notify();
                }
            }
            CanvasDragState::PointToFixMarquee {
                start_norm_x,
                start_norm_y,
                cur_norm_x,
                cur_norm_y,
            } => {
                let x0 = start_norm_x.min(cur_norm_x).clamp(0.0, 1.0);
                let y0 = start_norm_y.min(cur_norm_y).clamp(0.0, 1.0);
                let x1 = start_norm_x.max(cur_norm_x).clamp(0.0, 1.0);
                let y1 = start_norm_y.max(cur_norm_y).clamp(0.0, 1.0);
                let rw = (x1 - x0).max(0.0);
                let rh = (y1 - y0).max(0.0);

                let (w_px, h_px) = if let Some(bounds) = *self.shell.canvas.stage_bounds.lock() {
                    let fitted = compute_fitted_video_rect(
                        f32::from(bounds.size.width),
                        f32::from(bounds.size.height),
                        self.doc.width,
                        self.doc.height,
                    );
                    (rw * fitted.width, rh * fitted.height)
                } else {
                    (rw * self.doc.width as f32, rh * self.doc.height as f32)
                };

                if w_px >= PTF_MIN_MARQUEE_PX && h_px >= PTF_MIN_MARQUEE_PX {
                    self.finalize_point_to_fix_selection([x0, y0, rw, rh], window, cx);
                } else {
                    cx.notify();
                }
            }
        }
        true
    }

    fn finalize_point_to_fix_selection(
        &mut self,
        rect_norm: [f32; 4],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.stop_playback();
        let (pw, ph) = preview_dimensions_for_doc(&self.doc);
        let mut frame = self.compositor.render_frame(
            &self.doc,
            self.playhead_sec,
            &CompositorOptions {
                width: pw,
                height: ph,
                show_safe_zones: false,
                project_root: Some(self.workspace.root.clone()),
            },
        );
        burn_point_to_fix_rect(&mut frame, rect_norm);

        let ann_dir = self.workspace.root.join(".viva").join("annotations");
        let _ = std::fs::create_dir_all(&ann_dir);
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let image_path = ann_dir.join(format!("ptf_{ts_ms}.png"));
        if let Err(err) = save_frame_png(&frame, &image_path) {
            self.status_banner =
                t!("shell.ptf.capture_failed", error = err.to_string()).into_owned();
            cx.notify();
            return;
        }

        let center_x = (rect_norm[0] + rect_norm[2] * 0.5).clamp(0.0, 1.0);
        let center_y = (rect_norm[1] + rect_norm[3] * 0.5).clamp(0.0, 1.0);
        let hit_clip_id = hit_test_visual_layers(&self.doc, self.playhead_sec, center_x, center_y);

        self.shell.canvas.ptf_card = Some(PointToFixPendingCard {
            image_path,
            time_sec: self.playhead_sec,
            rect_norm,
            hit_clip_id,
        });

        let input = self.ensure_ptf_prompt_input(window, cx);
        input.update(cx, |s, cx| s.set_value(String::new(), window, cx));
        let fh = input.read(cx).focus_handle(cx);
        window.focus(&fh, cx);
        cx.notify();
    }

    /// Activates read-only `Hold V` before/after comparison using the active ChangeCard's
    /// pre-revision snapshot (or the revision immediately preceding the latest revision).
    pub(crate) fn activate_compare_before(&mut self, cx: &mut Context<Self>) {
        if self.shell.canvas.compare_before_active {
            return;
        }
        let preferred_pre_rev_id = self
            .chat_ui
            .active_highlight_card_id
            .and_then(|active_id| {
                self.chat_ui
                    .change_cards
                    .iter()
                    .find(|c| c.id == active_id && !c.restored)
                    .and_then(|c| c.pre_revision_id.clone())
            })
            .or_else(|| {
                self.chat_ui
                    .change_cards
                    .iter()
                    .rev()
                    .find(|c| !c.restored && c.pre_revision_id.is_some())
                    .and_then(|c| c.pre_revision_id.clone())
            });

        let Some((rev_id, before_doc)) =
            load_compare_before_doc(&self.workspace, preferred_pre_rev_id.as_deref())
        else {
            self.status_banner = t!("shell.compare.no_prior_revision").into_owned();
            self.shell.canvas.compare_before_active = false;
            cx.notify();
            return;
        };

        let (pw, ph) = preview_dimensions_for_doc(&before_doc);
        let sample_t = self.playhead_sec.clamp(0.0, before_doc.duration.max(0.0));
        let frame = self.compositor.render_frame(
            &before_doc,
            sample_t,
            &CompositorOptions {
                width: pw,
                height: ph,
                show_safe_zones: self.show_safe_zones,
                project_root: Some(self.workspace.root.clone()),
            },
        );
        let img = rgba_frame_into_gpui_image(frame);
        if let Some(old) = self.shell.canvas.compare_before_image.replace(img) {
            self.enqueue_drop_image(old);
        }
        self.shell.canvas.compare_before_rev_label = Some(rev_id);
        self.shell.canvas.compare_before_active = true;
        cx.notify();
    }

    /// Exits `Hold V` before/after comparison and returns immediately to the live composition frame.
    pub(crate) fn release_compare_before(&mut self, cx: &mut Context<Self>) {
        if self.shell.canvas.compare_before_active {
            self.shell.canvas.compare_before_active = false;
            if let Some(old) = self.shell.canvas.compare_before_image.take() {
                self.enqueue_drop_image(old);
            }
            self.shell.canvas.compare_before_rev_label = None;
            cx.notify();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use viva_timeline::{ComponentBackend, CropInsets, Track};

    #[test]
    fn compute_fitted_video_rect_handles_landscape_portrait_square_and_degenerate() {
        // 16:9 video inside 1000×800 letterboxed stage -> full width, centered vertically
        let r1 = compute_fitted_video_rect(1000.0, 800.0, 1920, 1080);
        assert!((r1.left - 0.0).abs() < 1e-3);
        assert!((r1.width - 1000.0).abs() < 1e-3);
        assert!((r1.height - 562.5).abs() < 1e-2);
        assert!((r1.top - 118.75).abs() < 1e-2);

        // 9:16 portrait video inside 1000×800 pillarboxed stage -> full height, centered horizontally
        let r2 = compute_fitted_video_rect(1000.0, 800.0, 1080, 1920);
        assert!((r2.top - 0.0).abs() < 1e-3);
        assert!((r2.height - 800.0).abs() < 1e-3);
        assert!((r2.width - 450.0).abs() < 1e-2);
        assert!((r2.left - 275.0).abs() < 1e-2);

        // 1:1 square inside 600×600 -> exact fill
        let r3 = compute_fitted_video_rect(600.0, 600.0, 1080, 1080);
        assert!((r3.left - 0.0).abs() < 1e-3);
        assert!((r3.top - 0.0).abs() < 1e-3);
        assert!((r3.width - 600.0).abs() < 1e-3);
        assert!((r3.height - 600.0).abs() < 1e-3);

        // Degenerate zero sizes stay finite and non-negative
        let r4 = compute_fitted_video_rect(0.0, 500.0, 1920, 1080);
        assert_eq!(r4.width, 0.0);
        assert!(r4.left.is_finite() && r4.top.is_finite());
        let r5 = compute_fitted_video_rect(400.0, 300.0, 0, 1080);
        assert_eq!(r5.width, 400.0);
        assert_eq!(r5.height, 300.0);
    }

    #[test]
    fn hit_test_visual_layers_and_canvas_transform_roundtrip_preserve_overrides() {
        let mut doc = TimelineDocument {
            id: "canvas-hit-test".into(),
            composition_id: "main".into(),
            title: "Canvas Hit Test".into(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 10.0,
            main_magnet_track_id: Some("video-1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "titles".into(),
                    name: "Titles".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "title-1".into(),
                        label: Some("Hero Title".into()),
                        start: 0.0,
                        duration: 5.0,
                        playback_rate: None,
                        volume: None,
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: Some("color: #fff".into()),
                        kind: ClipKind::Component {
                            composition_src: "components/title/index.html".into(),
                            backend: ComponentBackend::Native,
                            playback_start: 0.0,
                            variables: BTreeMap::from([(
                                "title".into(),
                                serde_json::json!("Hello Viva"),
                            )]),
                        },
                    }],
                },
                Track {
                    id: "video-1".into(),
                    name: "V1".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "vid-1".into(),
                        label: Some("Main Shot".into()),
                        start: 0.0,
                        duration: 10.0,
                        playback_rate: Some(1.0),
                        volume: Some(1.0),
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Video {
                            src: "@project/media/a.mp4".into(),
                            media_start: 0.0,
                            muted: false,
                        },
                    }],
                },
            ],
        };

        // Center of title card [0.15..0.85, 0.25..0.53] hits `title-1` over `vid-1`
        assert_eq!(
            hit_test_visual_layers(&doc, 1.0, 0.5, 0.38).as_deref(),
            Some("title-1")
        );
        // Bottom corner outside title card falls through to `vid-1`
        assert_eq!(
            hit_test_visual_layers(&doc, 1.0, 0.05, 0.90).as_deref(),
            Some("vid-1")
        );
        // After title ends (t = 6.0), center hits `vid-1`
        assert_eq!(
            hit_test_visual_layers(&doc, 6.0, 0.5, 0.38).as_deref(),
            Some("vid-1")
        );

        // Attach pre-existing rotation, opacity, crop, fitMode and verify transform preserves them
        let title_clip = &mut doc.tracks[0].clips[0];
        let mut init_ov = viva_timeline::CanvasOverrideSet {
            rotation: Some(12.5),
            opacity: Some(0.85),
            crop: Some(CropInsets {
                top: 5.0,
                right: 0.0,
                bottom: 5.0,
                left: 0.0,
            }),
            fit_mode: Some("contain".into()),
            ..Default::default()
        };
        set_clip_overrides(title_clip, &init_ov).expect("set initial overrides");

        apply_clip_canvas_transform(title_clip, 1920, 1080, 192.0, -108.0, 1.25, 1.25);
        let parsed = parse_clip_overrides(title_clip)
            .expect("parse overrides")
            .expect("overrides present");
        assert_eq!(parsed.x, Some(192.0));
        assert_eq!(parsed.y, Some(-108.0));
        assert_eq!(parsed.scale_x, Some(1.25));
        assert_eq!(parsed.scale_y, Some(1.25));
        assert_eq!(parsed.rotation, Some(12.5));
        assert_eq!(parsed.opacity, Some(0.85));
        assert_eq!(parsed.fit_mode.as_deref(), Some("contain"));
        assert!(parsed.crop.is_some());
        // Original CSS property preserved alongside ADR-042 overrides
        assert!(
            title_clip
                .style
                .as_deref()
                .is_some_and(|s| s.contains("color: #fff"))
        );

        // Normalized rect shifts right by +0.10 and scales by 1.25×
        let rect = clip_canvas_rect_norm(&doc, &doc.tracks[0].clips[0]);
        assert!((rect[2] - 0.70 * 1.25).abs() < 1e-3);
        assert!((rect[3] - 0.28 * 1.25).abs() < 1e-3);
        let center_x = rect[0] + rect[2] * 0.5;
        assert!((center_x - 0.60).abs() < 1e-3);

        // Full HTML round-trip + RouteCCompositor compatibility check
        init_ov.x = parsed.x;
        let html = doc.to_html();
        let reloaded = TimelineDocument::from_html(&html).expect("HTML round-trip");
        let reloaded_ov = parse_clip_overrides(&reloaded.tracks[0].clips[0])
            .expect("parse reloaded")
            .expect("overrides survived HTML round-trip");
        assert_eq!(reloaded_ov.x, Some(192.0));
        assert_eq!(reloaded_ov.scale_x, Some(1.25));
    }

    #[test]
    fn burn_point_to_fix_rect_draws_visible_border_pixels_within_bounds() {
        let mut frame = RgbaFrame::new_solid(160, 90, [20, 20, 20, 255]);
        burn_point_to_fix_rect(&mut frame, [0.25, 0.25, 0.50, 0.50]);

        let mut highlighted = 0_usize;
        for px in frame.data.as_chunks::<4>().0 {
            if px[0] == 255 && px[1] == 72 && px[2] == 66 && px[3] == 255 {
                highlighted += 1;
            }
        }
        assert!(
            highlighted > 200,
            "expected > 200 highlighted border pixels, got {highlighted}"
        );
        // Interior center pixel remains untouched
        let center_off = ((45 * 160 + 80) * 4) as usize;
        assert_eq!(&frame.data[center_off..center_off + 4], &[20, 20, 20, 255]);
    }

    #[test]
    fn load_compare_before_doc_is_strictly_read_only_and_never_mutates_active_flova_html() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!("viva-compare-ro-{nanos}"));
        let ws = ProjectWorkspace::init_or_open(&root, "Compare Read-Only Test")
            .expect("init workspace");

        let mut doc_v1 = ws.load_active_timeline().expect("load initial doc");
        let rev1 = ws
            .list_revisions()
            .expect("list rev1")
            .last()
            .expect("initial revision")
            .revision_id
            .clone();

        // Mutate timeline and write revision 2
        doc_v1.title = "Edited Title V2".to_string();
        let _rev2 = ws
            .write_active_timeline(&doc_v1, "update title")
            .expect("write rev2");
        let active_html_before =
            std::fs::read_to_string(ws.active_timeline_path()).expect("read active html");
        assert!(active_html_before.contains("Edited Title V2"));

        // Read-only load with preferred revision ID
        let (loaded_id, before_doc) =
            load_compare_before_doc(&ws, Some(&rev1)).expect("load preferred pre-revision");
        assert_eq!(loaded_id, rev1);
        assert_eq!(before_doc.title, "Compare Read-Only Test");

        // Read-only fallback (None -> revision immediately preceding latest)
        let (fallback_id, fallback_doc) =
            load_compare_before_doc(&ws, None).expect("load preceding revision");
        assert_eq!(fallback_id, rev1);
        assert_eq!(fallback_doc.title, "Compare Read-Only Test");

        // Verify source/flova.html on disk was NEVER modified
        let active_html_after =
            std::fs::read_to_string(ws.active_timeline_path()).expect("read active html after");
        assert_eq!(active_html_before, active_html_after);

        let _ = std::fs::remove_dir_all(&root);
    }
}
