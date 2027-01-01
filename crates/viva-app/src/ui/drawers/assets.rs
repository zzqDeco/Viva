//! Assets drawer (`Media library`) and Source Monitor surface:
//! - Library-only media import & external drop
//! - Per-project `.viva/assets_meta.json` persistence (favorites + In/Out marks)
//! - Asynchronous 16:9 poster thumbnail generation (`AVAssetImageGenerator` / `image` / studio fallback)
//! - Grid/List view toggle, favorites filter & top-pinning, drag-to-timeline (`DraggedAsset`)
//! - Interactive center Source Monitor (`960×540` lazy decode, click/drag scrubbing, In/Out range, Insert at Playhead)

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gpui::{
    AppContext as _, Context, CursorStyle, ExternalPaths, Focusable, FontWeight,
    InteractiveElement, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, ObjectFit, ParentElement, Render, RenderImage, SharedString,
    StatefulInteractiveElement, Styled, StyledImage, Window, div, img, prelude::FluentBuilder as _,
    px,
};
use gpui_component::input::{Input, InputEvent, InputState};
use gpui_kit_assets::IconName;
use rust_i18n::t;
use serde::{Deserialize, Serialize};
use viva_apple_sys::decode_video_frame_rgba;
use viva_coreai::MediaAssetEntry;
use viva_effects::RgbaFrame;
use viva_render::resolve_media_path;

use crate::browser_view::import_local_media_to_library_only;
use crate::ui::components::badge::{Badge, BadgeVariant, Chip};
use crate::ui::components::button::{Button, ButtonSize, ButtonVariant, IconButton};
use crate::ui::components::icon::{Icon, IconName as CompIconName, IconSize};
use crate::ui::components::panel_header::PanelHeader;
use crate::ui::components::states::EmptyState;
use crate::ui::drawers::catalog::{
    AssetKind, AssetViewMode, asset_matches_query, classify_asset_kind, format_duration_compact,
    is_supported_media_file,
};
use crate::ui::drawers::{CenterSurface, DraggedAsset};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use crate::workbench::{VivaWorkbench, rgba_frame_into_gpui_image};

/// Poster thumbnail dimensions decoded in the background for Assets drawer cards.
const ASSET_THUMB_WIDTH: u32 = 320;
const ASSET_THUMB_HEIGHT: u32 = 180;

/// High-resolution Source Monitor preview decode dimensions.
const SOURCE_MONITOR_WIDTH: u32 = 960;
const SOURCE_MONITOR_HEIGHT: u32 = 540;

/// Layout constants (deliberately disjoint from theme token values 2/4/8/12/14/16/20/24).
const GRID_THUMB_HEIGHT_PX: f32 = 96.0;
const LIST_THUMB_WIDTH_PX: f32 = 64.0;
const LIST_THUMB_HEIGHT_PX: f32 = 36.0;
const SCRUB_TRACK_HEIGHT_PX: f32 = 28.0;
const SCRUB_BAR_THICKNESS_PX: f32 = 6.0;
const SCRUB_MARKER_WIDTH_PX: f32 = 3.0;

/// Per-asset UI metadata persisted under `<project_root>/.viva/assets_meta.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct AssetUiMeta {
    pub liked: bool,
    pub in_sec: Option<f64>,
    pub out_sec: Option<f64>,
}

/// Returns `<project_root>/.viva/assets_meta.json`.
pub fn assets_meta_path(project_root: &Path) -> PathBuf {
    project_root.join(".viva").join("assets_meta.json")
}

/// Loads per-project asset favorites and In/Out marks from `<project_root>/.viva/assets_meta.json`.
pub fn load_assets_meta(project_root: &Path) -> HashMap<String, AssetUiMeta> {
    let path = assets_meta_path(project_root);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return HashMap::new();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

/// Persists per-project asset favorites and In/Out marks atomically to
/// `<project_root>/.viva/assets_meta.json`.
pub fn save_assets_meta(project_root: &Path, meta: &HashMap<String, AssetUiMeta>) {
    let path = assets_meta_path(project_root);
    if let Some(parent) = path.parent()
        && std::fs::create_dir_all(parent).is_err()
    {
        return;
    }
    let Ok(json) = serde_json::to_vec_pretty(meta) else {
        return;
    };
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, &json).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

/// Synthesizes a crisp deterministic studio dark thumbnail (`target_w × target_h`) with subtle
/// waveform bars (audio), filmstrip accents (video), or composition framing (image) so thumbnails
/// are never blank or broken boxes for audio assets or synthetic/missing files.
fn build_studio_placeholder_frame(
    kind: AssetKind,
    seed_key: &str,
    target_w: u32,
    target_h: u32,
) -> RgbaFrame {
    let w = target_w.max(32);
    let h = target_h.max(18);
    let mut frame = RgbaFrame::new_solid(w, h, [20, 22, 27, 255]);

    // Deterministic FNV-1a seed from media path
    let mut hash = 0x811C_9DC5_u32;
    for b in seed_key.as_bytes() {
        hash ^= u32::from(*b);
        hash = hash.wrapping_mul(0x0100_0193);
    }

    // Subtle vertical gradient & top/bottom studio letterbox tone
    for y in 0..h {
        let v = y as f32 / h.max(1) as f32;
        let base_luma = (18.0 + 10.0 * (1.0 - (v - 0.5).abs() * 2.0)) as u8;
        for x in 0..w {
            let (r, g, b) = match kind {
                AssetKind::Video => (base_luma, base_luma + 3, base_luma + 9),
                AssetKind::Audio => (base_luma, base_luma + 7, base_luma + 5),
                AssetKind::Image => (base_luma + 5, base_luma + 3, base_luma + 8),
            };
            frame.set_pixel(x, y, [r, g, b, 255]);
        }
    }

    match kind {
        AssetKind::Audio => {
            let bar_count = 36_u32.min(w / 6).max(8);
            let pad_x = w / 12;
            let usable_w = w.saturating_sub(pad_x * 2).max(1);
            let step = (usable_w / bar_count).max(2);
            let bar_w = (step * 6 / 10).max(2);
            let mid_y = h / 2;
            let max_half = (h * 34 / 100).max(4);
            let mut rng = hash;

            for i in 0..bar_count {
                rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let phase = i as f32 / bar_count as f32;
                let env = 0.30 + 0.70 * (phase * std::f32::consts::PI).sin().abs();
                let jitter = 0.35 + 0.65 * (((rng >> 16) as f32) / 65535.0);
                let half_h = ((max_half as f32) * env * jitter).round().max(2.0) as u32;
                let x0 = pad_x + i * step;
                let y0 = mid_y.saturating_sub(half_h);
                let y1 = (mid_y + half_h).min(h.saturating_sub(1));
                for y in y0..=y1 {
                    for dx in 0..bar_w {
                        let x = (x0 + dx).min(w.saturating_sub(1));
                        frame.set_pixel(x, y, [78, 198, 152, 255]);
                    }
                }
            }
        }
        AssetKind::Video => {
            // Subtle top & bottom filmstrip sprocket bars
            let rail_h = (h / 10).clamp(4, 14);
            for y in 0..rail_h {
                for x in 0..w {
                    frame.set_pixel(x, y, [13, 14, 18, 255]);
                    frame.set_pixel(x, h - 1 - y, [13, 14, 18, 255]);
                }
            }
            let hole_step = (w / 10).max(16);
            let hole_w = (hole_step / 3).max(4);
            let hole_y_pad = (rail_h / 4).max(1);
            let mut sx = hole_step / 4;
            while sx + hole_w < w {
                for y in hole_y_pad..rail_h.saturating_sub(hole_y_pad) {
                    for dx in 0..hole_w {
                        frame.set_pixel(sx + dx, y, [48, 56, 72, 255]);
                        frame.set_pixel(sx + dx, h - 1 - y, [48, 56, 72, 255]);
                    }
                }
                sx += hole_step;
            }
            // Subtle diagonal studio sheen bars in center
            let bar_h = (h / 14).max(4);
            let cy = h / 2;
            let bar_w = (w * 42 / 100).max(20);
            let x0 = (w - bar_w) / 2;
            for y in cy.saturating_sub(bar_h / 2)..(cy + bar_h / 2).min(h) {
                for x in x0..(x0 + bar_w).min(w) {
                    frame.set_pixel(x, y, [68, 132, 224, 255]);
                }
            }
        }
        AssetKind::Image => {
            // Crisp dark-studio picture frame border + subtle geometric silhouette
            let margin_x = w / 7;
            let margin_y = h / 6;
            let x1 = w.saturating_sub(margin_x);
            let y1 = h.saturating_sub(margin_y);
            for x in margin_x..x1 {
                frame.set_pixel(x, margin_y, [96, 108, 136, 255]);
                frame.set_pixel(x, y1.saturating_sub(1), [96, 108, 136, 255]);
            }
            for y in margin_y..y1 {
                frame.set_pixel(margin_x, y, [96, 108, 136, 255]);
                frame.set_pixel(x1.saturating_sub(1), y, [96, 108, 136, 255]);
            }
            // Subtle horizon bar inside frame
            let hy = margin_y + (y1.saturating_sub(margin_y)) * 65 / 100;
            for y in hy..y1.saturating_sub(1) {
                for x in (margin_x + 1)..x1.saturating_sub(1) {
                    frame.set_pixel(x, y, [42, 46, 58, 255]);
                }
            }
        }
    }

    frame
}

/// Decodes an asset frame at `time_sec` bounded to `target_w × target_h`, falling back to a crisp
/// deterministic studio placeholder for audio or missing/synthetic files.
pub fn generate_asset_frame_at_time(
    media_path: &str,
    display_name: &str,
    time_sec: f64,
    project_root: Option<&Path>,
    target_w: u32,
    target_h: u32,
) -> RgbaFrame {
    let kind = classify_asset_kind(media_path, display_name);
    let resolved = resolve_media_path(media_path, project_root);

    match kind {
        AssetKind::Video => {
            if let Some(ref path) = resolved
                && path.is_file()
            {
                let t_safe = if time_sec.is_finite() && time_sec >= 0.0 {
                    time_sec
                } else {
                    0.0
                };
                let decoded = decode_video_frame_rgba(path, t_safe, target_w, target_h)
                    .or_else(|_| decode_video_frame_rgba(path, 0.0, target_w, target_h));
                if let Ok(frame) = decoded {
                    return RgbaFrame {
                        width: frame.width,
                        height: frame.height,
                        data: frame.rgba,
                    };
                }
            }
        }
        AssetKind::Image => {
            if let Some(ref path) = resolved
                && path.is_file()
                && let Ok(img_dyn) = image::open(path)
            {
                let resized = img_dyn
                    .thumbnail(target_w.max(16), target_h.max(16))
                    .to_rgba8();
                let (w, h) = resized.dimensions();
                if w > 0 && h > 0 {
                    return RgbaFrame {
                        width: w,
                        height: h,
                        data: resized.into_raw(),
                    };
                }
            }
        }
        AssetKind::Audio => {}
    }

    build_studio_placeholder_frame(kind, media_path, target_w, target_h)
}

/// Decodes a 16:9 poster thumbnail for an asset (`sample_t = min(0.5, dur * 0.25)` for videos).
pub fn generate_asset_thumbnail_frame(
    media_path: &str,
    display_name: &str,
    duration_sec: f64,
    project_root: Option<&Path>,
    target_w: u32,
    target_h: u32,
) -> RgbaFrame {
    let sample_t = if duration_sec.is_finite() && duration_sec > 0.05 {
        0.5_f64.min(duration_sec * 0.25)
    } else {
        0.0
    };
    generate_asset_frame_at_time(
        media_path,
        display_name,
        sample_t,
        project_root,
        target_w,
        target_h,
    )
}

/// Minimal drag ghost shown while dragging an asset from the drawer toward the timeline.
struct AssetDragPreview {
    label: SharedString,
    icon: IconName,
}

impl Render for AssetDragPreview {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = cx.viva_theme();
        div()
            .flex()
            .items_center()
            .gap(t.spacing.xs)
            .px(t.spacing.sm)
            .py(t.spacing.xs)
            .rounded(t.radii.md)
            .bg(t.colors.bg.elevated)
            .border_1()
            .border_color(t.colors.accent)
            .shadow_md()
            .text_size(t.typography.label)
            .text_color(t.colors.text.primary)
            .child(Icon::new(self.icon).sm().color(t.colors.accent_text))
            .child(self.label.clone())
    }
}

fn asset_kind_color(kind: AssetKind, theme: &VivaTheme) -> gpui::Hsla {
    match kind {
        AssetKind::Video => theme.colors.track.video,
        AssetKind::Audio => theme.colors.track.audio,
        AssetKind::Image => theme.colors.track.text,
    }
}

fn asset_meta_text(asset: &MediaAssetEntry, kind: AssetKind) -> String {
    let dur = format_duration_compact(asset.duration_sec);
    match kind {
        AssetKind::Audio => t!("drawers.assets.meta_audio", duration = dur).into_owned(),
        AssetKind::Video | AssetKind::Image => t!(
            "drawers.assets.meta_detail",
            duration = dur,
            width = asset.width.unwrap_or(1920),
            height = asset.height.unwrap_or(1080)
        )
        .into_owned(),
    }
}

fn asset_count_label(count: usize) -> String {
    if count == 1 {
        t!("drawers.assets.count.one", count = count).into_owned()
    } else {
        t!("drawers.assets.count.other", count = count).into_owned()
    }
}

fn format_timecode_tenths(sec: f64) -> String {
    let safe = if sec.is_finite() && sec > 0.0 {
        sec
    } else {
        0.0
    };
    let mins = (safe / 60.0).floor() as u64;
    let rem = safe - (mins as f64) * 60.0;
    format!("{mins:02}:{rem:04.1}")
}

fn lucide_icon(name: IconName, size: IconSize, color: gpui::Hsla) -> Icon {
    Icon::new(name).size(size).color(color)
}

fn render_asset_list_row(
    asset: &MediaAssetEntry,
    meta: &AssetUiMeta,
    thumb: Option<Arc<RenderImage>>,
    is_previewing: bool,
    theme: &VivaTheme,
    cx: &mut Context<VivaWorkbench>,
) -> gpui::AnyElement {
    let kind = classify_asset_kind(&asset.media_path, &asset.display_name);
    let accent = asset_kind_color(kind, theme);
    let aid = asset.asset_id.clone();
    let aid_open = asset.asset_id.clone();
    let aid_like = asset.asset_id.clone();
    let aid_btn = asset.asset_id.clone();
    let display_name = SharedString::from(asset.display_name.clone());
    let drag_payload = DraggedAsset {
        asset_id: asset.asset_id.clone(),
        display_name: asset.display_name.clone(),
        media_path: asset.media_path.clone(),
        duration_sec: asset.duration_sec,
    };
    let drag_icon = kind.icon();
    let word_count = asset.words.len();
    let span_count = asset.analyzed_spans.len();
    let has_io = meta.in_sec.is_some() || meta.out_sec.is_some();
    let liked = meta.liked;
    let detail_text = asset_meta_text(asset, kind);

    let thumb_box = div()
        .relative()
        .flex_shrink_0()
        .w(px(LIST_THUMB_WIDTH_PX))
        .h(px(LIST_THUMB_HEIGHT_PX))
        .rounded(theme.radii.sm)
        .overflow_hidden()
        .bg(theme.colors.bg.stage)
        .border_1()
        .border_color(accent.opacity(0.35))
        .flex()
        .items_center()
        .justify_center()
        .child(match thumb {
            Some(image) => img(image)
                .size_full()
                .object_fit(ObjectFit::Cover)
                .into_any_element(),
            None => lucide_icon(kind.icon(), IconSize::Md, accent).into_any_element(),
        })
        .child(
            div()
                .absolute()
                .bottom(theme.spacing.xs)
                .left(theme.spacing.xs)
                .p(theme.spacing.xs * 0.5)
                .rounded(theme.radii.sm)
                .bg(theme.colors.bg.window.opacity(0.82))
                .child(lucide_icon(kind.icon(), IconSize::Sm, accent)),
        );

    div()
        .id(SharedString::from(format!("drawer-asset-row-{aid}")))
        .w_full()
        .flex_shrink_0()
        .flex()
        .items_center()
        .gap(theme.spacing.sm)
        .p(theme.spacing.sm)
        .rounded(theme.radii.md)
        .bg(if is_previewing {
            theme.colors.bg.selected
        } else {
            theme.colors.bg.elevated
        })
        .border_1()
        .border_color(if is_previewing {
            theme.colors.border.focus
        } else {
            theme.colors.border.subtle
        })
        .hover(|s| {
            s.bg(if is_previewing {
                theme.colors.bg.selected
            } else {
                theme.colors.bg.hover
            })
            .border_color(theme.colors.border.strong)
        })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.open_asset_in_source_monitor(&aid_open, cx);
        }))
        .on_drag(drag_payload, move |payload, _pos, _window, cx| {
            cx.new(|_| AssetDragPreview {
                label: SharedString::from(payload.display_name.clone()),
                icon: drag_icon,
            })
        })
        .child(thumb_box)
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(theme.spacing.xs * 0.5)
                .child(
                    div()
                        .min_w_0()
                        .truncate()
                        .text_size(theme.typography.label)
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.colors.text.primary)
                        .child(display_name),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(theme.spacing.xs * 0.5)
                        .child(
                            div()
                                .min_w_0()
                                .truncate()
                                .text_size(theme.typography.caption)
                                .text_color(theme.colors.text.secondary)
                                .child(detail_text),
                        )
                        .when(word_count > 0 || span_count > 0 || has_io, |this| {
                            this.child(
                                div()
                                    .flex()
                                    .items_center()
                                    .flex_wrap()
                                    .gap(theme.spacing.xs)
                                    .when(has_io, |el| {
                                        el.child(
                                            Badge::new(t!("drawers.assets.io_badge").into_owned())
                                                .variant(BadgeVariant::Accent),
                                        )
                                    })
                                    .when(word_count > 0, |el| {
                                        el.child(
                                            Badge::new(
                                                t!("drawers.assets.meta_words", count = word_count)
                                                    .into_owned(),
                                            )
                                            .variant(BadgeVariant::Neutral),
                                        )
                                    })
                                    .when(span_count > 0, |el| {
                                        el.child(
                                            Badge::new(
                                                t!(
                                                    "drawers.assets.meta_layers",
                                                    count = span_count
                                                )
                                                .into_owned(),
                                            )
                                            .variant(BadgeVariant::Info),
                                        )
                                    }),
                            )
                        }),
                ),
        )
        .child(
            div()
                .flex_shrink_0()
                .flex()
                .items_center()
                .gap(theme.spacing.xs)
                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                    cx.stop_propagation();
                })
                .child(
                    div()
                        .id(SharedString::from(format!("drawer-asset-like-{aid_like}")))
                        .p(theme.spacing.xs)
                        .rounded(theme.radii.sm)
                        .cursor_pointer()
                        .bg(if liked {
                            theme.colors.warning_muted
                        } else {
                            gpui::transparent_black()
                        })
                        .hover(|s| s.bg(theme.colors.bg.hover))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.toggle_asset_liked(&aid_like, cx);
                        }))
                        .child(lucide_icon(
                            IconName::Star,
                            IconSize::Sm,
                            if liked {
                                theme.colors.warning
                            } else {
                                theme.colors.text.tertiary
                            },
                        )),
                )
                .child(
                    IconButton::new(
                        SharedString::from(format!("drawer-asset-add-{aid_btn}")),
                        CompIconName::Plus,
                    )
                    .size(ButtonSize::Sm)
                    .icon_size(IconSize::Sm)
                    .variant(ButtonVariant::Ghost)
                    .tooltip(t!("drawers.assets.add_to_timeline").into_owned())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.append_existing_asset_to_timeline(&aid_btn, cx);
                    })),
                ),
        )
        .into_any_element()
}

fn render_asset_grid_card(
    asset: &MediaAssetEntry,
    meta: &AssetUiMeta,
    thumb: Option<Arc<RenderImage>>,
    is_previewing: bool,
    theme: &VivaTheme,
    cx: &mut Context<VivaWorkbench>,
) -> gpui::AnyElement {
    let kind = classify_asset_kind(&asset.media_path, &asset.display_name);
    let accent = asset_kind_color(kind, theme);
    let aid = asset.asset_id.clone();
    let aid_open = asset.asset_id.clone();
    let aid_like = asset.asset_id.clone();
    let aid_btn = asset.asset_id.clone();
    let display_name = SharedString::from(asset.display_name.clone());
    let dur = format_duration_compact(asset.duration_sec);
    let liked = meta.liked;
    let has_io = meta.in_sec.is_some() || meta.out_sec.is_some();
    let drag_payload = DraggedAsset {
        asset_id: asset.asset_id.clone(),
        display_name: asset.display_name.clone(),
        media_path: asset.media_path.clone(),
        duration_sec: asset.duration_sec,
    };
    let drag_icon = kind.icon();

    div()
        .id(SharedString::from(format!("drawer-asset-card-{aid}")))
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap(theme.spacing.xs)
        .p(theme.spacing.sm)
        .rounded(theme.radii.md)
        .bg(if is_previewing {
            theme.colors.bg.selected
        } else {
            theme.colors.bg.elevated
        })
        .border_1()
        .border_color(if is_previewing {
            theme.colors.border.focus
        } else {
            theme.colors.border.subtle
        })
        .hover(|s| {
            s.bg(if is_previewing {
                theme.colors.bg.selected
            } else {
                theme.colors.bg.hover
            })
            .border_color(theme.colors.border.strong)
        })
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.open_asset_in_source_monitor(&aid_open, cx);
        }))
        .on_drag(drag_payload, move |payload, _pos, _window, cx| {
            cx.new(|_| AssetDragPreview {
                label: SharedString::from(payload.display_name.clone()),
                icon: drag_icon,
            })
        })
        .child(
            div()
                .relative()
                .w_full()
                .h(px(GRID_THUMB_HEIGHT_PX))
                .rounded(theme.radii.sm)
                .overflow_hidden()
                .bg(theme.colors.bg.stage)
                .border_1()
                .border_color(accent.opacity(0.3))
                .flex()
                .items_center()
                .justify_center()
                .child(match thumb {
                    Some(image) => img(image)
                        .size_full()
                        .object_fit(ObjectFit::Cover)
                        .into_any_element(),
                    None => lucide_icon(kind.icon(), IconSize::Lg, accent).into_any_element(),
                })
                // Top-left media kind icon badge
                .child(
                    div()
                        .absolute()
                        .top(theme.spacing.xs)
                        .left(theme.spacing.xs)
                        .p(theme.spacing.xs)
                        .rounded(theme.radii.sm)
                        .bg(theme.colors.bg.window.opacity(0.82))
                        .child(lucide_icon(kind.icon(), IconSize::Sm, accent)),
                )
                // Top-right favorite star toggle button
                .child(
                    div()
                        .id(SharedString::from(format!(
                            "drawer-asset-grid-like-{aid_like}"
                        )))
                        .absolute()
                        .top(theme.spacing.xs)
                        .right(theme.spacing.xs)
                        .p(theme.spacing.xs)
                        .rounded(theme.radii.sm)
                        .cursor_pointer()
                        .bg(if liked {
                            theme.colors.warning_muted
                        } else {
                            theme.colors.bg.window.opacity(0.82)
                        })
                        .hover(|s| s.bg(theme.colors.bg.hover))
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.toggle_asset_liked(&aid_like, cx);
                        }))
                        .child(lucide_icon(
                            IconName::Star,
                            IconSize::Sm,
                            if liked {
                                theme.colors.warning
                            } else {
                                theme.colors.text.secondary
                            },
                        )),
                )
                // Bottom-left In/Out indicator when marks exist
                .when(has_io, |el| {
                    el.child(
                        div()
                            .absolute()
                            .bottom(theme.spacing.xs)
                            .left(theme.spacing.xs)
                            .px(theme.spacing.xs)
                            .rounded(theme.radii.sm)
                            .bg(theme.colors.accent_fill)
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.on_fill)
                            .child(t!("drawers.assets.io_badge").into_owned()),
                    )
                })
                // Bottom-right duration badge
                .child(
                    div()
                        .absolute()
                        .bottom(theme.spacing.xs)
                        .right(theme.spacing.xs)
                        .px(theme.spacing.xs)
                        .rounded(theme.radii.sm)
                        .bg(theme.colors.bg.window.opacity(0.85))
                        .font_family("Menlo")
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.primary)
                        .child(dur),
                ),
        )
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(theme.spacing.xs)
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .truncate()
                        .text_size(theme.typography.label)
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.colors.text.primary)
                        .child(display_name),
                )
                .child(
                    div()
                        .flex_shrink_0()
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .child(
                            IconButton::new(
                                SharedString::from(format!("drawer-asset-grid-add-{aid_btn}")),
                                CompIconName::Plus,
                            )
                            .size(ButtonSize::Sm)
                            .icon_size(IconSize::Sm)
                            .variant(ButtonVariant::Ghost)
                            .tooltip(t!("drawers.assets.add_to_timeline").into_owned())
                            .on_click(cx.listener(
                                move |this, _, _, cx| {
                                    this.append_existing_asset_to_timeline(&aid_btn, cx);
                                },
                            )),
                        ),
                ),
        )
        .into_any_element()
}

impl VivaWorkbench {
    fn ensure_assets_meta_loaded(&mut self) {
        if self.drawers_ui.assets_meta_project_root.as_deref()
            != Some(self.workspace.root.as_path())
        {
            self.drawers_ui.assets_meta = load_assets_meta(&self.workspace.root);
            self.drawers_ui.assets_meta_project_root = Some(self.workspace.root.clone());
            let old_thumbs: Vec<Arc<RenderImage>> = self
                .drawers_ui
                .asset_thumbs
                .drain()
                .map(|(_, img)| img)
                .collect();
            self.drawers_ui.asset_thumb_inflight.clear();
            let old_monitor = self
                .drawers_ui
                .source_monitor_frame
                .take()
                .map(|(_, _, img)| img);
            self.drawers_ui.source_monitor_inflight = None;
            for old in old_thumbs {
                self.enqueue_drop_image(old);
            }
            if let Some(old) = old_monitor {
                self.enqueue_drop_image(old);
            }
        }
    }

    /// Lazily loads `.viva/assets_meta.json` and spawns background decode tasks for any media
    /// assets lacking a cached 16:9 poster thumbnail.
    pub(crate) fn refresh_asset_thumbnails(&mut self, cx: &mut Context<Self>) {
        self.ensure_assets_meta_loaded();
        let root = self.workspace.root.clone();

        let pending: Vec<MediaAssetEntry> = self
            .media_map
            .assets
            .values()
            .filter(|a| {
                !self.drawers_ui.asset_thumbs.contains_key(&a.asset_id)
                    && !self.drawers_ui.asset_thumb_inflight.contains(&a.asset_id)
            })
            .cloned()
            .collect();

        for asset in pending {
            let aid = asset.asset_id.clone();
            let media_path = asset.media_path.clone();
            let display_name = asset.display_name.clone();
            let duration_sec = asset.duration_sec;
            let job_root = root.clone();

            self.drawers_ui.asset_thumb_inflight.insert(aid.clone());

            cx.spawn(async move |this, cx| {
                let frame_root = job_root.clone();
                let render_img = cx
                    .background_executor()
                    .spawn(async move {
                        let rgba = generate_asset_thumbnail_frame(
                            &media_path,
                            &display_name,
                            duration_sec,
                            Some(&frame_root),
                            ASSET_THUMB_WIDTH,
                            ASSET_THUMB_HEIGHT,
                        );
                        rgba_frame_into_gpui_image(rgba)
                    })
                    .await;

                let _ = this.update(cx, |view, cx| {
                    if view.workspace.root == job_root {
                        view.drawers_ui.asset_thumb_inflight.remove(&aid);
                        if let Some(old) = view.drawers_ui.asset_thumbs.insert(aid, render_img) {
                            view.enqueue_drop_image(old);
                        }
                        cx.notify();
                    }
                });
            })
            .detach();
        }
    }

    pub(crate) fn toggle_asset_liked(&mut self, asset_id: &str, cx: &mut Context<Self>) {
        self.ensure_assets_meta_loaded();
        let entry = self
            .drawers_ui
            .assets_meta
            .entry(asset_id.to_string())
            .or_default();
        entry.liked = !entry.liked;
        save_assets_meta(&self.workspace.root, &self.drawers_ui.assets_meta);
        cx.notify();
    }

    pub(crate) fn set_source_monitor_in_point(&mut self, asset_id: &str, cx: &mut Context<Self>) {
        self.ensure_assets_meta_loaded();
        let cur = self.drawers_ui.source_monitor_time_sec.max(0.0);
        let entry = self
            .drawers_ui
            .assets_meta
            .entry(asset_id.to_string())
            .or_default();
        entry.in_sec = Some(cur);
        if let Some(out) = entry.out_sec
            && out <= cur + 0.05
        {
            entry.out_sec = None;
        }
        save_assets_meta(&self.workspace.root, &self.drawers_ui.assets_meta);
        cx.notify();
    }

    pub(crate) fn set_source_monitor_out_point(&mut self, asset_id: &str, cx: &mut Context<Self>) {
        self.ensure_assets_meta_loaded();
        let cur = self.drawers_ui.source_monitor_time_sec.max(0.0);
        let entry = self
            .drawers_ui
            .assets_meta
            .entry(asset_id.to_string())
            .or_default();
        entry.out_sec = Some(cur);
        if let Some(inp) = entry.in_sec
            && inp + 0.05 >= cur
        {
            entry.in_sec = None;
        }
        save_assets_meta(&self.workspace.root, &self.drawers_ui.assets_meta);
        cx.notify();
    }

    pub(crate) fn clear_source_monitor_io(&mut self, asset_id: &str, cx: &mut Context<Self>) {
        self.ensure_assets_meta_loaded();
        if let Some(entry) = self.drawers_ui.assets_meta.get_mut(asset_id) {
            entry.in_sec = None;
            entry.out_sec = None;
            save_assets_meta(&self.workspace.root, &self.drawers_ui.assets_meta);
        }
        cx.notify();
    }

    /// Opens `asset_id` inside the center Source Monitor surface (`CenterSurface::AssetPreview`),
    /// initializes the scrub position from any saved `in_sec`, and starts high-res frame decoding.
    pub(crate) fn open_asset_in_source_monitor(&mut self, asset_id: &str, cx: &mut Context<Self>) {
        self.ensure_assets_meta_loaded();
        let init_t = self
            .drawers_ui
            .assets_meta
            .get(asset_id)
            .and_then(|m| m.in_sec)
            .unwrap_or(0.0)
            .max(0.0);
        let max_dur = self
            .media_map
            .assets
            .get(asset_id)
            .map(|a| a.duration_sec.max(0.1))
            .unwrap_or(5.0);
        self.drawers_ui.active_center_surface = CenterSurface::AssetPreview {
            asset_id: asset_id.to_string(),
        };
        self.drawers_ui.source_monitor_time_sec = init_t.clamp(0.0, max_dur);
        self.drawers_ui.source_monitor_scrubbing = false;
        self.request_source_monitor_frame(asset_id, self.drawers_ui.source_monitor_time_sec, cx);
        cx.notify();
    }

    fn request_source_monitor_frame(
        &mut self,
        asset_id: &str,
        time_sec: f64,
        cx: &mut Context<Self>,
    ) {
        let bucket = (time_sec.max(0.0) * 10.0).round() as i64;
        if let Some((ref cur_id, cur_bucket, _)) = self.drawers_ui.source_monitor_frame
            && cur_id == asset_id
            && cur_bucket == bucket
        {
            return;
        }
        if let Some((ref inf_id, inf_bucket)) = self.drawers_ui.source_monitor_inflight
            && inf_id == asset_id
            && inf_bucket == bucket
        {
            return;
        }
        let Some(asset) = self.media_map.assets.get(asset_id).cloned() else {
            return;
        };

        let root = self.workspace.root.clone();
        let aid = asset.asset_id.clone();
        let media_path = asset.media_path.clone();
        let display_name = asset.display_name.clone();
        let target_t = (bucket as f64) / 10.0;

        self.drawers_ui.source_monitor_inflight = Some((aid.clone(), bucket));

        cx.spawn(async move |this, cx| {
            let job_root = root.clone();
            let render_img = cx
                .background_executor()
                .spawn(async move {
                    let rgba = generate_asset_frame_at_time(
                        &media_path,
                        &display_name,
                        target_t,
                        Some(&job_root),
                        SOURCE_MONITOR_WIDTH,
                        SOURCE_MONITOR_HEIGHT,
                    );
                    rgba_frame_into_gpui_image(rgba)
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                if view.workspace.root != root {
                    return;
                }
                if view.drawers_ui.source_monitor_inflight.as_ref() == Some(&(aid.clone(), bucket))
                {
                    view.drawers_ui.source_monitor_inflight = None;
                }
                let still_viewing_asset = matches!(
                    &view.drawers_ui.active_center_surface,
                    CenterSurface::AssetPreview { asset_id: active } if active == &aid
                );
                if still_viewing_asset {
                    if let Some((_, _, old)) = view
                        .drawers_ui
                        .source_monitor_frame
                        .replace((aid, bucket, render_img))
                    {
                        view.enqueue_drop_image(old);
                    }
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn seek_source_monitor_from_x(
        &mut self,
        asset_id: &str,
        duration_sec: f64,
        mouse_x: f32,
        cx: &mut Context<Self>,
    ) {
        let bounds = *self.drawers_ui.source_monitor_scrub_bounds.lock();
        let Some(b) = bounds else {
            return;
        };
        let width = f32::from(b.size.width).max(1.0);
        let ratio = ((mouse_x - f32::from(b.origin.x)) / width).clamp(0.0, 1.0) as f64;
        let next_t = ratio * duration_sec.max(0.1);
        self.drawers_ui.source_monitor_time_sec = next_t;
        self.request_source_monitor_frame(asset_id, next_t, cx);
        cx.notify();
    }

    /// Imports files dropped from Finder (`ExternalPaths`) into the project media library only
    /// (without appending clips onto the timeline).
    pub(crate) fn import_external_media_paths(
        &mut self,
        paths: &[PathBuf],
        cx: &mut Context<Self>,
    ) {
        let supported: Vec<&PathBuf> = paths
            .iter()
            .filter(|p| p.is_file() && is_supported_media_file(p))
            .collect();
        if supported.is_empty() {
            self.status_banner = t!("drawers.assets.import_unsupported").into_owned();
            cx.notify();
            return;
        }

        let mut imported_names: Vec<String> = Vec::new();
        for path in supported {
            match import_local_media_to_library_only(
                &self.workspace.root,
                &mut self.media_map,
                path,
            ) {
                Ok(entry) => {
                    imported_names.push(entry.display_name);
                }
                Err(err) => {
                    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("media");
                    self.status_banner =
                        t!("drawers.assets.import_failed", name = name, error = err).into_owned();
                }
            }
        }

        if !imported_names.is_empty() {
            self.status_banner = if imported_names.len() == 1 {
                t!(
                    "drawers.assets.import_library_success",
                    name = imported_names[0].as_str()
                )
                .into_owned()
            } else {
                t!(
                    "drawers.assets.import_library_count",
                    count = imported_names.len()
                )
                .into_owned()
            };
            self.sync_current_revision_media_map_snapshot();
            self.refresh_asset_thumbnails(cx);
        }
        cx.notify();
    }

    fn ensure_assets_search_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::Entity<InputState> {
        if let Some(existing) = self.drawers_ui.assets_input.clone() {
            return existing;
        }
        let placeholder = t!("drawers.assets.search_placeholder").into_owned();
        let input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
        let focus_handle = input.read(cx).focus_handle(cx);
        let sub = cx.subscribe(&input, |this, state, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                this.drawers_ui.assets_search_query = state.read(cx).value().to_string();
                cx.notify();
            }
        });
        self.drawers_ui.assets_input = Some(input.clone());
        self.drawers_ui.assets_input_sub = Some(sub);
        self.drawers_ui.assets_input_focus = Some(focus_handle);
        input
    }

    /// Renders the Assets drawer (`Media library`).
    pub(crate) fn render_assets_drawer(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        self.ensure_assets_meta_loaded();
        let has_missing_thumb = self.media_map.assets.keys().any(|id| {
            !self.drawers_ui.asset_thumbs.contains_key(id)
                && !self.drawers_ui.asset_thumb_inflight.contains(id)
        });
        if has_missing_thumb {
            self.refresh_asset_thumbnails(cx);
        }

        let input_entity = self.ensure_assets_search_input(window, cx);
        let theme = cx.viva_theme().clone();
        let asset_count = self.media_map.assets.len();
        let query = self.drawers_ui.assets_search_query.clone();
        let only_liked = self.drawers_ui.assets_only_liked;
        let meta_map = self.drawers_ui.assets_meta.clone();
        let thumbs_map = self.drawers_ui.asset_thumbs.clone();
        let previewing_asset_id = match &self.drawers_ui.active_center_surface {
            CenterSurface::AssetPreview { asset_id } => Some(asset_id.clone()),
            _ => None,
        };

        let liked_count = self
            .media_map
            .assets
            .keys()
            .filter(|id| meta_map.get(*id).is_some_and(|m| m.liked))
            .count();

        let mut filtered_assets: Vec<MediaAssetEntry> = self
            .media_map
            .assets
            .values()
            .filter(|asset| asset_matches_query(asset, &query))
            .filter(|asset| !only_liked || meta_map.get(&asset.asset_id).is_some_and(|m| m.liked))
            .cloned()
            .collect();

        // Sort liked assets to top, then deterministic case-insensitive name + asset_id.
        filtered_assets.sort_by(|a, b| {
            let a_liked = meta_map.get(&a.asset_id).is_some_and(|m| m.liked);
            let b_liked = meta_map.get(&b.asset_id).is_some_and(|m| m.liked);
            b_liked
                .cmp(&a_liked)
                .then_with(|| {
                    a.display_name
                        .to_ascii_lowercase()
                        .cmp(&b.display_name.to_ascii_lowercase())
                })
                .then_with(|| a.asset_id.cmp(&b.asset_id))
        });

        let shown_count = filtered_assets.len();
        let view_mode = self.drawers_ui.asset_view_mode;
        let is_drag_over = self.drawers_ui.asset_drag_over;
        let scroll_handle = self.drawers_ui.assets_scroll_handle.clone();

        let subtitle = if query.trim().is_empty() && !only_liked {
            asset_count_label(asset_count)
        } else {
            t!(
                "drawers.assets.match_count",
                shown = shown_count,
                total = asset_count
            )
            .into_owned()
        };

        let header = PanelHeader::new(t!("drawers.assets.title").into_owned())
            .subtitle(subtitle)
            .icon(CompIconName::Folder)
            .action(
                IconButton::new("drawer-assets-view-list", CompIconName::LayoutList)
                    .size(ButtonSize::Sm)
                    .icon_size(IconSize::Sm)
                    .variant(ButtonVariant::Ghost)
                    .selected(view_mode == AssetViewMode::List)
                    .tooltip(t!("drawers.assets.view_list").into_owned())
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.drawers_ui.asset_view_mode = AssetViewMode::List;
                        cx.notify();
                    })),
            )
            .action(
                IconButton::new("drawer-assets-view-grid", CompIconName::LayoutGrid)
                    .size(ButtonSize::Sm)
                    .icon_size(IconSize::Sm)
                    .variant(ButtonVariant::Ghost)
                    .selected(view_mode == AssetViewMode::Grid)
                    .tooltip(t!("drawers.assets.view_grid").into_owned())
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.drawers_ui.asset_view_mode = AssetViewMode::Grid;
                        cx.notify();
                    })),
            );

        let search_bar = div()
            .key_context("EffectSearch")
            .flex_shrink_0()
            .px(theme.spacing.sm)
            .pt(theme.spacing.sm)
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .on_key_down(|ev: &KeyDownEvent, _, cx| {
                let ks = &ev.keystroke;
                let mods = ks.modifiers;
                if !(mods.platform && matches!(ks.key.as_str(), "k" | "q" | "f"))
                    && (ks.key_char.is_none() || mods.platform || mods.control)
                {
                    // Keep printable characters propagating so macOS NSTextInputClient / GPUI IME
                    // delivers them to the focused `Input`; `handle_stage_key_down` is still
                    // shielded by `is_any_text_input_focused`.
                    cx.stop_propagation();
                }
            })
            .child(
                Input::new(&input_entity)
                    .prefix(lucide_icon(
                        IconName::Search,
                        IconSize::Sm,
                        theme.colors.text.tertiary,
                    ))
                    .cleanable(true),
            );

        let liked_filter_label = if liked_count > 0 {
            t!("drawers.assets.filter_liked_count", count = liked_count).into_owned()
        } else {
            t!("drawers.assets.filter_liked").into_owned()
        };

        let toolbar = div()
            .flex_shrink_0()
            .px(theme.spacing.sm)
            .py(theme.spacing.xs)
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.xs)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        Chip::new(
                            "drawer-assets-filter-all",
                            t!("drawers.assets.filter_all").into_owned(),
                        )
                        .selected(!only_liked)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.drawers_ui.assets_only_liked = false;
                            cx.notify();
                        })),
                    )
                    .child(
                        Chip::new("drawer-assets-filter-liked", liked_filter_label)
                            .icon(CompIconName::Star)
                            .selected(only_liked)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.drawers_ui.assets_only_liked =
                                    !this.drawers_ui.assets_only_liked;
                                cx.notify();
                            })),
                    ),
            )
            .child(
                Button::new("drawer-assets-import")
                    .label(t!("drawers.assets.import").into_owned())
                    .icon(CompIconName::Upload)
                    .variant(ButtonVariant::Primary)
                    .size(ButtonSize::Sm)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.import_local_media_via_dialog_library_only(cx);
                    })),
            );

        let body: gpui::AnyElement = if asset_count == 0 {
            div()
                .flex_1()
                .w_full()
                .p(theme.spacing.md)
                .flex()
                .flex_col()
                .child(
                    div()
                        .flex_1()
                        .w_full()
                        .rounded(theme.radii.lg)
                        .border_1()
                        .border_dashed()
                        .border_color(if is_drag_over {
                            theme.colors.accent
                        } else {
                            theme.colors.border.strong
                        })
                        .bg(if is_drag_over {
                            theme.colors.accent_muted
                        } else {
                            theme.colors.bg.canvas
                        })
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(
                            EmptyState::new(if is_drag_over {
                                t!("drawers.assets.drop_active").into_owned()
                            } else {
                                t!("drawers.assets.empty_title").into_owned()
                            })
                            .icon(CompIconName::FolderOpen)
                            .description(t!("drawers.assets.empty_description").into_owned())
                            .compact(true)
                            .action(
                                Button::new("drawer-assets-empty-import")
                                    .label(t!("drawers.assets.import").into_owned())
                                    .icon(CompIconName::Upload)
                                    .variant(ButtonVariant::Primary)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.import_local_media_via_dialog_library_only(cx);
                                    })),
                            ),
                        ),
                )
                .into_any_element()
        } else if shown_count == 0 {
            let input_for_clear = input_entity.clone();
            let empty_el = if only_liked && query.trim().is_empty() {
                EmptyState::new(t!("drawers.assets.empty_liked_title").into_owned())
                    .icon(CompIconName::Star)
                    .description(t!("drawers.assets.empty_liked_description").into_owned())
                    .compact(true)
                    .action(
                        Button::new("drawer-assets-show-all")
                            .label(t!("drawers.assets.show_all_assets").into_owned())
                            .variant(ButtonVariant::Secondary)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.drawers_ui.assets_only_liked = false;
                                cx.notify();
                            })),
                    )
            } else {
                EmptyState::new(t!("drawers.assets.no_matches_title").into_owned())
                    .icon(CompIconName::Search)
                    .description(t!("drawers.assets.no_matches_description").into_owned())
                    .compact(true)
                    .action(
                        Button::new("drawer-assets-clear-search")
                            .label(t!("drawers.assets.clear_search").into_owned())
                            .variant(ButtonVariant::Secondary)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.drawers_ui.assets_search_query.clear();
                                this.drawers_ui.assets_only_liked = false;
                                input_for_clear.update(cx, |s, cx| {
                                    s.set_value(String::new(), window, cx);
                                });
                                cx.notify();
                            })),
                    )
            };
            div()
                .flex_1()
                .min_h_0()
                .w_full()
                .flex()
                .flex_col()
                .child(search_bar)
                .child(toolbar)
                .child(empty_el)
                .into_any_element()
        } else {
            let mut scroll = div()
                .id("drawer-assets-scroll")
                .flex_1()
                .min_h_0()
                .w_full()
                .overflow_y_scroll()
                .track_scroll(&scroll_handle)
                .p(theme.spacing.sm)
                .flex()
                .flex_col()
                .gap(theme.spacing.xs);

            match view_mode {
                AssetViewMode::List => {
                    for asset in &filtered_assets {
                        let meta = meta_map.get(&asset.asset_id).cloned().unwrap_or_default();
                        let thumb = thumbs_map.get(&asset.asset_id).cloned();
                        let is_previewing =
                            previewing_asset_id.as_deref() == Some(asset.asset_id.as_str());
                        scroll = scroll.child(render_asset_list_row(
                            asset,
                            &meta,
                            thumb,
                            is_previewing,
                            &theme,
                            cx,
                        ));
                    }
                }
                AssetViewMode::Grid => {
                    for pair in filtered_assets.chunks(2) {
                        let left_meta =
                            meta_map.get(&pair[0].asset_id).cloned().unwrap_or_default();
                        let left_thumb = thumbs_map.get(&pair[0].asset_id).cloned();
                        let left_prev =
                            previewing_asset_id.as_deref() == Some(pair[0].asset_id.as_str());
                        let mut row = div()
                            .w_full()
                            .flex_shrink_0()
                            .flex()
                            .gap(theme.spacing.sm)
                            .child(render_asset_grid_card(
                                &pair[0], &left_meta, left_thumb, left_prev, &theme, cx,
                            ));
                        row = match pair.get(1) {
                            Some(right) => {
                                let right_meta =
                                    meta_map.get(&right.asset_id).cloned().unwrap_or_default();
                                let right_thumb = thumbs_map.get(&right.asset_id).cloned();
                                let right_prev =
                                    previewing_asset_id.as_deref() == Some(right.asset_id.as_str());
                                row.child(render_asset_grid_card(
                                    right,
                                    &right_meta,
                                    right_thumb,
                                    right_prev,
                                    &theme,
                                    cx,
                                ))
                            }
                            None => row.child(div().flex_1()),
                        };
                        scroll = scroll.child(row);
                    }
                }
            }

            let list_el: gpui::AnyElement = scroll.into_any_element();

            div()
                .flex_1()
                .min_h_0()
                .w_full()
                .flex()
                .flex_col()
                .child(search_bar)
                .child(toolbar)
                .child(list_el)
                .when(is_drag_over, |el| {
                    el.border_2().border_color(theme.colors.accent)
                })
                .into_any_element()
        };

        div()
            .id("drawer-assets-root")
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.colors.bg.sidebar)
            .can_drop(|value, _, _| value.is::<ExternalPaths>())
            .on_drag_move::<ExternalPaths>(cx.listener(|this, _ev, _window, cx| {
                if !this.drawers_ui.asset_drag_over {
                    this.drawers_ui.asset_drag_over = true;
                    cx.notify();
                }
            }))
            .on_mouse_move(cx.listener(|this, _ev, _window, cx| {
                if this.drawers_ui.asset_drag_over {
                    this.drawers_ui.asset_drag_over = false;
                    cx.notify();
                }
            }))
            .on_drop::<ExternalPaths>(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                this.drawers_ui.asset_drag_over = false;
                this.import_external_media_paths(&paths.0, cx);
            }))
            .child(header)
            .child(body)
    }

    /// Renders the interactive center Source Monitor surface for previewing an asset, setting
    /// persistent In/Out range marks, and inserting the clip at `self.playhead_sec`.
    #[allow(dead_code)]
    pub(crate) fn render_source_monitor_surface(
        &mut self,
        asset_id: &str,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        self.ensure_assets_meta_loaded();
        let theme = cx.viva_theme().clone();

        let Some(asset) = self.media_map.assets.get(asset_id).cloned() else {
            return div()
                .id("center-source-monitor-missing")
                .size_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .bg(theme.colors.bg.canvas)
                .child(
                    EmptyState::new(t!("drawers.source_monitor.missing_title").into_owned())
                        .icon(CompIconName::Film)
                        .description(t!("drawers.source_monitor.missing_description").into_owned())
                        .action(
                            Button::new("source-monitor-missing-back")
                                .label(
                                    t!("drawers.source_monitor.back_to_composition").into_owned(),
                                )
                                .icon(CompIconName::ArrowLeft)
                                .variant(ButtonVariant::Primary)
                                .size(ButtonSize::Sm)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.drawers_ui.active_center_surface =
                                        CenterSurface::Composition;
                                    cx.notify();
                                })),
                        ),
                );
        };

        let duration_sec = if asset.duration_sec.is_finite() && asset.duration_sec > 0.05 {
            asset.duration_sec
        } else {
            5.0
        };
        let cur_t = self
            .drawers_ui
            .source_monitor_time_sec
            .clamp(0.0, duration_sec);
        self.drawers_ui.source_monitor_time_sec = cur_t;
        self.request_source_monitor_frame(asset_id, cur_t, cx);

        let kind = classify_asset_kind(&asset.media_path, &asset.display_name);
        let accent = asset_kind_color(kind, &theme);
        let meta = self
            .drawers_ui
            .assets_meta
            .get(asset_id)
            .cloned()
            .unwrap_or_default();
        let liked = meta.liked;
        let in_sec = meta.in_sec.map(|v| v.clamp(0.0, duration_sec));
        let out_sec = meta.out_sec.map(|v| v.clamp(0.0, duration_sec));
        let has_io = in_sec.is_some() || out_sec.is_some();

        let preview_frame: Option<Arc<RenderImage>> = self
            .drawers_ui
            .source_monitor_frame
            .as_ref()
            .filter(|(id, _, _)| id == asset_id)
            .map(|(_, _, img_arc)| Arc::clone(img_arc))
            .or_else(|| self.drawers_ui.asset_thumbs.get(asset_id).cloned());

        let meta_detail = asset_meta_text(&asset, kind);
        let range_overlay_label = match (in_sec, out_sec) {
            (Some(i), Some(o)) => t!(
                "drawers.source_monitor.range_label",
                in_time = format_timecode_tenths(i),
                out_time = format_timecode_tenths(o)
            )
            .into_owned(),
            (Some(i), None) => t!(
                "drawers.source_monitor.in_label",
                time = format_timecode_tenths(i)
            )
            .into_owned(),
            (None, Some(o)) => t!(
                "drawers.source_monitor.out_label",
                time = format_timecode_tenths(o)
            )
            .into_owned(),
            (None, None) => t!(
                "drawers.source_monitor.full_clip_label",
                duration = format_duration_compact(duration_sec)
            )
            .into_owned(),
        };

        let aid_like = asset_id.to_string();
        let aid_insert_top = asset_id.to_string();
        let aid_insert_bottom = asset_id.to_string();
        let aid_in = asset_id.to_string();
        let aid_out = asset_id.to_string();
        let aid_clear = asset_id.to_string();
        let aid_scrub_down = asset_id.to_string();
        let aid_scrub_move = asset_id.to_string();
        let aid_key = asset_id.to_string();
        let scrub_bounds_slot = Arc::clone(&self.drawers_ui.source_monitor_scrub_bounds);

        let top_bar = div()
            .id("source-monitor-top-bar")
            .flex_shrink_0()
            .w_full()
            .px(theme.spacing.md)
            .py(theme.spacing.sm)
            .bg(theme.colors.bg.panel)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.sm)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.sm)
                    .child(
                        Button::new("source-monitor-back")
                            .label(t!("drawers.source_monitor.back_to_composition").into_owned())
                            .icon(CompIconName::ArrowLeft)
                            .variant(ButtonVariant::Ghost)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.drawers_ui.active_center_surface = CenterSurface::Composition;
                                cx.notify();
                            })),
                    )
                    .child(lucide_icon(kind.icon(), IconSize::Md, accent))
                    .child(
                        div()
                            .min_w_0()
                            .truncate()
                            .text_size(theme.typography.label)
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.colors.text.primary)
                            .child(SharedString::from(asset.display_name.clone())),
                    )
                    .child(Badge::new(meta_detail).variant(BadgeVariant::Neutral)),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .child(
                        div()
                            .id("source-monitor-like-toggle")
                            .p(theme.spacing.sm)
                            .rounded(theme.radii.md)
                            .cursor_pointer()
                            .bg(if liked {
                                theme.colors.warning_muted
                            } else {
                                theme.colors.bg.elevated
                            })
                            .border_1()
                            .border_color(if liked {
                                theme.colors.warning
                            } else {
                                theme.colors.border.subtle
                            })
                            .hover(|s| s.bg(theme.colors.bg.hover))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.toggle_asset_liked(&aid_like, cx);
                            }))
                            .child(lucide_icon(
                                IconName::Star,
                                IconSize::Sm,
                                if liked {
                                    theme.colors.warning
                                } else {
                                    theme.colors.text.secondary
                                },
                            )),
                    )
                    .child(
                        Button::new("source-monitor-insert-top")
                            .label(t!("drawers.source_monitor.insert_at_playhead").into_owned())
                            .icon(CompIconName::Plus)
                            .variant(ButtonVariant::Primary)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.insert_asset_at_playhead(&aid_insert_top, in_sec, out_sec, cx);
                            })),
                    ),
            );

        let stage_canvas = div()
            .id("source-monitor-stage")
            .relative()
            .flex_1()
            .min_h_0()
            .w_full()
            .p(theme.spacing.md)
            .bg(theme.colors.bg.stage)
            .flex()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .child(match preview_frame {
                Some(image) => img(image)
                    .size_full()
                    .object_fit(ObjectFit::Contain)
                    .into_any_element(),
                None => div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(theme.spacing.sm)
                    .child(lucide_icon(kind.icon(), IconSize::Lg, accent))
                    .into_any_element(),
            })
            .child(
                div()
                    .id("source-monitor-range-pill")
                    .absolute()
                    .top(theme.spacing.md)
                    .right(theme.spacing.md)
                    .px(theme.spacing.sm)
                    .py(theme.spacing.xs)
                    .rounded(theme.radii.md)
                    .bg(theme.colors.bg.panel.opacity(0.86))
                    .border_1()
                    .border_color(if has_io {
                        theme.colors.accent
                    } else {
                        theme.colors.border.subtle
                    })
                    .font_family("Menlo")
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.primary)
                    .child(SharedString::from(range_overlay_label)),
            );

        let cur_ratio = (cur_t / duration_sec).clamp(0.0, 1.0) as f32;
        let range_start_ratio = (in_sec.unwrap_or(0.0) / duration_sec).clamp(0.0, 1.0) as f32;
        let range_end_ratio = (out_sec.unwrap_or(duration_sec) / duration_sec)
            .clamp(range_start_ratio as f64, 1.0) as f32;
        let range_width_ratio = (range_end_ratio - range_start_ratio).max(0.0);

        let timecode_readout = format!(
            "{} / {}",
            format_timecode_tenths(cur_t),
            format_timecode_tenths(duration_sec)
        );

        let scrub_bar = div()
            .id("source-monitor-scrub-panel")
            .flex_shrink_0()
            .w_full()
            .px(theme.spacing.md)
            .py(theme.spacing.sm)
            .bg(theme.colors.bg.panel)
            .border_t_1()
            .border_color(theme.colors.border.subtle)
            .flex()
            .flex_col()
            .gap(theme.spacing.sm)
            .child(
                div()
                    .w_full()
                    .on_children_prepainted(move |bounds_list, _, _| {
                        if let Some(first) = bounds_list.first().copied() {
                            *scrub_bounds_slot.lock() = Some(first);
                        }
                    })
                    .child(
                        div()
                            .id("source-monitor-scrub-track")
                            .relative()
                            .w_full()
                            .h(px(SCRUB_TRACK_HEIGHT_PX))
                            .flex()
                            .items_center()
                            .cursor(CursorStyle::ResizeLeftRight)
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                    this.drawers_ui.source_monitor_scrubbing = true;
                                    this.seek_source_monitor_from_x(
                                        &aid_scrub_down,
                                        duration_sec,
                                        f32::from(ev.position.x),
                                        cx,
                                    );
                                    cx.stop_propagation();
                                }),
                            )
                            .on_mouse_move(cx.listener(move |this, ev: &MouseMoveEvent, _, cx| {
                                if this.drawers_ui.source_monitor_scrubbing {
                                    if ev.pressed_button == Some(MouseButton::Left) {
                                        this.seek_source_monitor_from_x(
                                            &aid_scrub_move,
                                            duration_sec,
                                            f32::from(ev.position.x),
                                            cx,
                                        );
                                    } else {
                                        this.drawers_ui.source_monitor_scrubbing = false;
                                    }
                                }
                            }))
                            .on_mouse_up(
                                MouseButton::Left,
                                cx.listener(|this, _: &MouseUpEvent, _, _| {
                                    this.drawers_ui.source_monitor_scrubbing = false;
                                }),
                            )
                            // Base track rail
                            .child(
                                div()
                                    .relative()
                                    .w_full()
                                    .h(px(SCRUB_BAR_THICKNESS_PX))
                                    .rounded(theme.radii.full)
                                    .bg(theme.colors.bg.elevated)
                                    .border_1()
                                    .border_color(theme.colors.border.subtle)
                                    .overflow_hidden()
                                    // Highlighted [in_sec..out_sec] sub-range bar
                                    .when(has_io && range_width_ratio > 0.0, |rail| {
                                        rail.child(
                                            div()
                                                .absolute()
                                                .top_0()
                                                .bottom_0()
                                                .left(gpui::relative(range_start_ratio))
                                                .w(gpui::relative(range_width_ratio))
                                                .bg(theme.colors.accent.opacity(0.55)),
                                        )
                                    }),
                            )
                            // In point tick marker
                            .when_some(in_sec, |track, _| {
                                track.child(
                                    div()
                                        .absolute()
                                        .top(theme.spacing.sm)
                                        .bottom(theme.spacing.sm)
                                        .left(gpui::relative(range_start_ratio))
                                        .w(px(SCRUB_MARKER_WIDTH_PX))
                                        .rounded(theme.radii.sm)
                                        .bg(theme.colors.success),
                                )
                            })
                            // Out point tick marker
                            .when_some(out_sec, |track, _| {
                                track.child(
                                    div()
                                        .absolute()
                                        .top(theme.spacing.sm)
                                        .bottom(theme.spacing.sm)
                                        .left(gpui::relative(range_end_ratio))
                                        .w(px(SCRUB_MARKER_WIDTH_PX))
                                        .rounded(theme.radii.sm)
                                        .bg(theme.colors.warning),
                                )
                            })
                            // Playhead needle
                            .child(
                                div()
                                    .absolute()
                                    .top(theme.spacing.xs)
                                    .bottom(theme.spacing.xs)
                                    .left(gpui::relative(cur_ratio))
                                    .w(px(SCRUB_MARKER_WIDTH_PX))
                                    .rounded(theme.radii.full)
                                    .bg(theme.colors.accent),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(theme.spacing.sm)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.md)
                            .child(
                                div()
                                    .font_family("Menlo")
                                    .text_size(theme.typography.label)
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.colors.text.primary)
                                    .child(SharedString::from(timecode_readout)),
                            )
                            .child(
                                div()
                                    .text_size(theme.typography.caption)
                                    .text_color(theme.colors.text.tertiary)
                                    .child(t!("drawers.source_monitor.scrub_hint").into_owned()),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(
                                Button::new("source-monitor-set-in")
                                    .label(t!("drawers.source_monitor.set_in").into_owned())
                                    .variant(ButtonVariant::Secondary)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.set_source_monitor_in_point(&aid_in, cx);
                                    })),
                            )
                            .child(
                                Button::new("source-monitor-set-out")
                                    .label(t!("drawers.source_monitor.set_out").into_owned())
                                    .variant(ButtonVariant::Secondary)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.set_source_monitor_out_point(&aid_out, cx);
                                    })),
                            )
                            .child(
                                Button::new("source-monitor-clear-io")
                                    .label(t!("drawers.source_monitor.clear_io").into_owned())
                                    .icon(CompIconName::RotateCcw)
                                    .variant(ButtonVariant::Ghost)
                                    .size(ButtonSize::Sm)
                                    .disabled(!has_io)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.clear_source_monitor_io(&aid_clear, cx);
                                    })),
                            )
                            .child(
                                Button::new("source-monitor-insert-bottom")
                                    .label(
                                        t!("drawers.source_monitor.insert_at_playhead")
                                            .into_owned(),
                                    )
                                    .icon(CompIconName::Plus)
                                    .variant(ButtonVariant::Primary)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.insert_asset_at_playhead(
                                            &aid_insert_bottom,
                                            in_sec,
                                            out_sec,
                                            cx,
                                        );
                                    })),
                            ),
                    ),
            );

        div()
            .id("center-source-monitor-surface")
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.colors.bg.stage)
            .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, _, cx| {
                let mods = ev.keystroke.modifiers;
                if mods.platform || mods.control || mods.alt {
                    return;
                }
                match ev.keystroke.key.as_str() {
                    "i" => {
                        this.set_source_monitor_in_point(&aid_key, cx);
                        cx.stop_propagation();
                    }
                    "o" => {
                        this.set_source_monitor_out_point(&aid_key, cx);
                        cx.stop_propagation();
                    }
                    "escape" => {
                        this.drawers_ui.active_center_surface = CenterSurface::Composition;
                        cx.notify();
                        cx.stop_propagation();
                    }
                    _ => {}
                }
            }))
            .child(top_bar)
            .child(stage_canvas)
            .child(scrub_bar)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    use viva_coreai::MediaMap;
    use viva_timeline::TimelineDocument;

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("viva-assets-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn assets_meta_load_save_roundtrip() {
        let root = make_temp_dir("meta-rt");
        assert!(load_assets_meta(&root).is_empty());

        let mut meta = HashMap::new();
        meta.insert(
            "local-shot-a".to_string(),
            AssetUiMeta {
                liked: true,
                in_sec: Some(1.25),
                out_sec: Some(4.75),
            },
        );
        meta.insert(
            "local-bgm".to_string(),
            AssetUiMeta {
                liked: false,
                in_sec: Some(0.5),
                out_sec: None,
            },
        );

        save_assets_meta(&root, &meta);
        assert!(assets_meta_path(&root).is_file());

        let loaded = load_assets_meta(&root);
        assert_eq!(loaded, meta);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_local_media_to_library_only_registers_without_modifying_timeline() {
        let root = make_temp_dir("lib-only");
        let src_png = root.join("sample-cover.png");
        let img_buf = image::RgbaImage::from_pixel(32, 18, image::Rgba([40, 120, 220, 255]));
        img_buf.save(&src_png).expect("save sample png");

        let mut map = MediaMap::default();
        let doc = TimelineDocument::default_demo("Library Only Test");
        let clips_before: usize = doc.tracks.iter().map(|t| t.clips.len()).sum();

        let entry = import_local_media_to_library_only(&root, &mut map, &src_png)
            .expect("library-only import should succeed");
        assert_eq!(entry.display_name, "sample-cover.png");
        assert_eq!(entry.width, Some(32));
        assert_eq!(entry.height, Some(18));
        assert_eq!(entry.media_path, "@project/media/sample-cover.png");
        assert!(root.join("media/sample-cover.png").is_file());
        assert!(root.join(".viva/media-map.json").is_file());
        assert!(map.assets.contains_key(&entry.asset_id));

        // TimelineDocument was not passed in or mutated
        let clips_after: usize = doc.tracks.iter().map(|t| t.clips.len()).sum();
        assert_eq!(clips_before, clips_after);

        // Unsupported file extension is rejected cleanly
        let bad_txt = root.join("notes.txt");
        std::fs::write(&bad_txt, "not media").unwrap();
        assert!(import_local_media_to_library_only(&root, &mut map, &bad_txt).is_err());

        // Real image thumbnail decode succeeds with non-empty RGBA buffer
        let thumb = generate_asset_thumbnail_frame(
            &entry.media_path,
            &entry.display_name,
            entry.duration_sec,
            Some(&root),
            320,
            180,
        );
        assert!(thumb.width > 0 && thumb.height > 0);
        assert_eq!(
            thumb.data.len(),
            (thumb.width as usize) * (thumb.height as usize) * 4
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn placeholder_thumbnails_are_non_blank_for_audio_and_missing_files() {
        for (path, name) in [
            ("@project/media/missing-video.mp4", "missing-video.mp4"),
            ("@project/media/missing-audio.wav", "missing-audio.wav"),
            ("@project/media/missing-image.png", "missing-image.png"),
        ] {
            let frame = generate_asset_thumbnail_frame(path, name, 6.0, None, 320, 180);
            assert_eq!(frame.width, 320);
            assert_eq!(frame.height, 180);
            assert_eq!(frame.data.len(), 320 * 180 * 4);
            let has_variation = frame
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .any(|px| px[0] != px[2] || px[1] > 40);
            assert!(
                has_variation,
                "placeholder for {name} should have visible detail"
            );
        }
    }

    #[test]
    fn insert_media_clip_at_time_honors_source_monitor_in_out_marks() {
        let mut doc = TimelineDocument::default_demo("Source Monitor Insert");
        let asset = MediaAssetEntry {
            asset_id: "local-broll".into(),
            display_name: "broll.mp4".into(),
            media_path: "@project/media/broll.mp4".into(),
            duration_sec: 12.0,
            width: Some(1920),
            height: Some(1080),
            words: vec![],
            analyzed_spans: vec![],
            issued_receipts: std::collections::HashSet::new(),
        };

        let clip_id = crate::browser_view::insert_media_clip_at_time(
            &mut doc,
            &asset,
            2.0,
            Some(1.5),
            Some(4.0),
        )
        .expect("insert clip with in/out");

        let inserted = doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == clip_id)
            .expect("inserted clip present");
        assert!((inserted.duration - 2.5).abs() < 1e-6);
        match &inserted.kind {
            viva_timeline::ClipKind::Video {
                src, media_start, ..
            } => {
                assert_eq!(src, "@project/media/broll.mp4");
                assert!((*media_start - 1.5).abs() < 1e-6);
            }
            other => panic!("expected Video clip, got {other:?}"),
        }
    }
}
