//! Semantic theme token mappings and structural geometry constants for `ui::timeline`.
//!
//! All colors, typography, spacing, radii, and icon sizes flow strictly from `ui::theme`.
//! Structural pixel dimensions (track row height, header width, ruler height, etc.) are
//! isolated here as documented constants rather than scattered inline literals.

use gpui::{Hsla, Pixels};

use crate::ui::chat::ChangeKind;
use crate::ui::components::{Icon, IconName, IconSize};
use crate::ui::theme::{VivaTheme, composite_over, contrast_ratio, readable_on};
use crate::ui::timeline::state::TrackColorCategory;

/// Subtle vertical divider width between toolbar icon groups and tick hairlines.
pub const TOOLBAR_DIVIDER_W_PX: f32 = 1.0;
/// Precision timecode ruler height.
pub const RULER_HEIGHT_PX: f32 = 32.0;
/// Sticky left track header column width (flush studio header).
pub const TRACK_HEADER_WIDTH_PX: f32 = 192.0;
/// Track lane row height.
pub const LANE_HEIGHT_PX: f32 = 36.0;
/// Alias for track lane row height used by cross-track vertical drag math.
pub const LANE_ROW_HEIGHT_PX: f32 = LANE_HEIGHT_PX;
/// Fixed visual height of a clip card inside its `36px` track lane.
pub const CLIP_CARD_HEIGHT_PX: f32 = 30.0;
/// Vertical offset of a clip card inside its track lane.
pub const CLIP_TOP_PX: f32 = 3.0;
/// Crisp top category accent bar thickness on every clip card.
pub const CLIP_ACCENT_BAR_PX: f32 = 3.0;
/// Wide trim handle width for clips wider than `42px`.
pub const CLIP_HANDLE_WIDE_PX: f32 = 8.0;
/// Cut-point transition badge height.
pub const TRANSITION_BADGE_SPAN_PX: f32 = 18.0;
/// Cut-point transition badge minimum width.
pub const TRANSITION_BADGE_MIN_W_PX: f32 = 22.0;
/// Cut-point transition badge maximum width.
pub const TRANSITION_BADGE_MAX_W_PX: f32 = 34.0;
/// Crisp razor-sharp vertical playhead line thickness.
pub const PLAYHEAD_WIDTH_PX: f32 = 1.5;
/// Top playhead cap width sitting on the timecode ruler.
pub const PLAYHEAD_CAP_W_PX: f32 = 10.0;
/// Top playhead cap vertical span sitting on the timecode ruler.
pub const PLAYHEAD_CAP_SPAN_PX: f32 = 7.0;
/// Major second tick height at bottom of timecode ruler.
pub const RULER_MAJOR_TICK_SPAN_PX: f32 = 6.0;
/// Minor half-second tick height at bottom of timecode ruler.
pub const RULER_MINOR_TICK_SPAN_PX: f32 = 3.0;
/// Bottom non-overlapping waveform band height inside audio/video clips.
pub const WAVEFORM_BAND_SPAN_PX: f32 = 11.0;
/// Maximum height of an individual fine-comb waveform peak bar.
pub const WAVEFORM_MAX_BAR_H_PX: f32 = 10.0;
/// Horizontal gap between consecutive `2px` waveform bars.
pub const WAVEFORM_GAP_PX: f32 = 1.0;
/// Leading vertical category color accent stripe on every track header row.
pub const TRACK_ACCENT_STRIPE_W_PX: f32 = 3.0;
/// Marker stem width on the timecode ruler.
pub const MARKER_LINE_WIDTH_PX: f32 = 1.5;
/// Marker flag pill maximum width on the timecode ruler.
pub const MARKER_FLAG_MAX_W_PX: f32 = 120.0;
/// Sleek bottom ducking indicator bar thickness.
pub const DUCK_MIN_H_PX: f32 = 3.0;
/// Minimum visual width of a segment in the collapsed simplified strip.
pub const STRIP_SEGMENT_MIN_W_PX: f32 = 3.0;
/// Diff highlight indicator stripe thickness on the ruler and track lanes.
pub const DIFF_STRIPE_HEIGHT_PX: f32 = 3.0;
/// Fallback ruler origin when prepaint bounds have not arrived yet.
pub const DEFAULT_FALLBACK_RULER_X_PX: f32 = 344.0;
/// Minimum horizontal clip card width for waveform rendering.
pub const WAVEFORM_MIN_CLIP_W_PX: f32 = 24.0;
/// Wide/narrow handle thresholds.
pub const CLIP_WIDE_THRESHOLD_PX: f32 = 42.0;
pub const CLIP_NARROW_THRESHOLD_PX: f32 = 20.0;
/// Ducking label visibility threshold.
pub const DUCK_LABEL_MIN_W_PX: f32 = 44.0;
/// Razor blade vertical cut-line thickness inside hovered clip.
pub const BLADE_LINE_WIDTH_PX: f32 = 1.5;
/// Vertical offset placing the blade `MM:SS:FF` pill cleanly above the hovered lane.
pub const BLADE_PILL_TOP_OFFSET_PX: f32 = 18.0;
/// Minimum width of the floating blade timestamp pill for clamping inside ruler bounds.
pub const BLADE_PILL_MIN_W_PX: f32 = 58.0;
/// Full-height magnetic snap alignment guide line thickness.
pub const SNAP_GUIDE_WIDTH_PX: f32 = 1.5;
/// Default magnetic snap capture threshold in pixels (`8.0px`).
pub const MAGNETIC_SNAP_THRESHOLD_PX: f32 = 8.0;
/// Width of the right-click clip context menu popover.
pub const CONTEXT_MENU_WIDTH_PX: f32 = 256.0;
/// Estimated height of the right-click clip context menu for viewport clamping.
pub const CONTEXT_MENU_ESTIMATED_HEIGHT_PX: f32 = 340.0;
/// Edge margin when clamping floating popovers inside the timeline container.
pub const CONTEXT_MENU_EDGE_MARGIN_PX: f32 = 6.0;
/// Line height step used to convert mouse-wheel line deltas into pixels.
pub const SCROLL_LINE_HEIGHT_PX: f32 = 18.0;
/// Minimum timeline horizontal zoom scale (`px/sec`, 0.25x of default `56.0`).
pub const TIMELINE_MIN_PX_PER_SEC: f32 = 14.0;
/// Maximum timeline horizontal zoom scale (`px/sec`, 4.0x of default `56.0`).
pub const TIMELINE_MAX_PX_PER_SEC: f32 = 224.0;

/// Renders any Lucide icon via `ui::components::Icon` constrained strictly to `VivaTheme` icon tokens.
pub fn lucide_icon(icon: IconName, size: Pixels, color: Hsla) -> Icon {
    let icon_size = if f32::from(size) >= 19.0 {
        IconSize::Lg
    } else if f32::from(size) >= 15.0 {
        IconSize::Md
    } else {
        IconSize::Sm
    };
    Icon::new(icon).size(icon_size).color(color)
}

/// Primary semantic track category accent color (video sapphire, audio emerald, text warm amber).
pub fn clip_accent_color(theme: &VivaTheme, category: TrackColorCategory) -> Hsla {
    match category {
        TrackColorCategory::Video => theme.colors.track.video,
        TrackColorCategory::Audio => theme.colors.track.audio,
        TrackColorCategory::Text => theme.colors.track.text,
    }
}

/// Base background color for a timeline clip by track category and hidden/disabled state.
///
/// Always alpha-composites over `theme.colors.bg.elevated` (or `bg.canvas` when disabled) so the
/// returned color is 100% opaque (`a == 1.0`), ensuring rich studio depth while preventing lane
/// grid lines underneath from bleeding through clip cards.
pub fn clip_bg_color(
    theme: &VivaTheme,
    category: TrackColorCategory,
    disabled: bool,
    is_selected: bool,
) -> Hsla {
    if disabled {
        return composite_over(theme.colors.bg.window.opacity(0.75), theme.colors.bg.canvas);
    }
    let accent = clip_accent_color(theme, category);
    let alpha = if theme.mode.is_dark() {
        if is_selected { 0.34 } else { 0.22 }
    } else if is_selected {
        0.26
    } else {
        0.16
    };
    composite_over(accent.opacity(alpha), theme.colors.bg.elevated)
}

/// Hover background color for a timeline clip.
pub fn clip_hover_bg_color(
    theme: &VivaTheme,
    category: TrackColorCategory,
    disabled: bool,
) -> Hsla {
    if disabled {
        return theme.colors.bg.hover;
    }
    let accent = clip_accent_color(theme, category);
    let alpha = if theme.mode.is_dark() { 0.30 } else { 0.22 };
    composite_over(accent.opacity(alpha), theme.colors.bg.elevated)
}

/// Foreground text color with guaranteed WCAG AA contrast on top of `bg`.
pub fn clip_fg_color(theme: &VivaTheme, bg: Hsla, disabled: bool) -> Hsla {
    if disabled {
        theme.colors.text.tertiary
    } else if contrast_ratio(theme.colors.text.primary, bg) >= 4.5 {
        theme.colors.text.primary
    } else {
        readable_on(bg)
    }
}

/// Border color for a timeline clip accounting for selection, agent diff, and category accent.
pub fn clip_border_color(
    theme: &VivaTheme,
    category: TrackColorCategory,
    is_selected: bool,
    change_kind: Option<ChangeKind>,
) -> Hsla {
    if is_selected {
        theme.colors.accent
    } else if let Some(kind) = change_kind {
        diff_colors(theme, kind).0
    } else {
        clip_accent_color(theme, category).opacity(0.45)
    }
}

/// Waveform bar color matching clip category accent and muted state.
pub fn waveform_color(theme: &VivaTheme, category: TrackColorCategory, muted: bool) -> Hsla {
    clip_accent_color(theme, category).opacity(if muted { 0.22 } else { 0.65 })
}

/// Semantic `(strong, muted)` color pair for a timeline change diff kind.
pub fn diff_colors(theme: &VivaTheme, kind: ChangeKind) -> (Hsla, Hsla) {
    match kind {
        ChangeKind::Added => (theme.colors.diff.added, theme.colors.diff.added_muted),
        ChangeKind::Removed => (theme.colors.diff.removed, theme.colors.diff.removed_muted),
        ChangeKind::Changed => (theme.colors.diff.changed, theme.colors.diff.changed_muted),
    }
}

/// Semantic marker color mapped strictly onto `VivaTheme` palette tokens.
pub fn marker_theme_color(theme: &VivaTheme, kind: &str) -> Hsla {
    match kind.to_ascii_lowercase().as_str() {
        "chapter" => theme.colors.warning,
        "beat" => theme.colors.accent,
        "todo" | "issue" => theme.colors.danger,
        "note" | "cue" => theme.colors.success,
        _ => theme.colors.info,
    }
}

/// Playhead color (high-contrast danger/red token across both light and dark modes).
#[inline]
pub fn playhead_color(theme: &VivaTheme) -> Hsla {
    theme.colors.danger
}

/// Compact indicator color for a track category accent stripe in sticky headers.
pub fn track_category_dot_color(theme: &VivaTheme, category: TrackColorCategory) -> Hsla {
    clip_accent_color(theme, category)
}
