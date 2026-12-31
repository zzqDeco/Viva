//! Semantic theme token mappings and structural geometry constants for `ui::timeline`.
//!
//! All colors, typography, spacing, radii, and icon sizes flow strictly from `ui::theme`.
//! Structural pixel dimensions (track row height, header width, ruler height, etc.) are
//! isolated here as documented constants rather than scattered inline literals.

use gpui::{Hsla, Pixels};

use crate::ui::chat::ChangeKind;
use crate::ui::components::{Icon, IconName, IconSize};
use crate::ui::theme::{VivaTheme, readable_on};
use crate::ui::timeline::state::TrackColorCategory;

/// Collapsed bottom strip total height (header bar + slim overview bar).
pub const COLLAPSED_STRIP_HEIGHT_PX: f32 = 52.0;
/// Subtle inset padding inside compact pills and tab switcher frame.
pub const COMPACT_INSET_PX: f32 = 2.0;
/// Shared bottom panel header height (Timeline ⇄ Transcript switch + controls).
pub const PANEL_HEADER_HEIGHT_PX: f32 = 32.0;
/// Expanded timeline action toolbar height.
pub const TOOLBAR_HEIGHT_PX: f32 = 34.0;
/// Subtle vertical divider dimensions between toolbar icon groups.
pub const TOOLBAR_DIVIDER_W_PX: f32 = 1.0;
pub const TOOLBAR_DIVIDER_H_PX: f32 = 14.0;
/// Timecode ruler height (top band for marker flags, bottom band for second ticks).
pub const RULER_HEIGHT_PX: f32 = 44.0;
/// Lower ruler band height holding second labels and vertical tick dividers.
pub const RULER_TICK_ROW_PX: f32 = 18.0;
/// Sticky left track header column width (inner card width).
pub const TRACK_HEADER_WIDTH_PX: f32 = 212.0;
/// Extra horizontal padding inside the sticky track header column container.
pub const TRACK_HEADER_COL_PAD_PX: f32 = 16.0;
/// Track lane row height (sized so 4 tracks fit cleanly inside 308px expanded height).
pub const LANE_HEIGHT_PX: f32 = 38.0;
/// Vertical offset of a clip card inside its track lane.
pub const CLIP_TOP_PX: f32 = 3.0;
/// Clip card height inside its track lane.
pub const CLIP_HEIGHT_PX: f32 = 32.0;
/// Wide trim handle width for clips wider than `42px`.
pub const CLIP_HANDLE_WIDE_PX: f32 = 10.0;
/// Narrow trim handle width for clips between `20px` and `42px`.
pub const CLIP_HANDLE_NARROW_PX: f32 = 4.0;
/// Vertical playhead line thickness.
pub const PLAYHEAD_WIDTH_PX: f32 = 2.0;
/// Marker stem width on the timecode ruler.
pub const MARKER_LINE_WIDTH_PX: f32 = 2.0;
/// Marker flag pill height on the timecode ruler.
pub const MARKER_FLAG_HEIGHT_PX: f32 = 18.0;
/// Marker flag pill maximum width on the timecode ruler.
pub const MARKER_FLAG_MAX_W_PX: f32 = 128.0;
/// Transition badge height inside a track lane.
pub const TRANSITION_BADGE_H_PX: f32 = 16.0;
/// Transition badge minimum width.
pub const TRANSITION_BADGE_MIN_W_PX: f32 = 20.0;
/// Ducking envelope strip height (slim bottom bar leaving clip titles unobstructed).
pub const DUCK_MIN_H_PX: f32 = 6.0;
pub const DUCK_ENV_BAR_H_PX: f32 = 4.0;
pub const DUCK_PILL_H_PX: f32 = 14.0;
/// Track header dot size.
pub const DUCK_MAX_H_PX: f32 = 16.0;
/// Waveform peak bar geometry.
pub const WAVEFORM_MAX_BAR_H_PX: f32 = 13.0;
pub const WAVEFORM_MIN_BAR_H_PX: f32 = 2.0;
pub const WAVEFORM_BAR_MIN_W_PX: f32 = 1.0;
pub const WAVEFORM_GAP_PX: f32 = 1.0;
pub const WAVEFORM_INSET_PX: f32 = 2.0;
/// Collapsed simplified overview strip bar height.
pub const STRIP_BAR_HEIGHT_PX: f32 = 12.0;
/// Minimum visual width of a segment in the collapsed simplified strip.
pub const STRIP_SEGMENT_MIN_W_PX: f32 = 3.0;
/// Diff highlight indicator stripe thickness on the ruler and track lanes.
pub const DIFF_STRIPE_HEIGHT_PX: f32 = 3.0;
/// Track header icon button square dimension (fits 14px Lucide icon comfortably).
pub const TRACK_TOGGLE_SIZE_PX: f32 = 22.0;
/// Clip inner border thickness when selected or highlighted.
pub const DEFAULT_FALLBACK_RULER_X_PX: f32 = 344.0;
/// Minimum horizontal clip card width for waveform rendering.
pub const WAVEFORM_MIN_CLIP_W_PX: f32 = 24.0;
/// Wide/narrow handle thresholds.
pub const CLIP_WIDE_THRESHOLD_PX: f32 = 42.0;
pub const CLIP_NARROW_THRESHOLD_PX: f32 = 20.0;
/// Ducking label visibility threshold.
pub const DUCK_LABEL_MIN_W_PX: f32 = 38.0;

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

/// Base background color for a timeline clip by track category and hidden/disabled state.
///
/// Always composites over `theme.colors.bg.canvas` so clip cards remain opaque and
/// background lane grid lines underneath never bleed through clip title text.
pub fn clip_bg_color(
    theme: &VivaTheme,
    category: TrackColorCategory,
    disabled: bool,
    is_selected: bool,
) -> Hsla {
    if disabled {
        return theme
            .colors
            .bg
            .canvas
            .blend(theme.colors.bg.elevated.opacity(0.65));
    }
    let base = match category {
        TrackColorCategory::Video => theme.colors.track.video,
        TrackColorCategory::Audio => theme.colors.track.audio,
        TrackColorCategory::Text => theme.colors.track.text,
    };
    if is_selected {
        base
    } else {
        theme.colors.bg.canvas.blend(base.opacity(0.88))
    }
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
    match category {
        TrackColorCategory::Video => theme.colors.track.video,
        TrackColorCategory::Audio => theme.colors.track.audio,
        TrackColorCategory::Text => theme.colors.track.text,
    }
}

/// Foreground text color with guaranteed WCAG contrast on top of `bg`.
pub fn clip_fg_color(theme: &VivaTheme, bg: Hsla, disabled: bool) -> Hsla {
    if disabled {
        theme.colors.text.tertiary
    } else {
        readable_on(bg)
    }
}

/// Border color for a timeline clip accounting for selection, agent diff, and default state.
pub fn clip_border_color(
    theme: &VivaTheme,
    is_selected: bool,
    change_kind: Option<ChangeKind>,
) -> Hsla {
    if is_selected {
        theme.colors.accent
    } else if let Some(kind) = change_kind {
        diff_colors(theme, kind).0
    } else {
        theme.colors.border.subtle
    }
}

/// Waveform bar color matching clip category and muted state.
pub fn waveform_color(
    theme: &VivaTheme,
    category: TrackColorCategory,
    muted: bool,
    bg: Hsla,
) -> Hsla {
    if muted {
        return theme.colors.text.tertiary.opacity(0.32);
    }
    match category {
        TrackColorCategory::Audio | TrackColorCategory::Video => readable_on(bg).opacity(0.38),
        TrackColorCategory::Text => theme.colors.text.tertiary.opacity(0.25),
    }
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

/// Compact indicator color for a track category dot in sticky headers.
pub fn track_category_dot_color(theme: &VivaTheme, category: TrackColorCategory) -> Hsla {
    match category {
        TrackColorCategory::Video => theme.colors.track.video,
        TrackColorCategory::Audio => theme.colors.track.audio,
        TrackColorCategory::Text => theme.colors.track.text,
    }
}
