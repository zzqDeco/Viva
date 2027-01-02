//! Window-selectable rich text element backed by `gpui::StyledText` and
//! `gpui_base::TextSelectionHandle`.
//!
//! Supports full drag selection across multiple chat messages (`⌘C` native copy via
//! `gpui_base::Root` / `TextSelectionLayer`), preserves custom `HighlightStyle` and
//! `font_family_overrides` (e.g. inline Menlo code spans, `[00:12]` timecode pills, `@clip:`
//! pills), and coexists cleanly with clickable inline ranges by only firing clicks when mouse
//! drag distance does not exceed [`CLICK_MAX_DRAG_DISTANCE_PX`].

use std::cell::{Cell, RefCell};
use std::ops::Range;
use std::rc::Rc;

use gpui::{
    App, BorderStyle, Bounds, Corners, CursorStyle, DispatchPhase, Edges, Element, ElementId,
    GlobalElementId, Hitbox, HitboxBehavior, Hsla, InspectorElementId, LayoutId, MouseButton,
    MouseDownEvent, MouseUpEvent, PaintQuad, Pixels, Point, SharedString, StyledText, Subscription,
    TextLayout, Window, transparent_black,
};
use gpui_base::{TextSelectionHandle, TextSelectionRegistration, TextSelectionRun};

use crate::ui::theme::ActiveVivaTheme;

/// Maximum pointer movement between mouse down and mouse up (in logical pixels) that still
/// qualifies as an inline link/pill click rather than a text-selection drag gesture.
const CLICK_MAX_DRAG_DISTANCE_PX: f32 = 5.0;

type RangeClickListener = Box<dyn Fn(usize, &mut Window, &mut App)>;
type MouseDownAnchor = Rc<Cell<Option<(Point<Pixels>, usize)>>>;

/// Selectable plain or styled text element participating in window-wide `TextSelection`.
pub struct SelectableRichText {
    id: ElementId,
    text: SharedString,
    styled_text: StyledText,
    selection_color: Option<Hsla>,
    clickable_ranges: Vec<Range<usize>>,
    click_listener: Option<RangeClickListener>,
}

impl SelectableRichText {
    /// Creates a selectable plain-text element that inherits its parent's text styling.
    pub fn plain(id: impl Into<ElementId>, text: impl Into<SharedString>) -> Self {
        let text = text.into();
        Self {
            id: id.into(),
            styled_text: StyledText::new(text.clone()),
            text,
            selection_color: None,
            clickable_ranges: Vec::new(),
            click_listener: None,
        }
    }

    /// Creates a selectable rich-text element backed by a pre-configured [`StyledText`]
    /// (preserving highlights and `font_family_overrides`).
    pub fn styled(
        id: impl Into<ElementId>,
        text: impl Into<SharedString>,
        styled_text: StyledText,
    ) -> Self {
        Self {
            id: id.into(),
            text: text.into(),
            styled_text,
            selection_color: None,
            clickable_ranges: Vec::new(),
            click_listener: None,
        }
    }

    /// Overrides the selection highlight background color (defaults to the active Viva theme's
    /// `colors.accent_muted` token).
    #[allow(dead_code)]
    pub fn selection_color(mut self, color: Hsla) -> Self {
        self.selection_color = Some(color);
        self
    }

    /// Registers clickable UTF-8 byte ranges within the text. Clicks only fire when pointer
    /// movement between mouse down and mouse up stays within [`CLICK_MAX_DRAG_DISTANCE_PX`], so
    /// dragging across links or pills selects text seamlessly without triggering navigation.
    pub fn on_click_ranges(
        mut self,
        ranges: Vec<Range<usize>>,
        listener: impl Fn(usize, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.clickable_ranges = ranges;
        self.click_listener = Some(Box::new(listener));
        self
    }
}

#[derive(Clone)]
pub struct SelectableRichTextShared {
    handle: TextSelectionHandle,
    last_projected_ranges: Rc<RefCell<Vec<Option<Range<usize>>>>>,
    mouse_down: MouseDownAnchor,
}

struct SelectableRichTextRetained {
    shared: SelectableRichTextShared,
    last_text: SharedString,
    _refresh: Subscription,
}

fn selection_quad_bounds(
    start: Point<Pixels>,
    end: Point<Pixels>,
    bounds: Bounds<Pixels>,
    line_height: Pixels,
) -> Vec<Bounds<Pixels>> {
    if start.y == end.y {
        return vec![Bounds::from_corners(
            start,
            Point::new(end.x, end.y + line_height),
        )];
    }

    let mut quads = vec![Bounds::from_corners(
        start,
        Point::new(bounds.right(), start.y + line_height),
    )];
    if end.y > start.y + line_height {
        quads.push(Bounds::from_corners(
            Point::new(bounds.left(), start.y + line_height),
            Point::new(bounds.right(), end.y),
        ));
    }
    quads.push(Bounds::from_corners(
        Point::new(bounds.left(), end.y),
        Point::new(end.x, end.y + line_height),
    ));
    quads
}

fn paint_selection_range(
    layout: &TextLayout,
    range: Range<usize>,
    color: Hsla,
    window: &mut Window,
) {
    let (Some(start), Some(end)) = (
        layout.position_for_index(range.start),
        layout.position_for_index(range.end),
    ) else {
        return;
    };
    for bounds in selection_quad_bounds(start, end, layout.bounds(), layout.line_height()) {
        window.paint_quad(PaintQuad {
            bounds,
            background: color.into(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
            border_color: transparent_black(),
            border_style: BorderStyle::default(),
        });
    }
}

impl Element for SelectableRichText {
    type RequestLayoutState = SelectableRichTextShared;
    type PrepaintState = Hitbox;

    fn id(&self) -> Option<ElementId> {
        Some(self.id.clone())
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let shared = window.with_element_state(
            global_id.expect("SelectableRichText requires a stable ElementId"),
            |retained: Option<SelectableRichTextRetained>, window| {
                let mut retained = retained.unwrap_or_else(|| {
                    let handle = TextSelectionHandle::new(self.text.to_string(), cx);
                    let refresh = handle.refresh_window_on_change(window, cx);
                    SelectableRichTextRetained {
                        shared: SelectableRichTextShared {
                            handle,
                            last_projected_ranges: Rc::new(RefCell::new(Vec::new())),
                            mouse_down: Rc::new(Cell::new(None)),
                        },
                        last_text: self.text.clone(),
                        _refresh: refresh,
                    }
                });
                if retained.last_text != self.text {
                    retained
                        .shared
                        .handle
                        .set_fallback_copy_text(self.text.to_string(), cx);
                    retained.last_text = self.text.clone();
                }
                (retained.shared.clone(), retained)
            },
        );
        let (layout_id, ()) = self
            .styled_text
            .request_layout(global_id, inspector_id, window, cx);
        (layout_id, shared)
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _state: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        self.styled_text
            .prepaint(global_id, inspector_id, bounds, &mut (), window, cx);
        window.insert_hitbox(bounds, HitboxBehavior::Normal)
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        state: &mut Self::RequestLayoutState,
        hitbox: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let registration = TextSelectionRegistration::new(hitbox.clone(), bounds)
            .with_text_bounds(vec![bounds])
            .with_rendered_element(&state.handle, window, cx)
            .in_paint_order();
        state.handle.register(registration, window, cx);

        let layout = self.styled_text.layout().clone();
        let projection = state.handle.update_runs(
            &[TextSelectionRun::new(
                self.text.clone(),
                layout.clone(),
                bounds,
            )],
            cx,
        );
        let next_ranges = projection.ranges().to_vec();
        if *state.last_projected_ranges.borrow() != next_ranges {
            *state.last_projected_ranges.borrow_mut() = next_ranges;
            window.refresh();
        }

        let sel_color = self
            .selection_color
            .unwrap_or_else(|| cx.viva_theme().colors.accent_muted);
        for range in projection.ranges().iter().flatten().cloned() {
            paint_selection_range(&layout, range, sel_color, window);
        }

        if hitbox.is_hovered(window) {
            let mouse_pos = window.mouse_position();
            let over_clickable = !self.clickable_ranges.is_empty()
                && layout
                    .index_for_position(mouse_pos)
                    .ok()
                    .is_some_and(|ix| self.clickable_ranges.iter().any(|r| r.contains(&ix)));
            let cursor = if over_clickable {
                CursorStyle::PointingHand
            } else {
                CursorStyle::IBeam
            };
            window.set_cursor_style(cursor, hitbox);
        }

        if let Some(click_listener) = self.click_listener.take()
            && !self.clickable_ranges.is_empty()
        {
            let clickable_ranges = std::mem::take(&mut self.clickable_ranges);
            let down_cell = Rc::clone(&state.mouse_down);
            let down_hitbox = hitbox.clone();
            let down_layout = layout.clone();
            window.on_mouse_event(move |event: &MouseDownEvent, phase, window, _| {
                if phase == DispatchPhase::Bubble && event.button == MouseButton::Left {
                    if down_hitbox.is_hovered(window)
                        && let Ok(ix) = down_layout.index_for_position(event.position)
                    {
                        down_cell.set(Some((event.position, ix)));
                    } else {
                        down_cell.set(None);
                    }
                }
            });

            let up_cell = Rc::clone(&state.mouse_down);
            let up_hitbox = hitbox.clone();
            let up_layout = layout;
            window.on_mouse_event(move |event: &MouseUpEvent, phase, window, cx| {
                if phase == DispatchPhase::Bubble && event.button == MouseButton::Left {
                    let Some((down_pos, down_ix)) = up_cell.take() else {
                        return;
                    };
                    if !up_hitbox.is_hovered(window) {
                        return;
                    }
                    let dx = f32::from(event.position.x) - f32::from(down_pos.x);
                    let dy = f32::from(event.position.y) - f32::from(down_pos.y);
                    if dx.hypot(dy) > CLICK_MAX_DRAG_DISTANCE_PX {
                        return;
                    }
                    if let Ok(up_ix) = up_layout.index_for_position(event.position) {
                        for (range_ix, range) in clickable_ranges.iter().enumerate() {
                            if range.contains(&down_ix) && range.contains(&up_ix) {
                                click_listener(range_ix, window, cx);
                                break;
                            }
                        }
                    }
                }
            });
        }

        self.styled_text.paint(
            global_id,
            inspector_id,
            bounds,
            &mut (),
            &mut (),
            window,
            cx,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{point, px, size};

    #[test]
    fn selection_quad_bounds_handles_single_and_multiline_ranges() {
        let box_bounds = Bounds::new(point(px(10.0), px(20.0)), size(px(200.0), px(80.0)));
        let lh = px(20.0);

        // Single line -> 1 quad
        let single = selection_quad_bounds(
            point(px(30.0), px(20.0)),
            point(px(120.0), px(20.0)),
            box_bounds,
            lh,
        );
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].origin, point(px(30.0), px(20.0)));
        assert_eq!(single[0].size, size(px(90.0), px(20.0)));

        // Two adjacent lines -> 2 quads (no middle full-width quad)
        let two_lines = selection_quad_bounds(
            point(px(50.0), px(20.0)),
            point(px(80.0), px(40.0)),
            box_bounds,
            lh,
        );
        assert_eq!(two_lines.len(), 2);
        assert_eq!(two_lines[0].origin, point(px(50.0), px(20.0)));
        assert_eq!(two_lines[0].right(), px(210.0));
        assert_eq!(two_lines[1].origin, point(px(10.0), px(40.0)));
        assert_eq!(two_lines[1].right(), px(80.0));

        // Three lines -> 3 quads (first tail, full middle, last head)
        let three_lines = selection_quad_bounds(
            point(px(50.0), px(20.0)),
            point(px(80.0), px(60.0)),
            box_bounds,
            lh,
        );
        assert_eq!(three_lines.len(), 3);
        assert_eq!(three_lines[1].origin, point(px(10.0), px(40.0)));
        assert_eq!(three_lines[1].size, size(px(200.0), px(20.0)));
    }
}
