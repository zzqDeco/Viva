//! Dual-mode interactive Composition Video Canvas (`#0E0E10` cinema backdrop) hosting:
//! - Direct manipulation Pointer mode (select, drag-move, 4-corner scale handles via ADR-042 overrides)
//! - Spatial `Point-to-Fix` marquee annotation mode (`⌥ + drag`) with inline floating prompt card
//! - Read-only `Hold V` before/after instant frame compare + press-and-hold toolbar trigger
//! - Stage 1 non-blocking Quick Property HUD strip (with Compact Effect Picker & Smart Actions)
//! - Stage 2 `276px` slide-over contextual Inspector overlay (leaving the Right Agent Column intact)

use gpui::{
    ClickEvent, Context, CursorStyle, ExternalPaths, FontWeight, InteractiveElement, IntoElement,
    KeyDownEvent, MouseButton, MouseDownEvent, MouseUpEvent, ObjectFit, ParentElement, Pixels,
    SharedString, StatefulInteractiveElement, Styled, StyledImage, Window, div, img,
    prelude::FluentBuilder as _, px,
};
use gpui_component::input::Input;
use gpui_component::tooltip::Tooltip;
use rust_i18n::t;
use std::sync::Arc;
use viva_timeline::ClipKind;

use crate::ui::chat::format_mm_ss_ff;
use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonSize, ButtonVariant, Icon, IconButton, IconName, IconSize,
};
use crate::ui::shell::canvas_interaction::{
    CanvasToolMode, ScaleCorner, clamp_floating_card_pos, clip_canvas_rect_norm,
    compute_fitted_video_rect,
};
use crate::ui::shell::quick_hud::INSPECTOR_OVERLAY_WIDTH_PX;
use crate::ui::theme::{ActiveVivaTheme, SUBHEADER_HEIGHT_PX};
use crate::workbench::VivaWorkbench;

/// Corner scale handle square width & height (non-token structural size).
const CORNER_HANDLE_DIM_PX: f32 = 10.0;
/// Floating Point-to-Fix prompt card width.
const PTF_CARD_WIDTH_PX: f32 = 312.0;
/// Estimated height of the floating Point-to-Fix card used for viewport clamping.
const PTF_CARD_EST_HEIGHT_PX: f32 = 136.0;

impl VivaWorkbench {
    pub(crate) fn render_preview_stage(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let theme = cx.viva_theme().clone();
        let accent = theme.colors.accent;
        let accent_muted = theme.colors.accent_muted;
        let tool_mode = self.shell.canvas.tool_mode;
        let compare_active = self.shell.canvas.compare_before_active;
        let compare_rev_label = self.shell.canvas.compare_before_rev_label.clone();
        let inspector_open = self.shell.inspector_overlay_open;
        let spec_label = format!(
            "{}×{} · {}fps",
            self.doc.width, self.doc.height, self.doc.fps
        );

        let display_image = if compare_active {
            self.shell
                .canvas
                .compare_before_image
                .as_ref()
                .map(Arc::clone)
                .unwrap_or_else(|| Arc::clone(&self.preview_image))
        } else {
            Arc::clone(&self.preview_image)
        };

        let bounds_opt = *self.shell.canvas.stage_bounds.lock();
        let bounds_slot = Arc::clone(&self.shell.canvas.stage_bounds);

        // Compute stage-local fitted video rect for safe zones, selection overlay, marquee, and Point-to-Fix card
        let fitted_opt = bounds_opt.map(|b| {
            let sw = f32::from(b.size.width);
            let sh = f32::from(b.size.height);
            (
                sw,
                sh,
                compute_fitted_video_rect(sw, sh, self.doc.width, self.doc.height),
            )
        });

        // 0. Crisp Retina 1px vector Action-Safe (90%) & Title-Safe (80%) guides (non-interactive)
        let safe_zones_overlay = if self.show_safe_zones
            && !compare_active
            && let Some((_, _, fitted)) = fitted_opt
            && fitted.width > 20.0
            && fitted.height > 20.0
        {
            let ax = fitted.left + fitted.width * 0.05;
            let ay = fitted.top + fitted.height * 0.05;
            let aw = fitted.width * 0.90;
            let ah = fitted.height * 0.90;

            let tx = fitted.left + fitted.width * 0.10;
            let ty = fitted.top + fitted.height * 0.10;
            let tw = fitted.width * 0.80;
            let th = fitted.height * 0.80;

            Some((
                div()
                    .absolute()
                    .left(px(ax))
                    .top(px(ay))
                    .w(px(aw))
                    .h(px(ah))
                    .border_1()
                    .border_color(theme.colors.text.primary.opacity(0.22)),
                div()
                    .absolute()
                    .left(px(tx))
                    .top(px(ty))
                    .w(px(tw))
                    .h(px(th))
                    .border_1()
                    .border_color(theme.colors.accent.opacity(0.28)),
            ))
        } else {
            None
        };

        // 1. Selected visual clip bounding box + 4 corner scale handles (Pointer mode)
        let selection_overlay = if !compare_active
            && tool_mode == CanvasToolMode::Pointer
            && self.shell.canvas.ptf_card.is_none()
            && self.shell.canvas.active_marquee_norm().is_none()
            && let Some((_, _, fitted)) = fitted_opt
            && fitted.width > 4.0
            && fitted.height > 4.0
            && let Some(ref sel_id) = self.selected_clip_id
            && let Some(clip) = self.doc.tracks.iter().find_map(|tr| {
                (!tr.hidden).then(|| {
                    tr.clips.iter().find(|c| {
                        &c.id == sel_id
                            && !c.disabled
                            && !matches!(c.kind, ClipKind::Audio { .. })
                            && self.playhead_sec >= c.start
                            && self.playhead_sec < c.end()
                    })
                })?
            }) {
            let [rx, ry, rw, rh] = clip_canvas_rect_norm(&self.doc, clip);
            let bx = fitted.left + rx * fitted.width;
            let by = fitted.top + ry * fitted.height;
            let bw = (rw * fitted.width).max(CORNER_HANDLE_DIM_PX * 2.0);
            let bh = (rh * fitted.height).max(CORNER_HANDLE_DIM_PX * 2.0);
            let half = CORNER_HANDLE_DIM_PX * 0.5;

            let corners = [
                ("nw", ScaleCorner::Nw, -half, -half),
                ("ne", ScaleCorner::Ne, bw - half, -half),
                ("sw", ScaleCorner::Sw, -half, bh - half),
                ("se", ScaleCorner::Se, bw - half, bh - half),
            ];

            let mut box_el = div()
                .id("canvas-selection-bbox")
                .absolute()
                .left(px(bx))
                .top(px(by))
                .w(px(bw))
                .h(px(bh))
                .border_2()
                .border_color(theme.colors.accent);

            for (suffix, corner, hx, hy) in corners {
                let cid = clip.id.clone();
                box_el = box_el.child(
                    div()
                        .id(SharedString::from(format!("canvas-handle-{suffix}")))
                        .absolute()
                        .left(px(hx))
                        .top(px(hy))
                        .w(px(CORNER_HANDLE_DIM_PX))
                        .h(px(CORNER_HANDLE_DIM_PX))
                        .rounded(theme.radii.sm)
                        .bg(theme.colors.bg.elevated)
                        .border_2()
                        .border_color(theme.colors.accent)
                        .cursor(CursorStyle::PointingHand)
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                                this.begin_canvas_scale_corner(cid.clone(), corner, ev, window, cx);
                                cx.stop_propagation();
                            }),
                        ),
                );
            }
            Some(box_el)
        } else {
            None
        };

        // 2. Live Point-to-Fix marquee box (or persisted captured box while prompt card is open)
        let marquee_norm = self
            .shell
            .canvas
            .active_marquee_norm()
            .or_else(|| self.shell.canvas.ptf_card.as_ref().map(|c| c.rect_norm));
        let marquee_overlay = if !compare_active
            && let Some(rect) = marquee_norm
            && let Some((_, _, fitted)) = fitted_opt
            && fitted.width > 1.0
            && fitted.height > 1.0
        {
            let mx = fitted.left + rect[0] * fitted.width;
            let my = fitted.top + rect[1] * fitted.height;
            let mw = (rect[2] * fitted.width).max(2.0);
            let mh = (rect[3] * fitted.height).max(2.0);
            let doc_px_w = (rect[2] * self.doc.width as f32).round().max(1.0) as u32;
            let doc_px_h = (rect[3] * self.doc.height as f32).round().max(1.0) as u32;

            Some(
                div()
                    .id("canvas-ptf-marquee")
                    .absolute()
                    .left(px(mx))
                    .top(px(my))
                    .w(px(mw))
                    .h(px(mh))
                    .border_2()
                    .border_color(theme.colors.accent)
                    .bg(theme.colors.accent.opacity(0.14))
                    .child(
                        div()
                            .absolute()
                            .top(theme.spacing.xs)
                            .left(theme.spacing.xs)
                            .px(theme.spacing.xs)
                            .py(Pixels::ZERO)
                            .rounded(theme.radii.sm)
                            .bg(theme.colors.bg.window.opacity(0.88))
                            .border_1()
                            .border_color(theme.colors.accent)
                            .font_family("Menlo")
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.primary)
                            .child(SharedString::from(format!("{doc_px_w}×{doc_px_h}"))),
                    ),
            )
        } else {
            None
        };

        // 3. Anchored inline Point-to-Fix floating prompt card
        let ptf_card_overlay = if !compare_active
            && let Some(card) = self.shell.canvas.ptf_card.clone()
            && let Some((stage_w, stage_h, fitted)) = fitted_opt
        {
            let input_entity = self.ensure_ptf_prompt_input(window, cx);
            let input_for_send = input_entity.clone();
            let box_x = fitted.left + card.rect_norm[0] * fitted.width;
            let box_y = fitted.top + card.rect_norm[1] * fitted.height;
            let box_w = card.rect_norm[2] * fitted.width;
            let box_h = card.rect_norm[3] * fitted.height;
            let effective_stage_w = if inspector_open {
                (stage_w - INSPECTOR_OVERLAY_WIDTH_PX).max(PTF_CARD_WIDTH_PX)
            } else {
                stage_w
            };
            let (card_x, card_y) = clamp_floating_card_pos(
                box_x,
                box_y,
                box_w,
                box_h,
                effective_stage_w,
                stage_h,
                PTF_CARD_WIDTH_PX,
                PTF_CARD_EST_HEIGHT_PX,
            );
            let tc = format_mm_ss_ff(card.time_sec, self.doc.fps);
            let hit_badge = card.hit_clip_id.as_ref().map(|cid| {
                let label = self
                    .doc
                    .tracks
                    .iter()
                    .flat_map(|tr| tr.clips.iter())
                    .find(|c| &c.id == cid)
                    .and_then(|c| c.label.clone())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| cid.clone());
                Badge::new(label).variant(BadgeVariant::Accent)
            });

            Some(
                div()
                    .id("canvas-ptf-floating-card")
                    .key_context("PointToFixCard")
                    .absolute()
                    .left(px(card_x))
                    .top(px(card_y))
                    .w(px(PTF_CARD_WIDTH_PX))
                    .p(theme.spacing.sm)
                    .rounded(theme.radii.lg)
                    .bg(theme.colors.bg.panel.opacity(0.97))
                    .border_1()
                    .border_color(theme.colors.border.strong)
                    .shadow_xl()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.sm)
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .on_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                        let ks = &ev.keystroke;
                        let mods = ks.modifiers;
                        if ks.key.as_str() == "escape" {
                            this.close_ptf_card(Some(window), cx);
                            cx.stop_propagation();
                        } else if !(mods.platform && matches!(ks.key.as_str(), "k" | "q"))
                            && (ks.key_char.is_none() || mods.platform || mods.control)
                        {
                            // Keep printable characters propagating so macOS NSTextInputClient / GPUI IME
                            // delivers them to the focused `Input`; `handle_stage_key_down` is still
                            // shielded by `is_any_text_input_focused`.
                            cx.stop_propagation();
                        }
                    }))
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
                                    .flex()
                                    .items_center()
                                    .gap(theme.spacing.xs)
                                    .child(
                                        Icon::new(IconName::Crosshair)
                                            .size(IconSize::Sm)
                                            .color(theme.colors.accent_text),
                                    )
                                    .child(
                                        div()
                                            .text_size(theme.typography.caption)
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.colors.text.primary)
                                            .child(t!("shell.ptf.card_title").into_owned()),
                                    )
                                    .child(Badge::new(tc).variant(BadgeVariant::Neutral))
                                    .when_some(hit_badge, |row, b| row.child(b)),
                            )
                            .child(
                                IconButton::new("ptf-card-close", IconName::X)
                                    .size(ButtonSize::Sm)
                                    .variant(ButtonVariant::Ghost)
                                    .tooltip(t!("common.action.close").into_owned())
                                    .accessibility_label(t!("common.action.close").into_owned())
                                    .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                        this.close_ptf_card(Some(window), cx);
                                    })),
                            ),
                    )
                    .child(div().w_full().child(Input::new(&input_entity)))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_end()
                            .gap(theme.spacing.xs)
                            .child(
                                Button::new("ptf-card-attach")
                                    .label(t!("shell.ptf.attach_to_chat").into_owned())
                                    .icon(IconName::Paperclip)
                                    .variant(ButtonVariant::Secondary)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                        this.attach_ptf_card_to_chat(window, cx);
                                    })),
                            )
                            .child(
                                Button::new("ptf-card-send")
                                    .label(t!("shell.ptf.send_to_agent").into_owned())
                                    .icon(IconName::Send)
                                    .variant(ButtonVariant::Primary)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(
                                        move |this, _: &ClickEvent, window, cx| {
                                            let raw = input_for_send.read(cx).value().to_string();
                                            this.submit_ptf_card_to_agent(raw, window, cx);
                                            input_for_send.update(cx, |s, cx| {
                                                s.set_value(String::new(), window, cx);
                                            });
                                        },
                                    )),
                            ),
                    ),
            )
        } else {
            None
        };

        // 4. Unified 36px stage subheader controls: Canvas Mode ([Pointer] | [Point-to-Fix])
        let mode_pill = div()
            .id("preview-stage-mode-pill")
            .flex_shrink_0()
            .flex()
            .items_center()
            .gap(theme.spacing.xs)
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .child(
                Button::new("canvas-mode-pointer")
                    .label(t!("shell.canvas.mode_pointer").into_owned())
                    .icon(IconName::MousePointer)
                    .size(ButtonSize::Sm)
                    .variant(if tool_mode == CanvasToolMode::Pointer {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .selected(tool_mode == CanvasToolMode::Pointer)
                    .tooltip(t!("shell.canvas.mode_pointer_tooltip").into_owned())
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.set_canvas_tool_mode(CanvasToolMode::Pointer, cx);
                    })),
            )
            .child(
                Button::new("canvas-mode-ptf")
                    .label(t!("shell.canvas.mode_point_to_fix").into_owned())
                    .icon(IconName::Crosshair)
                    .size(ButtonSize::Sm)
                    .variant(if tool_mode == CanvasToolMode::PointToFix {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .selected(tool_mode == CanvasToolMode::PointToFix)
                    .tooltip(t!("shell.canvas.mode_point_to_fix_tooltip").into_owned())
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.set_canvas_tool_mode(CanvasToolMode::PointToFix, cx);
                    })),
            );

        // 5. Inline center Before/After Compare banner inside the 36px stage header
        let compare_banner = compare_active.then(|| {
            div()
                .id("preview-stage-compare-banner")
                .px(theme.spacing.md)
                .py(theme.spacing.xs)
                .rounded(theme.radii.full)
                .bg(theme.colors.warning_muted)
                .border_1()
                .border_color(theme.colors.warning)
                .flex()
                .items_center()
                .gap(theme.spacing.xs)
                .child(
                    Icon::new(IconName::Eye)
                        .size(IconSize::Sm)
                        .color(theme.colors.warning),
                )
                .child(
                    div()
                        .text_size(theme.typography.caption)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.colors.text.primary)
                        .child(t!("shell.compare.active_banner").into_owned()),
                )
                .when_some(compare_rev_label, |row, rev| {
                    row.child(Badge::new(rev).variant(BadgeVariant::Warning))
                })
        });

        // 6. Right stage header controls: resolution readout + [Compare V] + Safe Zones
        let compare_tip = t!("shell.compare.button_tooltip").into_owned();
        let compare_btn = div()
            .id("stage-compare-before")
            .px(theme.spacing.sm)
            .py(theme.spacing.xs)
            .rounded(theme.radii.sm)
            .cursor_pointer()
            .bg(if compare_active {
                theme.colors.warning_muted
            } else {
                gpui::transparent_black()
            })
            .border_1()
            .border_color(if compare_active {
                theme.colors.warning
            } else {
                gpui::transparent_black()
            })
            .hover(|s| s.bg(theme.colors.bg.hover))
            .flex()
            .items_center()
            .gap(theme.spacing.xs)
            .tooltip(move |window, cx| Tooltip::new(compare_tip.clone()).build(window, cx))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                    this.activate_compare_before(cx);
                    cx.stop_propagation();
                }),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                    this.release_compare_before(cx);
                    cx.stop_propagation();
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                    this.release_compare_before(cx);
                }),
            )
            .child(
                Icon::new(IconName::Eye)
                    .size(IconSize::Sm)
                    .color(if compare_active {
                        theme.colors.warning
                    } else {
                        theme.colors.text.secondary
                    }),
            )
            .child(
                div()
                    .text_size(theme.typography.caption)
                    .text_color(if compare_active {
                        theme.colors.warning
                    } else {
                        theme.colors.text.secondary
                    })
                    .child(t!("shell.compare.button_label").into_owned()),
            );

        let overlay_pill = div()
            .id("preview-stage-spec-pill")
            .flex_shrink_0()
            .flex()
            .items_center()
            .gap(theme.spacing.sm)
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .child(
                div()
                    .flex_shrink_0()
                    .font_family("Menlo")
                    .text_size(theme.typography.caption)
                    .text_color(theme.colors.text.tertiary)
                    .child(SharedString::from(spec_label)),
            )
            .child(compare_btn)
            .child(
                IconButton::new("stage-safe-zones", IconName::Frame)
                    .sm()
                    .variant(ButtonVariant::Ghost)
                    .selected(self.show_safe_zones)
                    .tooltip(t!("shell.transport.safe_zones_tooltip").into_owned())
                    .accessibility_label(t!("shell.transport.safe_zones").into_owned())
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.show_safe_zones = !this.show_safe_zones;
                        cx.notify();
                    })),
            );

        let stage_header = div()
            .id("preview-stage-header")
            .h(px(SUBHEADER_HEIGHT_PX))
            .w_full()
            .flex_shrink_0()
            .pl(theme.spacing.lg)
            .pr(if inspector_open {
                px(INSPECTOR_OVERLAY_WIDTH_PX) + theme.spacing.lg
            } else {
                theme.spacing.lg
            })
            .bg(theme.colors.bg.panel)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.sm)
            .child(mode_pill)
            .when_some(compare_banner, |el, banner| el.child(banner))
            .child(overlay_pill);

        // 7. Stage 1 Non-Blocking Quick Property HUD strip (docked cleanly below cinema matte)
        let quick_hud_el = self.render_quick_property_hud(window, cx);

        // 8. Stage 2 `276px` Slide-Over Contextual Inspector Overlay
        let inspector_overlay = inspector_open.then(|| {
            let inspector_body = self.render_inspector_panel(window, cx);
            div()
                .id("preview-stage-inspector-overlay")
                .absolute()
                .top_0()
                .right_0()
                .bottom_0()
                .w(px(INSPECTOR_OVERLAY_WIDTH_PX))
                .bg(theme.colors.bg.panel)
                .border_l_1()
                .border_color(theme.colors.border.strong)
                .shadow_xl()
                .overflow_hidden()
                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                    cx.stop_propagation();
                })
                .on_mouse_down(MouseButton::Right, |_, _, cx| {
                    cx.stop_propagation();
                })
                .child(inspector_body)
        });

        let stage_cursor = if tool_mode == CanvasToolMode::PointToFix {
            CursorStyle::Crosshair
        } else {
            CursorStyle::Arrow
        };

        div()
            .id("preview-stage")
            .relative()
            .size_full()
            .min_h_0()
            .overflow_hidden()
            .flex()
            .flex_col()
            .bg(theme.colors.bg.stage)
            .drag_over::<ExternalPaths>(move |s, _, _, _| s.bg(accent_muted).border_color(accent))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                this.import_external_paths(paths.paths(), cx);
            }))
            .child(stage_header)
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .px(theme.spacing.xl)
                    .py(theme.spacing.lg)
                    .child(
                        div()
                            .size_full()
                            .on_children_prepainted(move |bounds_list, _, _| {
                                if let Some(first) = bounds_list.first().copied() {
                                    *bounds_slot.lock() = Some(first);
                                }
                            })
                            .child(
                                div()
                                    .id("preview-stage-viewport")
                                    .relative()
                                    .size_full()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .cursor(stage_cursor)
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, ev: &MouseDownEvent, window, cx| {
                                            if !window.default_prevented() {
                                                this.begin_canvas_pointer_down(ev, window, cx);
                                            }
                                        }),
                                    )
                                    .child(
                                        img(display_image)
                                            .size_full()
                                            .object_fit(ObjectFit::Contain),
                                    )
                                    .when_some(safe_zones_overlay, |el, (action_box, title_box)| {
                                        el.child(action_box).child(title_box)
                                    })
                                    .when_some(selection_overlay, |el, ov| el.child(ov))
                                    .when_some(marquee_overlay, |el, ov| el.child(ov))
                                    .when_some(ptf_card_overlay, |el, card| el.child(card)),
                            ),
                    ),
            )
            .when_some(quick_hud_el, |el, hud| el.child(hud))
            .when_some(inspector_overlay, |el, panel| el.child(panel))
    }
}
