//! Collapsible Inspector sections: QA Report, Transform, Color/LUT, Audio, Effects, Captions, AI Analysis.

use crate::inspector_view::{STUDIO_COLOR_PALETTE, parse_hex_color_rgb, slider_x_to_param_value};
use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonSize, ButtonVariant, EmptyState, Icon, IconButton, IconName,
    Section,
};
use crate::ui::inspector::property_row::{PropertyRow, ScrubSlider, value_differs_from_default};
use crate::ui::inspector::state::{InspectorSection, InspectorUiState};
use crate::ui::theme::ActiveVivaTheme;
use crate::workbench::VivaWorkbench;
use gpui::{
    AnyElement, App, ClickEvent, Context, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, ParentElement, SharedString, StatefulInteractiveElement, Styled, Window, div,
    prelude::FluentBuilder as _, px,
};
use rust_i18n::t;
use std::collections::BTreeMap;
use viva_coreai::{MediaAssetEntry, MediaObservation};
use viva_effects::{EffectParamKind, global_catalog};
use viva_render::QaReport;
use viva_timeline::{Clip, ClipKind, parse_clip_overrides};

/// Structural constants for Inspector section controls (not theme tokens).
const COLOR_SWATCH_SIZE_PX: f32 = 18.0;
const COLOR_SWATCH_PREVIEW_PX: f32 = 12.0;
const FIT_MODE_PILL_MAX_W_PX: f32 = 120.0;
const VALUE_BADGE_MAX_W_PX: f32 = 140.0;

pub(crate) const PARAM_VOLUME: &str = "__clip_volume__";
pub(crate) const PARAM_FADE_IN: &str = "__clip_fade_in__";
pub(crate) const PARAM_FADE_OUT: &str = "__clip_fade_out__";
pub(crate) const PARAM_SPEED: &str = "__clip_speed__";
pub(crate) const PARAM_TX_X: &str = "__transform_x__";
pub(crate) const PARAM_TX_Y: &str = "__transform_y__";
pub(crate) const PARAM_TX_SCALE_X: &str = "__transform_scale_x__";
pub(crate) const PARAM_TX_SCALE_Y: &str = "__transform_scale_y__";
pub(crate) const PARAM_TX_ROTATION: &str = "__transform_rotation__";
pub(crate) const PARAM_TX_OPACITY: &str = "__transform_opacity__";

fn render_collapsible_section(
    section: InspectorSection,
    title: SharedString,
    icon: IconName,
    meta: Option<SharedString>,
    open: bool,
    children: Vec<AnyElement>,
    cx: &mut Context<VivaWorkbench>,
) -> AnyElement {
    let t = cx.viva_theme().clone();
    let entity = cx.entity();
    let mut sec = Section::new(
        SharedString::from(format!("insp-sec-{}", section.id_key())),
        title,
    )
    .icon(icon)
    .open(open)
    .on_toggle(move |next_open, _, cx| {
        entity.update(cx, |this, cx| {
            this.inspector_ui_state_mut()
                .set_section_open(section, next_open);
            cx.notify();
        });
    });

    if let Some(text) = meta {
        sec = sec.meta(text);
    }

    for child in children {
        sec = sec.child(child);
    }

    div()
        .w_full()
        .border_b_1()
        .border_color(t.colors.border.subtle)
        .child(sec)
        .into_any_element()
}

/// Renders a single semantic status badge using `ui::components::Badge`.
fn status_pill(label: SharedString, variant: BadgeVariant, icon: Option<IconName>) -> AnyElement {
    let mut badge = Badge::new(label).variant(variant);
    if let Some(ic) = icon {
        badge = badge.icon(ic);
    }
    badge.into_any_element()
}

/// Helper to create a live-dragging `ScrubSlider` wired to `VivaWorkbench::active_slider_drag`.
#[allow(clippy::too_many_arguments)]
fn make_scrub_slider(
    this: &VivaWorkbench,
    clip_id: &str,
    fx_idx: usize,
    param_name: &str,
    label: SharedString,
    value: f64,
    min: f64,
    max: f64,
    default: f64,
    is_int: bool,
    disabled: bool,
    cx: &mut Context<VivaWorkbench>,
) -> ScrubSlider {
    let slider_key = format!("{clip_id}:{fx_idx}:{param_name}");
    let bounds_map = this.slider_bounds_map.clone();
    let key_bounds = slider_key.clone();
    let cid_down = clip_id.to_string();
    let pn_down = param_name.to_string();
    let cid_chg = clip_id.to_string();
    let pn_chg = param_name.to_string();
    let cid_rst = clip_id.to_string();
    let pn_rst = param_name.to_string();
    let def_val = if is_int {
        serde_json::json!(default.round() as i64)
    } else {
        serde_json::json!(default)
    };

    ScrubSlider::new(
        SharedString::from(format!("insp-slider-{slider_key}")),
        label,
        value,
        min,
        max,
        default,
    )
    .is_int(is_int)
    .disabled(disabled)
    .on_bounds(move |bounds| {
        bounds_map.lock().insert(key_bounds.clone(), bounds);
    })
    .on_pointer_down({
        let entity = cx.entity();
        move |mouse_x, bounds, _window, cx| {
            let cid = cid_down.clone();
            let pn = pn_down.clone();
            entity.update(cx, |view, cx| {
                let val = slider_x_to_param_value(
                    mouse_x,
                    f32::from(bounds.origin.x),
                    f32::from(bounds.size.width),
                    min,
                    max,
                    is_int,
                );
                view.active_slider_drag = Some(crate::inspector_view::ParamSliderDragState {
                    clip_id: cid.clone(),
                    fx_idx,
                    param_name: pn.clone(),
                    min,
                    max,
                    is_int,
                    bounds,
                });
                view.apply_inspector_param_value(&cid, fx_idx, &pn, val, true, cx);
            });
        }
    })
    .on_change({
        let entity = cx.entity();
        move |next, _window, cx| {
            let json_val = if is_int {
                serde_json::json!(next.round() as i64)
            } else {
                serde_json::json!(next)
            };
            let cid = cid_chg.clone();
            let pn = pn_chg.clone();
            entity.update(cx, |view, cx| {
                view.apply_inspector_param_value(&cid, fx_idx, &pn, json_val, true, cx);
            });
        }
    })
    .on_reset({
        let entity = cx.entity();
        move |_window, cx| {
            let cid = cid_rst.clone();
            let pn = pn_rst.clone();
            let dv = def_val.clone();
            entity.update(cx, |view, cx| {
                view.apply_inspector_param_value(&cid, fx_idx, &pn, dv, false, cx);
            });
        }
    })
}

pub(crate) fn render_qa_section(
    qa: &QaReport,
    state: &InspectorUiState,
    _window: &mut Window,
    cx: &mut Context<VivaWorkbench>,
) -> AnyElement {
    let t = cx.viva_theme().clone();
    let badge = if qa.passed {
        status_pill(
            t!("inspector.qa.passed").into_owned().into(),
            BadgeVariant::Success,
            Some(IconName::ShieldCheck),
        )
    } else {
        status_pill(
            t!("inspector.qa.issues_found").into_owned().into(),
            BadgeVariant::Danger,
            Some(IconName::ShieldAlert),
        )
    };

    let mut card_children: Vec<AnyElement> = Vec::new();
    card_children.push(
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap(t.spacing.sm)
            .child(badge)
            .child(
                Button::new("btn-qa-dismiss")
                    .variant(ButtonVariant::Ghost)
                    .size(ButtonSize::Sm)
                    .icon(IconName::X)
                    .label(t!("common.action.dismiss").into_owned())
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.last_qa = None;
                        cx.notify();
                    })),
            )
            .into_any_element(),
    );

    card_children.push(
        div()
            .text_size(t.typography.caption)
            .text_color(t.colors.text.secondary)
            .child(
                t!(
                    "inspector.qa.summary",
                    frames = qa.frames_sampled,
                    luma = format!("{:.1}", qa.mean_luma),
                    issues = qa.issues.len()
                )
                .into_owned(),
            )
            .into_any_element(),
    );

    if let Some(ref audio) = qa.audio {
        card_children.push(
            div()
                .flex()
                .items_center()
                .gap(t.spacing.xs)
                .text_size(t.typography.caption)
                .text_color(t.colors.info)
                .child(Icon::new(IconName::Volume2).sm().color(t.colors.info))
                .child(
                    t!(
                        "inspector.qa.audio_summary",
                        lufs = format!("{:.1}", audio.integrated_lufs),
                        peak = format!("{:.1}", audio.true_peak_dbfs),
                        clips = audio.clipping_sample_count
                    )
                    .into_owned(),
                )
                .into_any_element(),
        );
    }

    if qa.issues.is_empty() {
        card_children.push(
            div()
                .flex()
                .items_center()
                .gap(t.spacing.xs)
                .text_size(t.typography.caption)
                .text_color(t.colors.success)
                .child(Icon::new(IconName::Check).sm().color(t.colors.success))
                .child(t!("inspector.qa.clean").into_owned())
                .into_any_element(),
        );
    } else {
        for (idx, issue) in qa.issues.iter().enumerate() {
            let jump_t = issue.start_sec;
            let check_tag = issue.check.clone();
            let (sev_variant, sev_label, sev_icon) = match issue.severity.as_str() {
                "error" => (
                    BadgeVariant::Danger,
                    t!("inspector.qa.severity_error").into_owned(),
                    IconName::CircleAlert,
                ),
                "warning" => (
                    BadgeVariant::Warning,
                    t!("inspector.qa.severity_warning").into_owned(),
                    IconName::TriangleAlert,
                ),
                _ => (
                    BadgeVariant::Info,
                    t!("inspector.qa.severity_info").into_owned(),
                    IconName::Info,
                ),
            };

            card_children.push(
                div()
                    .id(SharedString::from(format!("qa-issue-{idx}")))
                    .w_full()
                    .p(t.spacing.sm)
                    .rounded(t.radii.md)
                    .bg(t.colors.bg.elevated)
                    .border_1()
                    .border_color(t.colors.border.subtle)
                    .hover(|s| s.bg(t.colors.bg.hover))
                    .cursor_pointer()
                    .flex()
                    .flex_col()
                    .gap(t.spacing.xs)
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                            this.stop_playback();
                            this.playhead_sec = jump_t.clamp(0.0, this.doc.duration);
                            this.status_banner = t!(
                                "inspector.status.qa_jumped",
                                check = check_tag.as_str(),
                                time = format!("{jump_t:.2}")
                            )
                            .into_owned();
                            this.refresh_preview();
                            cx.stop_propagation();
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(t.spacing.xs)
                            .child(div().flex().items_center().gap(t.spacing.xs).child(
                                status_pill(
                                    SharedString::from(format!("{sev_label} · {}", issue.check)),
                                    sev_variant,
                                    Some(sev_icon),
                                ),
                            ))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(t.spacing.xs / 2.0)
                                    .font_family("Menlo")
                                    .text_size(t.typography.caption)
                                    .text_color(t.colors.accent_text)
                                    .child(
                                        t!(
                                            "inspector.qa.jump",
                                            time = format!("{:.2}", issue.start_sec)
                                        )
                                        .into_owned(),
                                    )
                                    .child(
                                        Icon::new(IconName::ArrowUpRight)
                                            .sm()
                                            .color(t.colors.accent_text),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .text_size(t.typography.caption)
                            .text_color(t.colors.text.secondary)
                            .child(SharedString::from(issue.detail.clone())),
                    )
                    .into_any_element(),
            );
        }
    }

    let card = div()
        .w_full()
        .p(t.spacing.sm)
        .rounded(t.radii.md)
        .bg(t.colors.bg.canvas)
        .border_1()
        .border_color(if qa.passed {
            t.colors.success
        } else {
            t.colors.danger
        })
        .flex()
        .flex_col()
        .gap(t.spacing.sm)
        .children(card_children)
        .into_any_element();

    render_collapsible_section(
        InspectorSection::QaReport,
        t!("inspector.section.qa_report").into_owned().into(),
        if qa.passed {
            IconName::ShieldCheck
        } else {
            IconName::ShieldAlert
        },
        Some(SharedString::from(format!("{}", qa.issues.len()))),
        state.is_section_open(InspectorSection::QaReport),
        vec![card],
        cx,
    )
}

pub(crate) fn render_transform_section(
    this: &VivaWorkbench,
    clip: &Clip,
    locked: bool,
    _window: &mut Window,
    cx: &mut Context<VivaWorkbench>,
) -> AnyElement {
    let t = cx.viva_theme().clone();
    let clip_id = clip.id.clone();
    let overrides = parse_clip_overrides(clip)
        .ok()
        .flatten()
        .unwrap_or_default();
    let has_overrides = overrides.x.is_some()
        || overrides.y.is_some()
        || overrides.scale_x.is_some()
        || overrides.scale_y.is_some()
        || overrides.rotation.is_some()
        || overrides.opacity.is_some()
        || overrides.fit_mode.is_some();

    let x = overrides.x.unwrap_or(0.0);
    let y = overrides.y.unwrap_or(0.0);
    let sx = overrides.scale_x.unwrap_or(1.0);
    let sy = overrides.scale_y.unwrap_or(1.0);
    let rot = overrides.rotation.unwrap_or(0.0);
    let op = overrides.opacity.unwrap_or(1.0);
    let fit = overrides.fit_mode.as_deref().unwrap_or("contain");

    let mut children: Vec<AnyElement> = Vec::new();

    let rows: [(&str, String, f64, f64, f64, f64, String); 6] = [
        (
            PARAM_TX_X,
            t!("inspector.transform.position_x").into_owned(),
            x,
            -1920.0,
            1920.0,
            0.0,
            format!("{x:.0}px"),
        ),
        (
            PARAM_TX_Y,
            t!("inspector.transform.position_y").into_owned(),
            y,
            -1080.0,
            1080.0,
            0.0,
            format!("{y:.0}px"),
        ),
        (
            PARAM_TX_SCALE_X,
            t!("inspector.transform.scale_x").into_owned(),
            sx,
            0.1,
            4.0,
            1.0,
            format!("{:.0}%", sx * 100.0),
        ),
        (
            PARAM_TX_SCALE_Y,
            t!("inspector.transform.scale_y").into_owned(),
            sy,
            0.1,
            4.0,
            1.0,
            format!("{:.0}%", sy * 100.0),
        ),
        (
            PARAM_TX_ROTATION,
            t!("inspector.transform.rotation").into_owned(),
            rot,
            -180.0,
            180.0,
            0.0,
            format!("{rot:.1}°"),
        ),
        (
            PARAM_TX_OPACITY,
            t!("inspector.transform.opacity").into_owned(),
            op,
            0.0,
            1.0,
            1.0,
            format!("{:.0}%", op * 100.0),
        ),
    ];

    for (pn, label, val, min, max, default, readout) in rows {
        let cid_rst = clip_id.clone();
        let pn_owned = pn.to_string();
        let entity = cx.entity();
        let slider = make_scrub_slider(
            this,
            &clip_id,
            usize::MAX,
            pn,
            SharedString::from(label.clone()),
            val,
            min,
            max,
            default,
            false,
            locked,
            cx,
        );
        children.push(
            PropertyRow::new(SharedString::from(format!("tx-row-{clip_id}-{pn}")), label)
                .value_text(readout)
                .can_reset(value_differs_from_default(val, default))
                .disabled(locked)
                .on_reset(move |_, cx| {
                    let cid = cid_rst.clone();
                    let p = pn_owned.clone();
                    entity.update(cx, |view, cx| {
                        view.apply_inspector_param_value(
                            &cid,
                            usize::MAX,
                            &p,
                            serde_json::json!(default),
                            false,
                            cx,
                        );
                    });
                })
                .below(slider)
                .into_any_element(),
        );
    }

    // Fit mode pills
    let fit_options = [
        (
            "contain",
            t!("inspector.transform.fit_contain").into_owned(),
        ),
        ("cover", t!("inspector.transform.fit_cover").into_owned()),
        ("fill", t!("inspector.transform.fit_fill").into_owned()),
    ];
    let mut fit_row = div()
        .flex()
        .flex_wrap()
        .items_center()
        .gap(t.spacing.xs)
        .max_w(px(FIT_MODE_PILL_MAX_W_PX * 2.0));
    for (mode_id, mode_label) in fit_options {
        let active = fit == mode_id;
        let cid_fit = clip_id.clone();
        let mode_str = mode_id.to_string();
        fit_row = fit_row.child(
            Button::new(SharedString::from(format!("tx-fit-{clip_id}-{mode_id}")))
                .variant(if active {
                    ButtonVariant::Primary
                } else {
                    ButtonVariant::Secondary
                })
                .size(ButtonSize::Sm)
                .selected(active)
                .disabled(locked)
                .label(mode_label)
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.set_clip_fit_mode(&cid_fit, &mode_str, cx);
                })),
        );
    }

    children.push(
        PropertyRow::new(
            SharedString::from(format!("tx-fit-row-{clip_id}")),
            t!("inspector.transform.fit_mode").into_owned(),
        )
        .disabled(locked)
        .below(fit_row)
        .into_any_element(),
    );

    if has_overrides && !locked {
        let cid_reset = clip_id.clone();
        children.push(
            div()
                .flex()
                .justify_end()
                .child(
                    Button::new(SharedString::from(format!("tx-reset-all-{clip_id}")))
                        .variant(ButtonVariant::Ghost)
                        .size(ButtonSize::Sm)
                        .icon(IconName::RotateCcw)
                        .label(t!("inspector.transform.reset_all").into_owned())
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.reset_clip_transform(&cid_reset, cx);
                        })),
                )
                .into_any_element(),
        );
    }

    render_collapsible_section(
        InspectorSection::Transform,
        t!("inspector.section.transform").into_owned().into(),
        IconName::Move,
        None,
        this.inspector_ui_state()
            .is_section_open(InspectorSection::Transform),
        children,
        cx,
    )
}

pub(crate) fn render_color_lut_section(
    this: &VivaWorkbench,
    clip: &Clip,
    locked: bool,
    _window: &mut Window,
    cx: &mut Context<VivaWorkbench>,
) -> AnyElement {
    let t = cx.viva_theme().clone();
    let active_preset = clip
        .effects
        .iter()
        .find(|e| e.effect_type == "builtin.apply-color-lut@1")
        .and_then(|e| e.params.get("preset"))
        .and_then(|v| v.as_str())
        .map(str::to_string);

    let presets = [
        ("sdr-apple2", t!("inspector.color.lut_apple2").into_owned()),
        ("sdr-sony", t!("inspector.color.lut_sony").into_owned()),
        (
            "sdr-dlogm-pocket3",
            t!("inspector.color.lut_dlog").into_owned(),
        ),
        ("sdr-clog3", t!("inspector.color.lut_clog").into_owned()),
    ];

    let mut grid = div().w_full().flex().flex_wrap().gap(t.spacing.xs);
    for (preset_id, preset_label) in presets {
        let is_active = active_preset.as_deref() == Some(preset_id);
        let pid = preset_id;
        grid = grid.child(
            Button::new(SharedString::from(format!("lut-{preset_id}")))
                .variant(if is_active {
                    ButtonVariant::Primary
                } else {
                    ButtonVariant::Secondary
                })
                .size(ButtonSize::Sm)
                .selected(is_active)
                .disabled(locked)
                .label(preset_label)
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.set_selected_lut_preset(pid, cx);
                })),
        );
    }

    let status_row = PropertyRow::new(
        SharedString::from(format!("lut-active-{}", clip.id)),
        t!("inspector.color.active_preset").into_owned(),
    )
    .value_text(
        active_preset
            .clone()
            .unwrap_or_else(|| t!("inspector.color.none_applied").into_owned()),
    )
    .below(grid)
    .into_any_element();

    render_collapsible_section(
        InspectorSection::ColorLut,
        t!("inspector.section.color_lut").into_owned().into(),
        IconName::Palette,
        active_preset.map(SharedString::from),
        this.inspector_ui_state()
            .is_section_open(InspectorSection::ColorLut),
        vec![status_row],
        cx,
    )
}

pub(crate) fn render_audio_section(
    this: &VivaWorkbench,
    clip: &Clip,
    locked: bool,
    _window: &mut Window,
    cx: &mut Context<VivaWorkbench>,
) -> AnyElement {
    let clip_id = clip.id.clone();
    let vol = clip.volume.unwrap_or(1.0).clamp(0.0, 2.0);
    let fade_in = clip
        .fade_in
        .unwrap_or(0.0)
        .clamp(0.0, clip.duration.max(0.0));
    let fade_out = clip
        .fade_out
        .unwrap_or(0.0)
        .clamp(0.0, clip.duration.max(0.0));
    let rate = clip.playback_rate.unwrap_or(1.0).clamp(0.25, 4.0);
    let max_fade = clip.duration.clamp(0.1, 10.0);

    let mut children: Vec<AnyElement> = Vec::new();

    // Volume
    {
        let cid_r = clip_id.clone();
        let entity = cx.entity();
        let slider = make_scrub_slider(
            this,
            &clip_id,
            usize::MAX,
            PARAM_VOLUME,
            t!("inspector.audio.volume").into_owned().into(),
            vol,
            0.0,
            2.0,
            1.0,
            false,
            locked,
            cx,
        );
        children.push(
            PropertyRow::new(
                SharedString::from(format!("aud-vol-{clip_id}")),
                t!("inspector.audio.volume").into_owned(),
            )
            .value_text(format!("{:.0}%", vol * 100.0))
            .can_reset(value_differs_from_default(vol, 1.0))
            .disabled(locked)
            .on_reset(move |_, cx| {
                let cid = cid_r.clone();
                entity.update(cx, |view, cx| {
                    view.set_clip_volume_coalesced(&cid, 1.0, true, cx);
                });
            })
            .below(slider)
            .into_any_element(),
        );
    }

    // Mute toggle for video clips
    if let ClipKind::Video { muted, .. } = clip.kind {
        let cid_m = clip_id.clone();
        children.push(
            PropertyRow::new(
                SharedString::from(format!("aud-mute-{clip_id}")),
                t!("inspector.audio.mute").into_owned(),
            )
            .disabled(locked)
            .inline(
                Button::new(SharedString::from(format!("btn-mute-{clip_id}")))
                    .variant(if muted {
                        ButtonVariant::Danger
                    } else {
                        ButtonVariant::Secondary
                    })
                    .size(ButtonSize::Sm)
                    .icon(if muted {
                        IconName::VolumeX
                    } else {
                        IconName::Volume2
                    })
                    .disabled(locked)
                    .label(if muted {
                        t!("inspector.audio.muted").into_owned()
                    } else {
                        t!("inspector.audio.unmuted").into_owned()
                    })
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.toggle_clip_muted(&cid_m, cx);
                    })),
            )
            .into_any_element(),
        );
    }

    // Fade in / Fade out / Speed
    let extra_rows = [
        (
            PARAM_FADE_IN,
            t!("inspector.audio.fade_in").into_owned(),
            fade_in,
            0.0,
            max_fade,
            0.0,
            format!("{fade_in:.2}s"),
        ),
        (
            PARAM_FADE_OUT,
            t!("inspector.audio.fade_out").into_owned(),
            fade_out,
            0.0,
            max_fade,
            0.0,
            format!("{fade_out:.2}s"),
        ),
        (
            PARAM_SPEED,
            t!("inspector.audio.speed").into_owned(),
            rate,
            0.25,
            4.0,
            1.0,
            format!("{rate:.2}x"),
        ),
    ];

    for (pn, label, val, min, max, default, readout) in extra_rows {
        let cid_r = clip_id.clone();
        let pn_owned = pn.to_string();
        let entity = cx.entity();
        let slider = make_scrub_slider(
            this,
            &clip_id,
            usize::MAX,
            pn,
            SharedString::from(label.clone()),
            val,
            min,
            max,
            default,
            false,
            locked,
            cx,
        );
        children.push(
            PropertyRow::new(SharedString::from(format!("aud-row-{clip_id}-{pn}")), label)
                .value_text(readout)
                .can_reset(value_differs_from_default(val, default))
                .disabled(locked)
                .on_reset(move |_, cx| {
                    let cid = cid_r.clone();
                    let p = pn_owned.clone();
                    entity.update(cx, |view, cx| {
                        view.apply_inspector_param_value(
                            &cid,
                            usize::MAX,
                            &p,
                            serde_json::json!(default),
                            false,
                            cx,
                        );
                    });
                })
                .below(slider)
                .into_any_element(),
        );
    }

    render_collapsible_section(
        InspectorSection::Audio,
        t!("inspector.section.audio").into_owned().into(),
        IconName::Volume2,
        Some(SharedString::from(format!("{:.0}%", vol * 100.0))),
        this.inspector_ui_state()
            .is_section_open(InspectorSection::Audio),
        children,
        cx,
    )
}

pub(crate) fn render_effects_section(
    this: &VivaWorkbench,
    clip: &Clip,
    locked: bool,
    _window: &mut Window,
    cx: &mut Context<VivaWorkbench>,
) -> AnyElement {
    let t = cx.viva_theme().clone();
    let clip_id = clip.id.clone();
    let catalog = global_catalog();
    let count = clip.effects.len();
    let count_label = if count == 1 {
        t!("inspector.effects.count_one", count = count).into_owned()
    } else {
        t!("inspector.effects.count_other", count = count).into_owned()
    };

    let mut children: Vec<AnyElement> = Vec::new();
    if clip.effects.is_empty() {
        children.push(
            div()
                .text_size(t.typography.caption)
                .text_color(t.colors.text.tertiary)
                .child(t!("inspector.effects.empty").into_owned())
                .into_any_element(),
        );
    } else {
        for (fx_idx, fx) in clip.effects.iter().enumerate() {
            let manifest = catalog.get(&fx.effect_type);
            let fx_title = manifest
                .map(|m| m.name.clone())
                .unwrap_or_else(|| fx.effect_type.clone());
            let cid_toggle = clip_id.clone();
            let cid_remove = clip_id.clone();
            let cid_card_fold = clip_id.clone();
            let card_open = this.inspector_ui_state().is_effect_open(&clip_id, fx_idx);

            let mut card = div()
                .w_full()
                .p(t.spacing.sm)
                .rounded(t.radii.md)
                .bg(if fx.enabled {
                    t.colors.bg.canvas
                } else {
                    t.colors.bg.window
                })
                .border_1()
                .border_color(if fx.enabled {
                    t.colors.border.strong
                } else {
                    t.colors.border.subtle
                })
                .flex()
                .flex_col()
                .gap(t.spacing.sm)
                .child(
                    div()
                        .w_full()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(t.spacing.xs)
                        .child(
                            div()
                                .id(SharedString::from(format!("fx-fold-{clip_id}-{fx_idx}")))
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .items_center()
                                .gap(t.spacing.xs)
                                .cursor_pointer()
                                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                    this.inspector_ui_state_mut()
                                        .toggle_effect_open(&cid_card_fold, fx_idx);
                                    cx.notify();
                                }))
                                .child(
                                    Icon::new(if card_open {
                                        IconName::ChevronDown
                                    } else {
                                        IconName::ChevronRight
                                    })
                                    .sm()
                                    .color(t.colors.text.tertiary),
                                )
                                .child(
                                    div()
                                        .min_w_0()
                                        .truncate()
                                        .text_size(t.typography.label)
                                        .font_weight(gpui::FontWeight::MEDIUM)
                                        .text_color(if fx.enabled {
                                            t.colors.text.primary
                                        } else {
                                            t.colors.text.tertiary
                                        })
                                        .child(SharedString::from(fx_title)),
                                ),
                        )
                        .child(
                            div()
                                .flex_shrink_0()
                                .flex()
                                .items_center()
                                .gap(t.spacing.xs)
                                .child(
                                    IconButton::new(
                                        SharedString::from(format!("fx-en-{clip_id}-{fx_idx}")),
                                        if fx.enabled {
                                            IconName::Eye
                                        } else {
                                            IconName::EyeOff
                                        },
                                    )
                                    .variant(ButtonVariant::Ghost)
                                    .size(ButtonSize::Sm)
                                    .selected(fx.enabled)
                                    .disabled(locked)
                                    .tooltip(if fx.enabled {
                                        t!("inspector.effects.toggle_disable").into_owned()
                                    } else {
                                        t!("inspector.effects.toggle_enable").into_owned()
                                    })
                                    .on_click(cx.listener(
                                        move |this, _: &ClickEvent, _, cx| {
                                            this.toggle_effect_enabled(&cid_toggle, fx_idx, cx);
                                        },
                                    )),
                                )
                                .child(
                                    IconButton::new(
                                        SharedString::from(format!("fx-rm-{clip_id}-{fx_idx}")),
                                        IconName::Trash,
                                    )
                                    .variant(ButtonVariant::Ghost)
                                    .size(ButtonSize::Sm)
                                    .disabled(locked)
                                    .tooltip(t!("inspector.effects.remove_effect").into_owned())
                                    .on_click(cx.listener(
                                        move |this, _: &ClickEvent, _, cx| {
                                            this.remove_effect(&cid_remove, fx_idx, cx);
                                        },
                                    )),
                                ),
                        ),
                );

            if card_open {
                if let Some(m) = manifest {
                    for spec in &m.params {
                        card = card.child(render_metadata_param_row(
                            this,
                            &clip_id,
                            fx_idx,
                            &spec.name,
                            &spec.label,
                            &spec.kind,
                            &fx.params,
                            locked || !fx.enabled,
                            cx,
                        ));
                    }
                } else {
                    for (k, v) in &fx.params {
                        card = card.child(
                            PropertyRow::new(
                                SharedString::from(format!("fx-raw-{clip_id}-{fx_idx}-{k}")),
                                k.clone(),
                            )
                            .value_text(v.to_string()),
                        );
                    }
                }
            }

            children.push(card.into_any_element());
        }
    }

    render_collapsible_section(
        InspectorSection::Effects,
        t!("inspector.section.effects").into_owned().into(),
        IconName::Sparkles,
        Some(SharedString::from(count_label)),
        this.inspector_ui_state()
            .is_section_open(InspectorSection::Effects),
        children,
        cx,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_metadata_param_row(
    this: &VivaWorkbench,
    clip_id: &str,
    fx_idx: usize,
    param_name: &str,
    param_label: &str,
    kind: &EffectParamKind,
    params: &BTreeMap<String, serde_json::Value>,
    disabled: bool,
    cx: &mut Context<VivaWorkbench>,
) -> AnyElement {
    let t = cx.viva_theme().clone();
    let current = params.get(param_name);

    match kind {
        EffectParamKind::Float { min, max, default } => {
            let val = current.and_then(|v| v.as_f64()).unwrap_or(*default);
            let cid_rst = clip_id.to_string();
            let pn_rst = param_name.to_string();
            let def_val = serde_json::json!(default);
            let entity = cx.entity();
            let slider = make_scrub_slider(
                this,
                clip_id,
                fx_idx,
                param_name,
                SharedString::from(param_label.to_string()),
                val,
                *min,
                *max,
                *default,
                false,
                disabled,
                cx,
            );
            PropertyRow::new(
                SharedString::from(format!("fx-p-{clip_id}-{fx_idx}-{param_name}")),
                param_label.to_string(),
            )
            .value_text(format!("{val:.2}"))
            .can_reset(value_differs_from_default(val, *default))
            .disabled(disabled)
            .on_reset(move |_, cx| {
                let cid = cid_rst.clone();
                let pn = pn_rst.clone();
                let dv = def_val.clone();
                entity.update(cx, |view, cx| {
                    view.set_effect_param_value(&cid, fx_idx, &pn, dv, cx);
                });
            })
            .below(slider)
            .into_any_element()
        }
        EffectParamKind::Int { min, max, default } => {
            let val = current
                .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
                .unwrap_or(*default);
            let cid_rst = clip_id.to_string();
            let pn_rst = param_name.to_string();
            let def_val = serde_json::json!(default);
            let entity = cx.entity();
            let slider = make_scrub_slider(
                this,
                clip_id,
                fx_idx,
                param_name,
                SharedString::from(param_label.to_string()),
                val as f64,
                *min as f64,
                *max as f64,
                *default as f64,
                true,
                disabled,
                cx,
            );
            PropertyRow::new(
                SharedString::from(format!("fx-pi-{clip_id}-{fx_idx}-{param_name}")),
                param_label.to_string(),
            )
            .value_text(format!("{val}"))
            .can_reset(val != *default)
            .disabled(disabled)
            .on_reset(move |_, cx| {
                let cid = cid_rst.clone();
                let pn = pn_rst.clone();
                let dv = def_val.clone();
                entity.update(cx, |view, cx| {
                    view.set_effect_param_value(&cid, fx_idx, &pn, dv, cx);
                });
            })
            .below(slider)
            .into_any_element()
        }
        EffectParamKind::Bool { default } => {
            let val = current.and_then(|v| v.as_bool()).unwrap_or(*default);
            let cid_t = clip_id.to_string();
            let pn_t = param_name.to_string();
            PropertyRow::new(
                SharedString::from(format!("fx-pb-{clip_id}-{fx_idx}-{param_name}")),
                param_label.to_string(),
            )
            .disabled(disabled)
            .inline(
                Button::new(SharedString::from(format!(
                    "p-bool-{clip_id}-{fx_idx}-{param_name}"
                )))
                .variant(if val {
                    ButtonVariant::Primary
                } else {
                    ButtonVariant::Secondary
                })
                .size(ButtonSize::Sm)
                .selected(val)
                .disabled(disabled)
                .label(if val {
                    t!("common.label.on").into_owned()
                } else {
                    t!("common.label.off").into_owned()
                })
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    this.step_effect_param(&cid_t, fx_idx, &pn_t, 1, cx);
                })),
            )
            .into_any_element()
        }
        EffectParamKind::Enum { options, default } => {
            let val = current
                .and_then(|v| v.as_str())
                .unwrap_or(default.as_str())
                .to_string();

            let row = PropertyRow::new(
                SharedString::from(format!("fx-pe-{clip_id}-{fx_idx}-{param_name}")),
                param_label.to_string(),
            )
            .disabled(disabled);

            if options.len() <= 4 {
                let mut pills = div().flex().flex_wrap().gap(t.spacing.xs);
                for (oidx, opt) in options.iter().enumerate() {
                    let cid_opt = clip_id.to_string();
                    let pn_opt = param_name.to_string();
                    let opt_val = serde_json::json!(opt);
                    let is_active = opt == &val;
                    pills = pills.child(
                        Button::new(SharedString::from(format!(
                            "p-eopt-{clip_id}-{fx_idx}-{param_name}-{oidx}"
                        )))
                        .variant(if is_active {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        })
                        .size(ButtonSize::Sm)
                        .selected(is_active)
                        .disabled(disabled)
                        .label(opt.clone())
                        .on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                this.set_effect_param_value(
                                    &cid_opt,
                                    fx_idx,
                                    &pn_opt,
                                    opt_val.clone(),
                                    cx,
                                );
                            },
                        )),
                    );
                }
                row.below(pills).into_any_element()
            } else {
                let cid_prev = clip_id.to_string();
                let cid_next = clip_id.to_string();
                let pn_prev = param_name.to_string();
                let pn_next = param_name.to_string();

                let stepper = div()
                    .flex()
                    .items_center()
                    .gap(t.spacing.xs)
                    .child(
                        IconButton::new(
                            SharedString::from(format!("p-eprev-{clip_id}-{fx_idx}-{param_name}")),
                            IconName::ChevronLeft,
                        )
                        .variant(ButtonVariant::Ghost)
                        .size(ButtonSize::Sm)
                        .disabled(disabled)
                        .tooltip(t!("inspector.effects.prev_option").into_owned())
                        .on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                this.step_effect_param(&cid_prev, fx_idx, &pn_prev, -1, cx);
                            },
                        )),
                    )
                    .child(
                        div()
                            .max_w(px(FIT_MODE_PILL_MAX_W_PX))
                            .truncate()
                            .text_size(t.typography.caption)
                            .text_color(t.colors.accent_text)
                            .child(SharedString::from(val)),
                    )
                    .child(
                        IconButton::new(
                            SharedString::from(format!("p-enext-{clip_id}-{fx_idx}-{param_name}")),
                            IconName::ChevronRight,
                        )
                        .variant(ButtonVariant::Ghost)
                        .size(ButtonSize::Sm)
                        .disabled(disabled)
                        .tooltip(t!("inspector.effects.next_option").into_owned())
                        .on_click(cx.listener(
                            move |this, _: &ClickEvent, _, cx| {
                                this.step_effect_param(&cid_next, fx_idx, &pn_next, 1, cx);
                            },
                        )),
                    );

                row.inline(stepper).into_any_element()
            }
        }
        EffectParamKind::ColorHex { default } => {
            let val = current
                .and_then(|v| v.as_str())
                .unwrap_or(default.as_str())
                .to_string();
            let swatch_color = gpui::rgb(parse_hex_color_rgb(&val));

            let mut swatches = div().flex().flex_wrap().items_center().gap(t.spacing.xs);
            for (sidx, &hex) in STUDIO_COLOR_PALETTE.iter().enumerate() {
                let cid_c = clip_id.to_string();
                let pn_c = param_name.to_string();
                let c_val = serde_json::json!(hex);
                let is_active = val.eq_ignore_ascii_case(hex);
                swatches = swatches.child(
                    div()
                        .id(SharedString::from(format!(
                            "p-col-{clip_id}-{fx_idx}-{param_name}-{sidx}"
                        )))
                        .w(px(COLOR_SWATCH_SIZE_PX))
                        .h(px(COLOR_SWATCH_SIZE_PX))
                        .rounded(t.radii.sm)
                        .when(!disabled, |el| el.cursor_pointer())
                        .bg(gpui::rgb(parse_hex_color_rgb(hex)))
                        .border_2()
                        .border_color(if is_active {
                            t.colors.accent
                        } else {
                            t.colors.border.subtle
                        })
                        .when(!disabled, |el| {
                            el.on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                    this.set_effect_param_value(
                                        &cid_c,
                                        fx_idx,
                                        &pn_c,
                                        c_val.clone(),
                                        cx,
                                    );
                                    cx.stop_propagation();
                                }),
                            )
                        }),
                );
            }

            let preview = div()
                .flex()
                .items_center()
                .gap(t.spacing.xs)
                .child(
                    div()
                        .w(px(COLOR_SWATCH_PREVIEW_PX))
                        .h(px(COLOR_SWATCH_PREVIEW_PX))
                        .rounded(t.radii.sm)
                        .bg(swatch_color)
                        .border_1()
                        .border_color(t.colors.border.strong),
                )
                .child(
                    div()
                        .font_family("Menlo")
                        .text_size(t.typography.caption)
                        .text_color(t.colors.text.primary)
                        .child(SharedString::from(val)),
                );

            PropertyRow::new(
                SharedString::from(format!("fx-pc-{clip_id}-{fx_idx}-{param_name}")),
                param_label.to_string(),
            )
            .disabled(disabled)
            .inline(preview)
            .below(swatches)
            .into_any_element()
        }
        EffectParamKind::String { default } => {
            let val = current
                .and_then(|v| v.as_str())
                .unwrap_or(default.as_str())
                .to_string();
            let cid_r = clip_id.to_string();
            let pn_r = param_name.to_string();
            let def_val = serde_json::json!(default);
            let entity = cx.entity();

            PropertyRow::new(
                SharedString::from(format!("fx-ps-{clip_id}-{fx_idx}-{param_name}")),
                param_label.to_string(),
            )
            .can_reset(&val != default)
            .disabled(disabled)
            .on_reset(move |_, cx| {
                let cid = cid_r.clone();
                let pn = pn_r.clone();
                let dv = def_val.clone();
                entity.update(cx, |view, cx| {
                    view.set_effect_param_value(&cid, fx_idx, &pn, dv, cx);
                });
            })
            .inline(
                div()
                    .max_w(px(VALUE_BADGE_MAX_W_PX))
                    .truncate()
                    .text_size(t.typography.caption)
                    .text_color(t.colors.text.secondary)
                    .child(SharedString::from(val)),
            )
            .into_any_element()
        }
    }
}

pub(crate) fn render_captions_section(
    this: &VivaWorkbench,
    clip: &Clip,
    _window: &mut Window,
    cx: &mut Context<VivaWorkbench>,
) -> AnyElement {
    let t = cx.viva_theme().clone();
    let none_text = t!("common.label.none").into_owned();
    let mut children: Vec<AnyElement> = Vec::new();

    if clip.anchor_start.is_none()
        && clip.anchor_end.is_none()
        && clip.link_group.is_none()
        && !matches!(clip.kind, ClipKind::Component { .. })
    {
        children.push(
            div()
                .text_size(t.typography.caption)
                .text_color(t.colors.text.tertiary)
                .child(t!("inspector.captions.no_anchors").into_owned())
                .into_any_element(),
        );
    } else {
        children.push(
            PropertyRow::new(
                SharedString::from(format!("cap-start-{}", clip.id)),
                t!("inspector.captions.anchor_start").into_owned(),
            )
            .value_text(
                clip.anchor_start
                    .clone()
                    .unwrap_or_else(|| none_text.clone()),
            )
            .into_any_element(),
        );
        children.push(
            PropertyRow::new(
                SharedString::from(format!("cap-end-{}", clip.id)),
                t!("inspector.captions.anchor_end").into_owned(),
            )
            .value_text(clip.anchor_end.clone().unwrap_or_else(|| none_text.clone()))
            .into_any_element(),
        );
        if let Some(ref grp) = clip.link_group {
            children.push(
                PropertyRow::new(
                    SharedString::from(format!("cap-link-{}", clip.id)),
                    t!("inspector.captions.link_group").into_owned(),
                )
                .value_text(grp.clone())
                .into_any_element(),
            );
        }
        if let ClipKind::Component {
            ref composition_src,
            backend,
            ref variables,
            ..
        } = clip.kind
        {
            children.push(
                PropertyRow::new(
                    SharedString::from(format!("cap-src-{}", clip.id)),
                    t!("inspector.captions.component_src").into_owned(),
                )
                .value_text(composition_src.clone())
                .into_any_element(),
            );
            children.push(
                PropertyRow::new(
                    SharedString::from(format!("cap-backend-{}", clip.id)),
                    t!("inspector.captions.backend").into_owned(),
                )
                .value_text(backend.as_str().to_string())
                .into_any_element(),
            );
            for (k, v) in variables {
                children.push(
                    PropertyRow::new(
                        SharedString::from(format!("cap-var-{}-{k}", clip.id)),
                        k.clone(),
                    )
                    .value_text(v.to_string())
                    .into_any_element(),
                );
            }
        }
    }

    render_collapsible_section(
        InspectorSection::Captions,
        t!("inspector.section.captions").into_owned().into(),
        IconName::Captions,
        None,
        this.inspector_ui_state()
            .is_section_open(InspectorSection::Captions),
        children,
        cx,
    )
}

fn friendly_analysis_label(analysis_key: &str) -> String {
    match analysis_key {
        "speech.transcript" | "speech.asr" => t!("inspector.ai.cat_speech").into_owned(),
        "visual.description" | "visual.scene" => t!("inspector.ai.cat_visual").into_owned(),
        "visual.ocr" => t!("inspector.ai.cat_ocr").into_owned(),
        "audio.events" | "audio.music" | "audio.beats" => t!("inspector.ai.cat_audio").into_owned(),
        "vision.face" | "vision.person" => t!("inspector.ai.cat_face").into_owned(),
        _ => t!("inspector.ai.cat_other").into_owned(),
    }
}

fn find_matching_asset<'a>(
    clip: &Clip,
    assets: &'a BTreeMap<String, MediaAssetEntry>,
) -> Option<&'a MediaAssetEntry> {
    let src = match &clip.kind {
        ClipKind::Video { src, .. } | ClipKind::Audio { src, .. } | ClipKind::Image { src } => src,
        ClipKind::Component { .. } => return None,
    };
    assets
        .get(src)
        .or_else(|| assets.values().find(|a| a.media_path == *src))
}

pub(crate) fn render_ai_analysis_section(
    this: &VivaWorkbench,
    clip: &Clip,
    _window: &mut Window,
    cx: &mut Context<VivaWorkbench>,
) -> AnyElement {
    let t = cx.viva_theme().clone();
    let matched_asset = find_matching_asset(clip, &this.media_map.assets);
    let observations: Vec<&MediaObservation> = if let Some(asset) = matched_asset {
        this.media_map
            .observations
            .iter()
            .filter(|o| o.asset_id == asset.asset_id)
            .collect()
    } else {
        Vec::new()
    };

    let mut children: Vec<AnyElement> = Vec::new();
    let total_count =
        observations.len() + matched_asset.map(|a| a.analyzed_spans.len()).unwrap_or(0);

    if let Some(asset) = matched_asset
        && !asset.words.is_empty()
    {
        let wc = asset.words.len();
        let words_label = if wc == 1 {
            t!("inspector.ai.words_count_one", count = wc).into_owned()
        } else {
            t!("inspector.ai.words_count_other", count = wc).into_owned()
        };
        children.push(status_pill(
            SharedString::from(words_label),
            BadgeVariant::Info,
            Some(IconName::Captions),
        ));
    }

    if total_count == 0 {
        children.push(
            div()
                .text_size(t.typography.caption)
                .text_color(t.colors.text.tertiary)
                .child(t!("inspector.ai.empty").into_owned())
                .into_any_element(),
        );
    } else {
        for (idx, obs) in observations.iter().take(12).enumerate() {
            let jump_t = obs.start_sec;
            let cat_label = friendly_analysis_label(&obs.analysis_key);
            children.push(
                div()
                    .id(SharedString::from(format!("insp-ai-obs-{idx}")))
                    .w_full()
                    .p(t.spacing.sm)
                    .rounded(t.radii.md)
                    .bg(t.colors.bg.elevated)
                    .border_1()
                    .border_color(t.colors.border.subtle)
                    .hover(|s| s.bg(t.colors.bg.hover))
                    .cursor_pointer()
                    .flex()
                    .flex_col()
                    .gap(t.spacing.xs)
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                            this.stop_playback();
                            this.playhead_sec = jump_t.clamp(0.0, this.doc.duration);
                            this.refresh_preview();
                            cx.stop_propagation();
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(t.spacing.xs)
                            .child(
                                div()
                                    .text_size(t.typography.caption)
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(t.colors.accent_text)
                                    .child(SharedString::from(cat_label)),
                            )
                            .child(
                                div()
                                    .font_family("Menlo")
                                    .text_size(t.typography.caption)
                                    .text_color(t.colors.text.tertiary)
                                    .child(SharedString::from(format!(
                                        "{:.1}s – {:.1}s",
                                        obs.start_sec, obs.end_sec
                                    ))),
                            ),
                    )
                    .child(
                        div()
                            .text_size(t.typography.caption)
                            .text_color(t.colors.text.secondary)
                            .child(SharedString::from(obs.text.clone())),
                    )
                    .into_any_element(),
            );
        }
    }

    render_collapsible_section(
        InspectorSection::AiAnalysis,
        t!("inspector.section.ai_analysis").into_owned().into(),
        IconName::Cpu,
        if total_count > 0 {
            Some(SharedString::from(format!("{total_count}")))
        } else {
            None
        },
        this.inspector_ui_state()
            .is_section_open(InspectorSection::AiAnalysis),
        children,
        cx,
    )
}

pub(crate) fn render_empty_inspector_state(cx: &App) -> AnyElement {
    let t = cx.viva_theme();
    div()
        .w_full()
        .flex_1()
        .flex()
        .items_center()
        .justify_center()
        .p(t.spacing.lg)
        .child(
            EmptyState::new(t!("inspector.empty.title").into_owned())
                .icon(IconName::SlidersHorizontal)
                .description(t!("inspector.empty.description").into_owned()),
        )
        .into_any_element()
}
