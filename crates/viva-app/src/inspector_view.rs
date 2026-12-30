//! Right Clip Inspector (Interactive Parameter Controls for Every EffectInstance).

use gpui::{
    Bounds, Context, CursorStyle, MouseButton, MouseDownEvent, Pixels, SharedString, Window, div,
    prelude::*, px, rgb,
};
use std::collections::BTreeMap;
use viva_effects::{EffectParamKind, global_catalog};
use viva_timeline::ClipKind;

use crate::workbench::{VivaWorkbench, action_btn};

// Re-export helpers moved during mechanical split so existing callers keep compiling unchanged.
#[allow(unused_imports)]
pub use crate::browser_view::{
    effect_matches_search, group_coreai_models_by_capability, group_coreai_panel_operators,
    import_local_media_file,
};
#[allow(unused_imports)]
pub use crate::transcript_view::{
    excise_speech_words, excise_time_span_on_main_track, excise_transcript_observation,
    transcribe_asset_audio_to_media_map,
};

#[derive(Debug, Clone)]
pub struct ParamSliderDragState {
    pub clip_id: String,
    pub fx_idx: usize,
    pub param_name: String,
    pub min: f64,
    pub max: f64,
    pub is_int: bool,
    pub bounds: Bounds<Pixels>,
}

/// Maps a mouse window-space X coordinate across `[bar_left_x, bar_left_x + bar_width]` into a
/// clamped `Float` or `Int` JSON parameter value inside `[min, max]`.
pub fn slider_x_to_param_value(
    mouse_x: f32,
    bar_left_x: f32,
    bar_width: f32,
    min: f64,
    max: f64,
    is_int: bool,
) -> serde_json::Value {
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    let ratio = ((mouse_x - bar_left_x) / bar_width.max(1.0)).clamp(0.0, 1.0) as f64;
    let raw = lo + ratio * (hi - lo);
    if is_int {
        serde_json::json!(raw.round().clamp(lo, hi) as i64)
    } else {
        let rounded = (raw * 1000.0).round() / 1000.0;
        serde_json::json!(rounded.clamp(lo, hi))
    }
}

pub const STUDIO_COLOR_PALETTE: &[&str] = &[
    "#FFFFFF", "#38BDF8", "#F59E0B", "#EF4444", "#10B981", "#A855F7", "#F43F5E", "#0F172A",
];

/// Produces the canonical default JSON value for an `EffectParamKind`.
pub fn default_param_value(kind: &EffectParamKind) -> serde_json::Value {
    match kind {
        EffectParamKind::Float { default, .. } => serde_json::json!(default),
        EffectParamKind::Int { default, .. } => serde_json::json!(default),
        EffectParamKind::Bool { default } => serde_json::json!(default),
        EffectParamKind::ColorHex { default } => serde_json::json!(default),
        EffectParamKind::Enum { default, .. } => serde_json::json!(default),
        EffectParamKind::String { default } => serde_json::json!(default),
    }
}

/// Computes a clean step size for floating-point parameters based on their `[min, max]` range.
pub fn float_step_for_range(min: f64, max: f64) -> f64 {
    let span = (max - min).abs();
    if span <= 1e-9 {
        0.0
    } else if span <= 1.0 {
        0.05
    } else if span <= 5.0 {
        0.1
    } else if span <= 20.0 {
        0.5
    } else if span <= 100.0 {
        5.0
    } else if span <= 360.0 {
        15.0
    } else {
        (span / 20.0).round().max(1.0)
    }
}

/// Steps and clamps an effect parameter value strictly within the bounds defined by `EffectParamKind`.
pub fn clamp_and_step_param(
    kind: &EffectParamKind,
    current: Option<&serde_json::Value>,
    delta_steps: i32,
) -> serde_json::Value {
    match kind {
        EffectParamKind::Float { min, max, default } => {
            let (lo, hi) = if min <= max {
                (*min, *max)
            } else {
                (*max, *min)
            };
            let base = current.and_then(|v| v.as_f64()).unwrap_or(*default);
            let step = float_step_for_range(lo, hi);
            let stepped = (base + step * delta_steps as f64).clamp(lo, hi);
            let rounded = (stepped * 10_000.0).round() / 10_000.0;
            serde_json::json!(rounded.clamp(lo, hi))
        }
        EffectParamKind::Int { min, max, default } => {
            let (lo, hi) = if min <= max {
                (*min, *max)
            } else {
                (*max, *min)
            };
            let base = current
                .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
                .unwrap_or(*default);
            let span = (hi - lo).max(0);
            let step = if span <= 20 {
                1
            } else if span <= 100 {
                5
            } else {
                (span / 20).max(1)
            };
            let stepped = base
                .saturating_add(step.saturating_mul(delta_steps as i64))
                .clamp(lo, hi);
            serde_json::json!(stepped)
        }
        EffectParamKind::Bool { default } => {
            let base = current.and_then(|v| v.as_bool()).unwrap_or(*default);
            let next = if delta_steps % 2 != 0 { !base } else { base };
            serde_json::json!(next)
        }
        EffectParamKind::Enum { options, default } => {
            if options.is_empty() {
                return serde_json::json!(default);
            }
            let base = current.and_then(|v| v.as_str()).unwrap_or(default.as_str());
            let cur_idx = options.iter().position(|opt| opt == base).unwrap_or(0) as isize;
            let len = options.len() as isize;
            let next_idx = (cur_idx + delta_steps as isize).rem_euclid(len) as usize;
            serde_json::json!(options[next_idx])
        }
        EffectParamKind::ColorHex { default } => {
            let base = current.and_then(|v| v.as_str()).unwrap_or(default.as_str());
            let mut palette: Vec<String> = Vec::with_capacity(STUDIO_COLOR_PALETTE.len() + 1);
            if !STUDIO_COLOR_PALETTE
                .iter()
                .any(|c| c.eq_ignore_ascii_case(default))
            {
                palette.push(default.clone());
            }
            for &hex in STUDIO_COLOR_PALETTE {
                palette.push(hex.to_string());
            }
            let cur_idx = palette
                .iter()
                .position(|c| c.eq_ignore_ascii_case(base))
                .unwrap_or(0) as isize;
            let next_idx =
                (cur_idx + delta_steps as isize).rem_euclid(palette.len() as isize) as usize;
            serde_json::json!(palette[next_idx])
        }
        EffectParamKind::String { default } => {
            let base = current.and_then(|v| v.as_str()).unwrap_or(default.as_str());
            serde_json::json!(base)
        }
    }
}

/// Parses `#RRGGBB` (or `RRGGBB`) hex strings into a 24-bit `0xRRGGBB` integer for GPUI `rgb()`.
pub fn parse_hex_color_rgb(hex: &str) -> u32 {
    let trimmed = hex.trim().trim_start_matches('#');
    if trimmed.len() >= 6 {
        u32::from_str_radix(&trimmed[..6], 16).unwrap_or(0x38BDF8)
    } else {
        0x38BDF8
    }
}

impl VivaWorkbench {
    pub(crate) fn step_effect_param(
        &mut self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        delta_steps: i32,
        cx: &mut Context<Self>,
    ) {
        let mut updated_desc = None;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法修改特效参数", track.name);
                    cx.notify();
                    return;
                }
                if let Some(fx) = clip.effects.get_mut(fx_idx)
                    && let Some(manifest) = global_catalog().get(&fx.effect_type)
                    && let Some(spec) = manifest.params.iter().find(|p| p.name == param_name)
                {
                    let next_val =
                        clamp_and_step_param(&spec.kind, fx.params.get(param_name), delta_steps);
                    fx.params.insert(param_name.to_string(), next_val.clone());
                    updated_desc = Some(format!(
                        "调整 {} 的 {} = {}",
                        manifest.name, spec.label, next_val
                    ));
                }
                break;
            }
        }
        if let Some(msg) = updated_desc {
            self.commit_doc_coalesced(&msg, clip_id, param_name);
            cx.notify();
        }
    }

    pub(crate) fn set_effect_param_value(
        &mut self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        value: serde_json::Value,
        cx: &mut Context<Self>,
    ) {
        self.set_effect_param_value_inner(clip_id, fx_idx, param_name, value, false, cx);
    }

    pub(crate) fn set_effect_param_value_coalesced(
        &mut self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        value: serde_json::Value,
        cx: &mut Context<Self>,
    ) {
        self.set_effect_param_value_inner(clip_id, fx_idx, param_name, value, true, cx);
    }

    fn set_effect_param_value_inner(
        &mut self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        value: serde_json::Value,
        coalesce: bool,
        cx: &mut Context<Self>,
    ) {
        let mut updated_desc = None;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法修改特效参数", track.name);
                    cx.notify();
                    return;
                }
                if let Some(fx) = clip.effects.get_mut(fx_idx) {
                    if fx.params.get(param_name) == Some(&value) {
                        return;
                    }
                    fx.params.insert(param_name.to_string(), value.clone());
                    updated_desc = Some(format!(
                        "设置 {} 参数 {} = {}",
                        fx.effect_type, param_name, value
                    ));
                }
                break;
            }
        }
        if let Some(msg) = updated_desc {
            if coalesce {
                self.commit_doc_coalesced(&msg, clip_id, param_name);
            } else {
                self.commit_doc(&msg);
            }
            cx.notify();
        }
    }

    pub(crate) fn set_clip_volume_coalesced(
        &mut self,
        clip_id: &str,
        volume: f64,
        hot_restart_now: bool,
        cx: &mut Context<Self>,
    ) {
        let clamped = ((volume.clamp(0.0, 2.0)) * 100.0).round() / 100.0;
        let mut changed = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法调整音量", track.name);
                    cx.notify();
                    return;
                }
                let prev = clip.volume.unwrap_or(1.0);
                if (prev - clamped).abs() < 1e-4 {
                    return;
                }
                clip.volume = Some(clamped);
                changed = true;
                break;
            }
        }
        if changed {
            self.commit_doc_coalesced(
                &format!("调整片段 {clip_id} 音量 = {:.0}%", clamped * 100.0),
                clip_id,
                "__clip_volume__",
            );
            if hot_restart_now && self.is_playing {
                self.hot_restart_playback_audio(cx);
            }
            cx.notify();
        }
    }

    pub(crate) fn step_clip_volume(&mut self, clip_id: &str, delta: f64, cx: &mut Context<Self>) {
        let current = self
            .doc
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id == clip_id)
            .and_then(|c| c.volume)
            .unwrap_or(1.0);
        self.set_clip_volume_coalesced(clip_id, current + delta, true, cx);
    }

    pub(crate) fn toggle_effect_enabled(
        &mut self,
        clip_id: &str,
        fx_idx: usize,
        cx: &mut Context<Self>,
    ) {
        let mut updated_desc = None;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法切换特效", track.name);
                    cx.notify();
                    return;
                }
                if let Some(fx) = clip.effects.get_mut(fx_idx) {
                    fx.enabled = !fx.enabled;
                    updated_desc = Some(format!(
                        "{}特效 {}",
                        if fx.enabled { "启用" } else { "禁用" },
                        fx.effect_type
                    ));
                }
                break;
            }
        }
        if let Some(msg) = updated_desc {
            self.commit_doc(&msg);
            cx.notify();
        }
    }

    pub(crate) fn remove_effect(&mut self, clip_id: &str, fx_idx: usize, cx: &mut Context<Self>) {
        let mut removed_type = None;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法移除特效", track.name);
                    cx.notify();
                    return;
                }
                if fx_idx < clip.effects.len() {
                    let removed = clip.effects.remove(fx_idx);
                    removed_type = Some(removed.effect_type);
                }
                break;
            }
        }
        if let Some(fx_type) = removed_type {
            self.commit_doc(&format!("从 {clip_id} 移除特效 {fx_type}"));
            cx.notify();
        }
    }

    pub(crate) fn render_clip_inspector(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let selected_clip = self.selected_clip_id.as_ref().and_then(|id| {
            self.doc
                .tracks
                .iter()
                .flat_map(|t| t.clips.iter())
                .find(|c| &c.id == id)
        });

        let mut content = div().p_3().flex().flex_col().gap_2();

        // Dismissible QA Review Result Card (`self.last_qa`)
        if let Some(ref qa) = self.last_qa {
            let mut qa_card = div()
                .p_2()
                .rounded_md()
                .bg(rgb(if qa.passed { 0x0B1E1B } else { 0x241217 }))
                .border_1()
                .border_color(rgb(if qa.passed { 0x059669 } else { 0xDC2626 }))
                .flex()
                .flex_col()
                .gap_1p5()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_1()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .items_center()
                                .gap_1p5()
                                .child(
                                    div()
                                        .flex_shrink_0()
                                        .px_1p5()
                                        .py_0p5()
                                        .rounded_sm()
                                        .bg(rgb(if qa.passed { 0x065F46 } else { 0x991B1B }))
                                        .text_xs()
                                        .text_color(rgb(if qa.passed {
                                            0xECFDF5
                                        } else {
                                            0xFEE2E2
                                        }))
                                        .child(if qa.passed {
                                            "✓ 质检通过"
                                        } else {
                                            "✗ 存在错误"
                                        }),
                                )
                                .child(
                                    div()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .whitespace_nowrap()
                                        .truncate()
                                        .text_xs()
                                        .text_color(rgb(0xE2E8F0))
                                        .child("成片质检报告"),
                                ),
                        )
                        .child(mini_btn(
                            "btn-qa-dismiss".to_string(),
                            "✕ 收起",
                            0x334155,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.last_qa = None;
                                cx.notify();
                            }),
                        )),
                )
                .child(div().text_xs().text_color(rgb(0xCBD5E1)).child(format!(
                    "抽样 {} 帧 · 平均亮度 {:.1}/255 · 告警 {} 项",
                    qa.frames_sampled,
                    qa.mean_luma,
                    qa.issues.len()
                )));

            if let Some(ref audio) = qa.audio {
                qa_card = qa_card.child(div().text_xs().text_color(rgb(0x7DD3FC)).child(format!(
                    "🔊 {:.1} LUFS · True Peak {:.1} dBFS · 削波 {} 样本",
                    audio.integrated_lufs, audio.true_peak_dbfs, audio.clipping_sample_count
                )));
            }

            if qa.issues.is_empty() {
                qa_card = qa_card.child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x6EE7B7))
                        .child("未检测到黑帧、冻结、频闪或音频异常"),
                );
            } else {
                for (iidx, issue) in qa.issues.iter().enumerate() {
                    let jump_t = issue.start_sec;
                    let check_tag = issue.check.clone();
                    let sev_bg = match issue.severity.as_str() {
                        "error" => 0x991B1B,
                        "warning" => 0x92400E,
                        _ => 0x1E293B,
                    };
                    qa_card = qa_card.child(
                        div()
                            .id(SharedString::from(format!("qa-issue-{iidx}")))
                            .p_1p5()
                            .rounded_sm()
                            .cursor_pointer()
                            .bg(rgb(0x111622))
                            .hover(|s| s.bg(rgb(0x1B2436)))
                            .border_1()
                            .border_color(rgb(0x1E293B))
                            .flex()
                            .flex_col()
                            .gap_0p5()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                    this.stop_playback();
                                    this.playhead_sec = jump_t.clamp(0.0, this.doc.duration);
                                    this.status_banner =
                                        format!("跳转至质检告警 [{check_tag}] ({jump_t:.2}s)");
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
                                    .gap_1()
                                    .child(
                                        div()
                                            .px_1()
                                            .rounded_sm()
                                            .bg(rgb(sev_bg))
                                            .text_xs()
                                            .text_color(rgb(0xF8FAFC))
                                            .child(SharedString::from(format!(
                                                "{} · {}",
                                                issue.severity, issue.check
                                            ))),
                                    )
                                    .child(
                                        div()
                                            .flex_shrink_0()
                                            .font_family("Menlo")
                                            .text_xs()
                                            .text_color(rgb(0x38BDF8))
                                            .child(SharedString::from(format!(
                                                "{:.2}s ↗",
                                                issue.start_sec
                                            ))),
                                    ),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0xCBD5E1))
                                    .child(SharedString::from(issue.detail.clone())),
                            ),
                    );
                }
            }

            content = content.child(qa_card);
        }

        if let Some(clip) = selected_clip {
            let clip_id = clip.id.clone();
            content = content
                .child(div().text_xs().text_color(rgb(0x38BDF8)).child(format!(
                    "片段检查器 · {} ({:.2}s – {:.2}s, 时长 {:.2}s)",
                    clip.id,
                    clip.start,
                    clip.end(),
                    clip.duration
                )))
                .child(div().text_xs().text_color(rgb(0xCBD5E1)).child(format!(
                    "已挂载特效 ({}) · 逐词锚点: {}",
                    clip.effects.len(),
                    clip.anchor_start.as_deref().unwrap_or("无")
                )))
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap_1()
                        .child(action_btn(
                            "lut-apple2",
                            "Apple Log 2",
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.set_selected_lut_preset("sdr-apple2", cx);
                            }),
                        ))
                        .child(action_btn(
                            "lut-sony",
                            "Sony S-Log3",
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.set_selected_lut_preset("sdr-sony", cx);
                            }),
                        ))
                        .child(action_btn(
                            "lut-dlog",
                            "DJI D-Log M",
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.set_selected_lut_preset("sdr-dlogm-pocket3", cx);
                            }),
                        ))
                        .child(action_btn(
                            "lut-clog",
                            "Canon C-Log3",
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.set_selected_lut_preset("sdr-clog3", cx);
                            }),
                        )),
                );

            // Live audio volume slider for `<audio>` and `<video>` clips (hot-updates during playback)
            if matches!(clip.kind, ClipKind::Audio { .. } | ClipKind::Video { .. }) {
                let vol = clip.volume.unwrap_or(1.0).clamp(0.0, 2.0);
                let vol_ratio = (vol / 2.0).clamp(0.0, 1.0) as f32;
                let cid_vm = clip_id.clone();
                let cid_vp = clip_id.clone();
                let cid_vr = clip_id.clone();

                content = content.child(
                    div()
                        .p_2()
                        .rounded_md()
                        .bg(rgb(0x131A29))
                        .border_1()
                        .border_color(rgb(0x243047))
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap_2()
                                .text_xs()
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .whitespace_nowrap()
                                        .truncate()
                                        .text_color(rgb(0x94A3B8))
                                        .child("🔊 片段音量"),
                                )
                                .child(
                                    div()
                                        .flex_shrink_0()
                                        .flex()
                                        .items_center()
                                        .gap_1()
                                        .child(div().text_color(rgb(0x38BDF8)).child(
                                            SharedString::from(format!("{:.0}%", vol * 100.0)),
                                        ))
                                        .child(mini_btn(
                                            format!("vol-sub-{clip_id}"),
                                            "-",
                                            0x1E293B,
                                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                                this.step_clip_volume(&cid_vm, -0.1, cx);
                                            }),
                                        ))
                                        .child(mini_btn(
                                            format!("vol-add-{clip_id}"),
                                            "+",
                                            0x1E293B,
                                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                                this.step_clip_volume(&cid_vp, 0.1, cx);
                                            }),
                                        ))
                                        .child(mini_btn(
                                            format!("vol-rst-{clip_id}"),
                                            "↺",
                                            0x161E2E,
                                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                                this.set_clip_volume_coalesced(
                                                    &cid_vr, 1.0, true, cx,
                                                );
                                            }),
                                        )),
                                ),
                        )
                        .child(self.render_draggable_slider(
                            &clip_id,
                            usize::MAX,
                            "__clip_volume__",
                            0.0,
                            2.0,
                            vol_ratio,
                            false,
                            cx,
                        )),
                );
            }

            let catalog = global_catalog();
            for (fx_idx, fx) in clip.effects.iter().enumerate() {
                let manifest = catalog.get(&fx.effect_type);
                let fx_title = manifest
                    .map(|m| m.name.clone())
                    .unwrap_or_else(|| fx.effect_type.clone());
                let cid_toggle = clip_id.clone();
                let cid_remove = clip_id.clone();

                let mut fx_card = div()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(if fx.enabled { 0x131A29 } else { 0x0F131C }))
                    .border_1()
                    .border_color(rgb(if fx.enabled { 0x243047 } else { 0x1E293B }))
                    .flex()
                    .flex_col()
                    .gap_1p5()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_1()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .truncate()
                                    .text_xs()
                                    .text_color(rgb(if fx.enabled { 0xF1F5F9 } else { 0x64748B }))
                                    .child(SharedString::from(fx_title)),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .child(mini_btn(
                                        format!("fx-en-{clip_id}-{fx_idx}"),
                                        if fx.enabled { "开" } else { "关" },
                                        if fx.enabled { 0x065F46 } else { 0x334155 },
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.toggle_effect_enabled(&cid_toggle, fx_idx, cx);
                                        }),
                                    ))
                                    .child(mini_btn(
                                        format!("fx-rm-{clip_id}-{fx_idx}"),
                                        "×",
                                        0x7F1D1D,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.remove_effect(&cid_remove, fx_idx, cx);
                                        }),
                                    )),
                            ),
                    );

                if let Some(m) = manifest {
                    for spec in &m.params {
                        fx_card = fx_card.child(self.render_param_row(
                            &clip_id,
                            fx_idx,
                            &spec.name,
                            &spec.label,
                            &spec.kind,
                            &fx.params,
                            cx,
                        ));
                    }
                } else {
                    for (k, v) in &fx.params {
                        fx_card = fx_card.child(
                            div()
                                .text_xs()
                                .text_color(rgb(0x94A3B8))
                                .child(SharedString::from(format!("{k}: {v}"))),
                        );
                    }
                }

                content = content.child(fx_card);
            }
        } else {
            content =
                content.child(div().text_xs().text_color(rgb(0x64748B)).child(
                    "未选中片段：点击下方时间线任意片段可实时调节所有特效参数与相机 Log LUT",
                ));
        }

        div()
            .id("inspector-scroll")
            .flex_1()
            .min_h(px(200.0))
            .overflow_scroll()
            .border_b_1()
            .border_color(rgb(0x1E293B))
            .child(content)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_param_row(
        &self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        param_label: &str,
        kind: &EffectParamKind,
        params: &BTreeMap<String, serde_json::Value>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let current = params.get(param_name);

        match kind {
            EffectParamKind::Float { min, max, default } => {
                let val = current.and_then(|v| v.as_f64()).unwrap_or(*default);
                let ratio = if (*max - *min).abs() > 1e-6 {
                    ((val - *min) / (*max - *min)).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let cid_m = clip_id.to_string();
                let cid_p = clip_id.to_string();
                let cid_r = clip_id.to_string();
                let pn_m = param_name.to_string();
                let pn_p = param_name.to_string();
                let pn_r = param_name.to_string();
                let def_val = serde_json::json!(default);

                div()
                    .flex()
                    .flex_col()
                    .gap_0p5()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .text_xs()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .truncate()
                                    .text_color(rgb(0x94A3B8))
                                    .child(SharedString::from(param_label.to_string())),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_color(rgb(0x38BDF8))
                                            .child(SharedString::from(format!("{val:.2}"))),
                                    )
                                    .child(mini_btn(
                                        format!("p-sub-{clip_id}-{fx_idx}-{param_name}"),
                                        "-",
                                        0x1E293B,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.step_effect_param(&cid_m, fx_idx, &pn_m, -1, cx);
                                        }),
                                    ))
                                    .child(mini_btn(
                                        format!("p-add-{clip_id}-{fx_idx}-{param_name}"),
                                        "+",
                                        0x1E293B,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.step_effect_param(&cid_p, fx_idx, &pn_p, 1, cx);
                                        }),
                                    ))
                                    .child(mini_btn(
                                        format!("p-rst-{clip_id}-{fx_idx}-{param_name}"),
                                        "↺",
                                        0x161E2E,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.set_effect_param_value(
                                                &cid_r,
                                                fx_idx,
                                                &pn_r,
                                                def_val.clone(),
                                                cx,
                                            );
                                        }),
                                    )),
                            ),
                    )
                    .child(self.render_draggable_slider(
                        clip_id,
                        fx_idx,
                        param_name,
                        *min,
                        *max,
                        ratio as f32,
                        false,
                        cx,
                    ))
            }
            EffectParamKind::Int { min, max, default } => {
                let val = current
                    .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f.round() as i64)))
                    .unwrap_or(*default);
                let ratio = if *max > *min {
                    ((val - *min) as f64 / (*max - *min) as f64).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let cid_m = clip_id.to_string();
                let cid_p = clip_id.to_string();
                let cid_r = clip_id.to_string();
                let pn_m = param_name.to_string();
                let pn_p = param_name.to_string();
                let pn_r = param_name.to_string();
                let def_val = serde_json::json!(default);

                div()
                    .flex()
                    .flex_col()
                    .gap_0p5()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .text_xs()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .truncate()
                                    .text_color(rgb(0x94A3B8))
                                    .child(SharedString::from(param_label.to_string())),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .child(
                                        div()
                                            .text_color(rgb(0x38BDF8))
                                            .child(SharedString::from(format!("{val}"))),
                                    )
                                    .child(mini_btn(
                                        format!("p-isub-{clip_id}-{fx_idx}-{param_name}"),
                                        "-",
                                        0x1E293B,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.step_effect_param(&cid_m, fx_idx, &pn_m, -1, cx);
                                        }),
                                    ))
                                    .child(mini_btn(
                                        format!("p-iadd-{clip_id}-{fx_idx}-{param_name}"),
                                        "+",
                                        0x1E293B,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.step_effect_param(&cid_p, fx_idx, &pn_p, 1, cx);
                                        }),
                                    ))
                                    .child(mini_btn(
                                        format!("p-irst-{clip_id}-{fx_idx}-{param_name}"),
                                        "↺",
                                        0x161E2E,
                                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                            this.set_effect_param_value(
                                                &cid_r,
                                                fx_idx,
                                                &pn_r,
                                                def_val.clone(),
                                                cx,
                                            );
                                        }),
                                    )),
                            ),
                    )
                    .child(self.render_draggable_slider(
                        clip_id,
                        fx_idx,
                        param_name,
                        *min as f64,
                        *max as f64,
                        ratio as f32,
                        true,
                        cx,
                    ))
            }
            EffectParamKind::Bool { default } => {
                let val = current.and_then(|v| v.as_bool()).unwrap_or(*default);
                let cid_t = clip_id.to_string();
                let pn_t = param_name.to_string();

                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .truncate()
                            .text_color(rgb(0x94A3B8))
                            .child(SharedString::from(param_label.to_string())),
                    )
                    .child(mini_btn(
                        format!("p-bool-{clip_id}-{fx_idx}-{param_name}"),
                        if val { "开启 ON" } else { "关闭 OFF" },
                        if val { 0x0284C7 } else { 0x1E293B },
                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                            this.step_effect_param(&cid_t, fx_idx, &pn_t, 1, cx);
                        }),
                    ))
            }
            EffectParamKind::Enum { options, default } => {
                let val = current
                    .and_then(|v| v.as_str())
                    .unwrap_or(default.as_str())
                    .to_string();
                let cid_prev = clip_id.to_string();
                let cid_next = clip_id.to_string();
                let pn_prev = param_name.to_string();
                let pn_next = param_name.to_string();

                let mut row = div().flex().flex_col().gap_1().child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .text_xs()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .truncate()
                                .text_color(rgb(0x94A3B8))
                                .child(SharedString::from(param_label.to_string())),
                        )
                        .child(
                            div()
                                .flex_shrink_0()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child(mini_btn(
                                    format!("p-eprev-{clip_id}-{fx_idx}-{param_name}"),
                                    "<",
                                    0x1E293B,
                                    cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                        this.step_effect_param(&cid_prev, fx_idx, &pn_prev, -1, cx);
                                    }),
                                ))
                                .child(
                                    div()
                                        .max_w(px(120.0))
                                        .overflow_hidden()
                                        .whitespace_nowrap()
                                        .truncate()
                                        .text_color(rgb(0x38BDF8))
                                        .child(SharedString::from(val.clone())),
                                )
                                .child(mini_btn(
                                    format!("p-enext-{clip_id}-{fx_idx}-{param_name}"),
                                    ">",
                                    0x1E293B,
                                    cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                        this.step_effect_param(&cid_next, fx_idx, &pn_next, 1, cx);
                                    }),
                                )),
                        ),
                );

                if options.len() <= 5 {
                    let mut pills = div().flex().flex_wrap().gap_1();
                    for (oidx, opt) in options.iter().enumerate() {
                        let cid_opt = clip_id.to_string();
                        let pn_opt = param_name.to_string();
                        let opt_val = serde_json::json!(opt);
                        let is_active = opt == &val;
                        pills = pills.child(
                            div()
                                .id(SharedString::from(format!(
                                    "p-eopt-{clip_id}-{fx_idx}-{param_name}-{oidx}"
                                )))
                                .px_1p5()
                                .py_0p5()
                                .rounded_sm()
                                .cursor_pointer()
                                .bg(rgb(if is_active { 0x0284C7 } else { 0x161E2E }))
                                .text_xs()
                                .text_color(rgb(if is_active { 0xFFFFFF } else { 0x94A3B8 }))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                        this.set_effect_param_value(
                                            &cid_opt,
                                            fx_idx,
                                            &pn_opt,
                                            opt_val.clone(),
                                            cx,
                                        );
                                        cx.stop_propagation();
                                    }),
                                )
                                .child(SharedString::from(opt.clone())),
                        );
                    }
                    row = row.child(pills);
                }
                row
            }
            EffectParamKind::ColorHex { default } => {
                let val = current
                    .and_then(|v| v.as_str())
                    .unwrap_or(default.as_str())
                    .to_string();
                let swatch_rgb = parse_hex_color_rgb(&val);
                let mut swatches = div().flex().flex_wrap().items_center().gap_1();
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
                            .w(px(16.0))
                            .h(px(16.0))
                            .rounded_sm()
                            .cursor_pointer()
                            .bg(rgb(parse_hex_color_rgb(hex)))
                            .border_2()
                            .border_color(rgb(if is_active { 0x38BDF8 } else { 0x1E293B }))
                            .on_mouse_down(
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
                            ),
                    );
                }

                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .text_xs()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .truncate()
                                    .text_color(rgb(0x94A3B8))
                                    .child(SharedString::from(param_label.to_string())),
                            )
                            .child(
                                div()
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .child(
                                        div()
                                            .w(px(12.0))
                                            .h(px(12.0))
                                            .rounded_sm()
                                            .bg(rgb(swatch_rgb))
                                            .border_1()
                                            .border_color(rgb(0x475569)),
                                    )
                                    .child(
                                        div()
                                            .text_color(rgb(0xCBD5E1))
                                            .child(SharedString::from(val)),
                                    ),
                            ),
                    )
                    .child(swatches)
            }
            EffectParamKind::String { default } => {
                let val = current
                    .and_then(|v| v.as_str())
                    .unwrap_or(default.as_str())
                    .to_string();
                let cid_r = clip_id.to_string();
                let pn_r = param_name.to_string();
                let def_val = serde_json::json!(default);

                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .truncate()
                            .text_color(rgb(0x94A3B8))
                            .child(SharedString::from(param_label.to_string())),
                    )
                    .child(
                        div()
                            .flex_shrink_0()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(
                                div()
                                    .max_w(px(140.0))
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .truncate()
                                    .text_color(rgb(0xCBD5E1))
                                    .child(SharedString::from(val)),
                            )
                            .child(mini_btn(
                                format!("p-srst-{clip_id}-{fx_idx}-{param_name}"),
                                "↺",
                                0x161E2E,
                                cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                    this.set_effect_param_value(
                                        &cid_r,
                                        fx_idx,
                                        &pn_r,
                                        def_val.clone(),
                                        cx,
                                    );
                                }),
                            )),
                    )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_draggable_slider(
        &self,
        clip_id: &str,
        fx_idx: usize,
        param_name: &str,
        min: f64,
        max: f64,
        ratio: f32,
        is_int: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        const SLIDER_W: f32 = 312.0;
        let clamped_ratio = ratio.clamp(0.0, 1.0);
        let fill_w = (clamped_ratio * SLIDER_W).clamp(2.0, SLIDER_W);
        let thumb_left = (clamped_ratio * SLIDER_W - 5.0).clamp(0.0, SLIDER_W - 10.0);

        let slider_key = format!("{clip_id}:{fx_idx}:{param_name}");
        let bounds_map_ref = self.slider_bounds_map.clone();
        let key_for_prepaint = slider_key.clone();
        let key_for_down = slider_key.clone();
        let cid_for_down = clip_id.to_string();
        let pname_for_down = param_name.to_string();

        div()
            .on_children_prepainted(move |bounds_list, _, _| {
                if let Some(first) = bounds_list.first().copied() {
                    bounds_map_ref
                        .lock()
                        .insert(key_for_prepaint.clone(), first);
                }
            })
            .child(
                div()
                    .id(SharedString::from(format!("slider-{slider_key}")))
                    .relative()
                    .w(px(SLIDER_W))
                    .h(px(14.0))
                    .flex()
                    .items_center()
                    .cursor(CursorStyle::ResizeLeftRight)
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                            window.focus(&this.focus_handle, cx);
                            let maybe_bounds =
                                this.slider_bounds_map.lock().get(&key_for_down).copied();
                            if let Some(bounds) = maybe_bounds {
                                let val = slider_x_to_param_value(
                                    f32::from(event.position.x),
                                    f32::from(bounds.origin.x),
                                    f32::from(bounds.size.width),
                                    min,
                                    max,
                                    is_int,
                                );
                                this.active_slider_drag = Some(ParamSliderDragState {
                                    clip_id: cid_for_down.clone(),
                                    fx_idx,
                                    param_name: pname_for_down.clone(),
                                    min,
                                    max,
                                    is_int,
                                    bounds,
                                });
                                if pname_for_down == "__clip_volume__" {
                                    if let Some(vol) = val.as_f64() {
                                        this.set_clip_volume_coalesced(
                                            &cid_for_down,
                                            vol,
                                            true,
                                            cx,
                                        );
                                    }
                                } else {
                                    this.set_effect_param_value_coalesced(
                                        &cid_for_down,
                                        fx_idx,
                                        &pname_for_down,
                                        val,
                                        cx,
                                    );
                                }
                            }
                            cx.stop_propagation();
                        }),
                    )
                    .child(
                        div()
                            .w(px(SLIDER_W))
                            .h(px(5.0))
                            .rounded_sm()
                            .bg(rgb(0x1E293B))
                            .child(div().w(px(fill_w)).h_full().rounded_sm().bg(rgb(0x38BDF8))),
                    )
                    .child(
                        div()
                            .absolute()
                            .left(px(thumb_left))
                            .top(px(2.0))
                            .w(px(10.0))
                            .h(px(10.0))
                            .rounded_full()
                            .bg(rgb(0xE0F2FE))
                            .border_1()
                            .border_color(rgb(0x0284C7)),
                    ),
            )
    }
}

fn mini_btn<F>(
    id: String,
    label: impl Into<SharedString>,
    bg_hex: u32,
    handler: F,
) -> impl IntoElement
where
    F: Fn(&MouseDownEvent, &mut Window, &mut gpui::App) + 'static,
{
    div()
        .id(SharedString::from(id))
        .flex_shrink_0()
        .whitespace_nowrap()
        .px_1p5()
        .py_0p5()
        .rounded_sm()
        .cursor_pointer()
        .bg(rgb(bg_hex))
        .hover(|s| s.opacity(0.85))
        .text_xs()
        .text_color(rgb(0xF8FAFC))
        .on_mouse_down(MouseButton::Left, move |event, window, cx| {
            handler(event, window, cx);
            cx.stop_propagation();
        })
        .child(label.into())
}
