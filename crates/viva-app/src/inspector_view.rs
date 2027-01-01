//! Inspector parameter math & mutation helpers (view lives in `crate::ui::inspector`).

use gpui::{Bounds, Context, Pixels};
use rust_i18n::t;
use viva_effects::{EffectParamKind, global_catalog};

use crate::ui::inspector::sections::{
    PARAM_FADE_IN, PARAM_FADE_OUT, PARAM_SPEED, PARAM_TX_OPACITY, PARAM_TX_ROTATION,
    PARAM_TX_SCALE_X, PARAM_TX_SCALE_Y, PARAM_TX_X, PARAM_TX_Y, PARAM_VOLUME,
};
use crate::workbench::VivaWorkbench;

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

fn is_virtual_inspector_param(param_name: &str) -> bool {
    matches!(
        param_name,
        PARAM_VOLUME
            | PARAM_FADE_IN
            | PARAM_FADE_OUT
            | PARAM_SPEED
            | PARAM_TX_X
            | PARAM_TX_Y
            | PARAM_TX_SCALE_X
            | PARAM_TX_SCALE_Y
            | PARAM_TX_ROTATION
            | PARAM_TX_OPACITY
    )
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
                    self.status_banner = t!("common.error.locked_track").into_owned();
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
                    updated_desc = Some(
                        t!(
                            "inspector.status.param_updated",
                            effect = manifest.name.as_str(),
                            param = spec.label.as_str(),
                            value = next_val.to_string()
                        )
                        .into_owned(),
                    );
                }
                break;
            }
        }
        if let Some(msg) = updated_desc {
            self.commit_doc_coalesced_async(&msg, clip_id, param_name, cx);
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
        if is_virtual_inspector_param(param_name) {
            self.apply_inspector_param_value(clip_id, fx_idx, param_name, value, coalesce, cx);
            return;
        }
        let mut updated_desc = None;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                if track.locked {
                    self.status_banner = t!("common.error.locked_track").into_owned();
                    cx.notify();
                    return;
                }
                if let Some(fx) = clip.effects.get_mut(fx_idx) {
                    if fx.params.get(param_name) == Some(&value) {
                        return;
                    }
                    fx.params.insert(param_name.to_string(), value.clone());
                    updated_desc = Some(
                        t!(
                            "inspector.status.param_set",
                            effect = fx.effect_type.as_str(),
                            param = param_name,
                            value = value.to_string()
                        )
                        .into_owned(),
                    );
                }
                break;
            }
        }
        if let Some(msg) = updated_desc {
            if coalesce {
                self.commit_doc_coalesced_async(&msg, clip_id, param_name, cx);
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
                    self.status_banner = t!("common.error.locked_track").into_owned();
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
            self.commit_doc_coalesced_async(
                &t!(
                    "inspector.status.volume_updated",
                    clip = clip_id,
                    percent = format!("{:.0}", clamped * 100.0)
                ),
                clip_id,
                PARAM_VOLUME,
                cx,
            );
            if hot_restart_now && self.is_playing {
                self.hot_restart_playback_audio(cx);
            }
            cx.notify();
        }
    }

    #[allow(dead_code)]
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
                    self.status_banner = t!("common.error.locked_track").into_owned();
                    cx.notify();
                    return;
                }
                if let Some(fx) = clip.effects.get_mut(fx_idx) {
                    fx.enabled = !fx.enabled;
                    updated_desc = Some(if fx.enabled {
                        t!(
                            "inspector.status.effect_enabled",
                            effect = fx.effect_type.as_str()
                        )
                        .into_owned()
                    } else {
                        t!(
                            "inspector.status.effect_disabled",
                            effect = fx.effect_type.as_str()
                        )
                        .into_owned()
                    });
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
                    self.status_banner = t!("common.error.locked_track").into_owned();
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
            self.commit_doc(&t!(
                "inspector.status.effect_removed",
                effect = fx_type.as_str(),
                clip = clip_id
            ));
            cx.notify();
        }
    }
}
