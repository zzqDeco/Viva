//! ADR-095 Built-in Caption Track Renderer (`components/flova-caption/index.html` & `viva-caption`).
//!
//! Renders deterministic, thread-safe Track-1 anti-aliased captions (full printable ASCII + CJK
//! ideographs/punctuation) without requiring HTML component files to be materialized on disk or
//! main-thread `WKWebView` access.

use serde_json::Value;
use std::collections::BTreeMap;
use viva_effects::RgbaFrame;
use viva_timeline::{Clip, ClipKind, Track};

const ENTRANCE_DURATION_SEC: f64 = 0.30;

/// Positioning mode for ADR-095 captions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CaptionPosition {
    Bottom,
    Center,
    Top,
    Free { x_pct: f32, y_pct: f32 },
}

/// Entrance animation mode over the first 0.3s of `local_t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptionAnimation {
    None,
    Fade,
    Pop,
    Slide,
}

/// Resolved ADR-095 caption rendering parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptionConfig {
    pub text: String,
    pub position: CaptionPosition,
    pub color: [u8; 4],
    pub font_size_px: f32,
    pub background: Option<[u8; 4]>,
    pub animation: CaptionAnimation,
}

/// Returns `true` when `composition_src` identifies a built-in Flova/Viva caption component
/// (`components/flova-caption/index.html` or `components/viva-caption/index.html`).
pub fn is_builtin_caption_src(composition_src: &str) -> bool {
    let norm = composition_src
        .trim()
        .trim_start_matches("./")
        .to_ascii_lowercase();
    norm == "components/flova-caption/index.html"
        || norm == "components/viva-caption/index.html"
        || norm.ends_with("/flova-caption/index.html")
        || norm.ends_with("/viva-caption/index.html")
        || norm.contains("flova-caption")
        || norm.contains("viva-caption")
}

/// Returns `true` when `track` is a dedicated caption/subtitle track.
pub fn is_caption_track(track: &Track) -> bool {
    let id = track.id.trim().to_ascii_lowercase();
    let name = track.name.trim().to_ascii_lowercase();
    id == "captions"
        || id == "caption"
        || id.starts_with("captions-")
        || id.starts_with("caption-")
        || id.starts_with("captions_")
        || id.starts_with("caption_")
        || name == "captions"
        || name == "caption"
        || name == "subtitles"
        || name == "subtitle"
}

/// Returns `true` when `clip` represents a caption clip (either via built-in caption source,
/// residency on a caption track, or explicit caption component carrying `text`).
pub fn is_caption_clip(clip: &Clip, on_caption_track: bool) -> bool {
    match &clip.kind {
        ClipKind::Component {
            composition_src,
            variables,
            ..
        } => {
            is_builtin_caption_src(composition_src)
                || on_caption_track
                || (composition_src.to_ascii_lowercase().contains("caption")
                    && variables.contains_key("text"))
        }
        _ => false,
    }
}

/// Parses a CSS color string (`#RGB`, `#RGBA`, `#RRGGBB`, `#RRGGBBAA`, `rgb(...)`, `rgba(...)`,
/// `"none"`, `"transparent"`, or common named colors) into straight RGBA8.
pub fn parse_css_color(raw: &str) -> Option<[u8; 4]> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    match lower.as_str() {
        "none" | "transparent" => return Some([0, 0, 0, 0]),
        "white" => return Some([255, 255, 255, 255]),
        "black" => return Some([0, 0, 0, 255]),
        "yellow" => return Some([255, 255, 0, 255]),
        "red" => return Some([255, 0, 0, 255]),
        "green" => return Some([0, 200, 83, 255]),
        "blue" => return Some([59, 130, 246, 255]),
        "cyan" => return Some([56, 189, 248, 255]),
        _ => {}
    }

    if let Some(hex) = lower.strip_prefix('#') {
        let bytes = hex.as_bytes();
        return match bytes.len() {
            3 => {
                let r = hex_nibble(bytes[0])?;
                let g = hex_nibble(bytes[1])?;
                let b = hex_nibble(bytes[2])?;
                Some([r * 17, g * 17, b * 17, 255])
            }
            4 => {
                let r = hex_nibble(bytes[0])?;
                let g = hex_nibble(bytes[1])?;
                let b = hex_nibble(bytes[2])?;
                let a = hex_nibble(bytes[3])?;
                Some([r * 17, g * 17, b * 17, a * 17])
            }
            6 => {
                let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                Some([r, g, b, 255])
            }
            8 => {
                let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
                Some([r, g, b, a])
            }
            _ => None,
        };
    }

    if let Some(inner) = lower
        .strip_prefix("rgba(")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() == 4 {
            let r = parts[0].parse::<f32>().ok()?.clamp(0.0, 255.0).round() as u8;
            let g = parts[1].parse::<f32>().ok()?.clamp(0.0, 255.0).round() as u8;
            let b = parts[2].parse::<f32>().ok()?.clamp(0.0, 255.0).round() as u8;
            let a_raw = parts[3].parse::<f32>().ok()?;
            let a = if a_raw <= 1.0 {
                (a_raw.clamp(0.0, 1.0) * 255.0).round() as u8
            } else {
                a_raw.clamp(0.0, 255.0).round() as u8
            };
            return Some([r, g, b, a]);
        }
    }

    if let Some(inner) = lower
        .strip_prefix("rgb(")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() == 3 {
            let r = parts[0].parse::<f32>().ok()?.clamp(0.0, 255.0).round() as u8;
            let g = parts[1].parse::<f32>().ok()?.clamp(0.0, 255.0).round() as u8;
            let b = parts[2].parse::<f32>().ok()?.clamp(0.0, 255.0).round() as u8;
            return Some([r, g, b, 255]);
        }
    }

    None
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(10 + (b - b'a')),
        b'A'..=b'F' => Some(10 + (b - b'A')),
        _ => None,
    }
}

/// Resolves ADR-095 caption variables, merging optional track-level defaults and nested
/// `defaults` / `trackDefaults` objects with clip-level variable overrides.
pub fn parse_caption_config(
    variables: &BTreeMap<String, Value>,
    track_defaults: Option<&BTreeMap<String, Value>>,
    w: u32,
    h: u32,
    doc_height: u32,
) -> CaptionConfig {
    let mut merged: BTreeMap<String, Value> = BTreeMap::new();

    if let Some(td) = track_defaults {
        for (k, v) in td {
            merged.insert(k.clone(), v.clone());
        }
    }
    for container_key in ["trackDefaults", "defaults", "captionStyle"] {
        if let Some(obj) = variables.get(container_key).and_then(Value::as_object) {
            for (k, v) in obj {
                merged.insert(k.clone(), v.clone());
            }
        }
    }
    for (k, v) in variables {
        if !matches!(k.as_str(), "trackDefaults" | "defaults" | "captionStyle") {
            merged.insert(k.clone(), v.clone());
        }
    }

    let get_str = |keys: &[&str]| -> Option<&str> {
        for key in keys {
            if let Some(s) = merged.get(*key).and_then(Value::as_str) {
                return Some(s);
            }
        }
        None
    };

    let get_pct = |keys: &[&str]| -> Option<f32> {
        for key in keys {
            if let Some(v) = merged.get(*key) {
                if let Some(n) = v.as_f64()
                    && n.is_finite()
                {
                    return Some(n as f32);
                }
                if let Some(s) = v.as_str() {
                    let trimmed = s.trim().trim_end_matches('%');
                    if let Ok(n) = trimmed.parse::<f32>()
                        && n.is_finite()
                    {
                        return Some(n);
                    }
                }
            }
        }
        None
    };

    let text = get_str(&["text"]).unwrap_or("").to_string();

    let position = match get_str(&["position"])
        .unwrap_or("bottom")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "top" => CaptionPosition::Top,
        "center" | "middle" => CaptionPosition::Center,
        "free" => CaptionPosition::Free {
            x_pct: get_pct(&["x", "xPct", "x_pct"])
                .unwrap_or(50.0)
                .clamp(0.0, 100.0),
            y_pct: get_pct(&["y", "yPct", "y_pct"])
                .unwrap_or(82.0)
                .clamp(0.0, 100.0),
        },
        _ => CaptionPosition::Bottom,
    };

    let color = get_str(&["color", "textColor"])
        .and_then(parse_css_color)
        .filter(|c| c[3] > 0)
        .unwrap_or([255, 255, 255, 255]);

    let font_size_px = parse_font_size(
        merged.get("fontSize").or_else(|| merged.get("font_size")),
        w,
        h,
        doc_height,
    );

    let background = get_str(&["background", "backgroundColor", "bg"])
        .and_then(parse_css_color)
        .filter(|c| c[3] > 0);

    let animation = match get_str(&["animation", "entrance"])
        .unwrap_or("none")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "fade" => CaptionAnimation::Fade,
        "pop" => CaptionAnimation::Pop,
        "slide" => CaptionAnimation::Slide,
        _ => CaptionAnimation::None,
    };

    CaptionConfig {
        text,
        position,
        color,
        font_size_px,
        background,
        animation,
    }
}

fn parse_font_size(val: Option<&Value>, w: u32, h: u32, doc_height: u32) -> f32 {
    let hf = h.max(1) as f32;
    let wf = w.max(1) as f32;
    let px_scale = hf / doc_height.max(1) as f32;
    let default_px = 0.052 * hf; // 5.2vh

    let raw_px = match val {
        Some(Value::Number(n)) => n
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v as f32 * px_scale)
            .unwrap_or(default_px),
        Some(Value::String(s)) => {
            let t = s.trim().to_ascii_lowercase();
            if let Some(vh) = t.strip_suffix("vh") {
                vh.trim()
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .map(|v| (v / 100.0) * hf)
                    .unwrap_or(default_px)
            } else if let Some(vw) = t.strip_suffix("vw") {
                vw.trim()
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .map(|v| (v / 100.0) * wf)
                    .unwrap_or(default_px)
            } else if let Some(pct) = t.strip_suffix('%') {
                pct.trim()
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .map(|v| (v / 100.0) * hf)
                    .unwrap_or(default_px)
            } else {
                let num_part = t.strip_suffix("px").unwrap_or(&t).trim();
                num_part
                    .parse::<f32>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .map(|v| v * px_scale)
                    .unwrap_or(default_px)
            }
        }
        _ => default_px,
    };

    raw_px.clamp(7.0, (hf * 0.35).max(12.0))
}

/// Renders an ADR-095 built-in caption onto a transparent `w × h` straight-RGBA8 layer.
pub fn render_adr095_caption(
    variables: &BTreeMap<String, Value>,
    track_defaults: Option<&BTreeMap<String, Value>>,
    local_t: f64,
    w: u32,
    h: u32,
    doc_height: u32,
) -> RgbaFrame {
    let fallback_dur = variables
        .get("duration")
        .and_then(Value::as_f64)
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or(2.0);
    render_adr095_caption_with_duration(
        variables,
        track_defaults,
        local_t,
        fallback_dur,
        w,
        h,
        doc_height,
    )
}

/// Renders an ADR-095 built-in caption onto a transparent `w × h` straight-RGBA8 layer with
/// explicit `clip_duration` support for smooth karaoke highlight progression and `CoreText`
/// `CTTypesetterSuggestLineBreak` word-boundary wrapping + geometric `Pop` scaling.
pub fn render_adr095_caption_with_duration(
    variables: &BTreeMap<String, Value>,
    track_defaults: Option<&BTreeMap<String, Value>>,
    local_t: f64,
    clip_duration: f64,
    w: u32,
    h: u32,
    doc_height: u32,
) -> RgbaFrame {
    let mut layer = RgbaFrame::new_solid(w, h, [0, 0, 0, 0]);
    let cfg = parse_caption_config(variables, track_defaults, w, h, doc_height);
    if cfg.text.trim().is_empty() {
        return layer;
    }

    let u = (local_t.max(0.0) / ENTRANCE_DURATION_SEC).clamp(0.0, 1.0) as f32;
    let (opacity, scale, offset_y) = match cfg.animation {
        CaptionAnimation::None => (1.0_f32, 1.0_f32, 0.0_f32),
        CaptionAnimation::Fade => {
            let ease = u * u * (3.0 - 2.0 * u);
            (ease, 1.0_f32, 0.0_f32)
        }
        CaptionAnimation::Pop => {
            let alpha = (u * 2.0).clamp(0.0, 1.0);
            let t1 = u - 1.0;
            let c1 = 1.70158_f32;
            let c3 = c1 + 1.0;
            let back = 1.0 + c3 * t1 * t1 * t1 + c1 * t1 * t1;
            let sc = (0.60 + 0.40 * back).clamp(0.55, 1.12);
            (alpha, sc, 0.0_f32)
        }
        CaptionAnimation::Slide => {
            let ease = 1.0 - (1.0 - u).powi(3);
            let slide_dist = (cfg.font_size_px * 1.15).max(h as f32 * 0.06);
            (ease, 1.0_f32, (1.0 - ease) * slide_dist)
        }
    };

    if opacity <= 0.005 {
        return layer;
    }

    let base_font = cfg.font_size_px.clamp(6.0, (h as f32 * 0.42).max(10.0));
    let eff_font = (base_font * scale).clamp(6.0, (h as f32 * 0.42).max(10.0));
    let max_line_w = (w as f32 * 0.84).max(32.0);
    let base_lines = wrap_caption_lines(&cfg.text, base_font, max_line_w);
    if base_lines.is_empty() {
        return layer;
    }
    let base_line_h = base_font * 1.26;
    let base_block_h = (base_lines.len() as f32 - 1.0) * base_line_h + base_font;
    let base_pad_y = (base_font * 0.28).max(3.0);
    let base_box_h = (base_block_h + base_pad_y * 2.0).min((h as f32 - 2.0).max(1.0));

    let (cx, mut cy) = match cfg.position {
        CaptionPosition::Bottom => (w as f32 * 0.5, h as f32 * 0.82),
        CaptionPosition::Center => (w as f32 * 0.5, h as f32 * 0.5),
        CaptionPosition::Top => (
            w as f32 * 0.5,
            (h as f32 * 0.14).max(base_box_h * 0.5 + h as f32 * 0.04),
        ),
        CaptionPosition::Free { x_pct, y_pct } => {
            ((x_pct / 100.0) * w as f32, (y_pct / 100.0) * h as f32)
        }
    };
    cy += offset_y;

    let fg_a = ((cfg.color[3] as f32) * opacity).round().clamp(0.0, 255.0) as u8;
    let fg_col = [cfg.color[0], cfg.color[1], cfg.color[2], fg_a];
    let bg_col = cfg.background.map(|bg| {
        let pill_a = ((bg[3] as f32) * opacity).round().clamp(0.0, 255.0) as u8;
        [bg[0], bg[1], bg[2], pill_a]
    });

    let (hl_col, hl_progress) =
        resolve_karaoke_highlight(variables, track_defaults, local_t, clip_duration, opacity);

    // Primary path: macOS native `CoreText` (`CTTypesetterSuggestLineBreak` word-boundary wrapping,
    // geometric `Pop` scale without mid-animation re-wrap, and horizontal karaoke sweep highlight).
    if let Ok(ct_rgba) = viva_apple_sys::coretext_render_caption_ex_rgba(
        &cfg.text,
        w,
        h,
        cx,
        cy,
        base_font,
        scale,
        fg_col,
        hl_col,
        hl_progress,
        bg_col,
    ) {
        return RgbaFrame {
            width: w,
            height: h,
            data: ct_rgba,
        };
    }

    let lines = wrap_caption_lines(&cfg.text, eff_font, max_line_w);
    if lines.is_empty() {
        return layer;
    }

    let line_widths: Vec<f32> = lines
        .iter()
        .map(|line| measure_line_width(line, eff_font))
        .collect();
    let block_w = line_widths
        .iter()
        .copied()
        .fold(0.0_f32, f32::max)
        .max(eff_font * 0.6);
    let line_h = eff_font * 1.26;
    let block_h = (lines.len() as f32 - 1.0) * line_h + eff_font;

    let pad_x = (eff_font * 0.55).max(5.0);
    let pad_y = (eff_font * 0.28).max(3.0);
    let box_w = (block_w + pad_x * 2.0).min((w as f32 - 2.0).max(1.0));
    let box_h = (block_h + pad_y * 2.0).min((h as f32 - 2.0).max(1.0));

    let box_x = (cx - box_w * 0.5).clamp(1.0, (w as f32 - box_w - 1.0).max(1.0));
    let box_y = (cy - box_h * 0.5).clamp(1.0, (h as f32 - box_h - 1.0).max(1.0));

    // Optional rounded pill background (default is "none", leaving pixels around glyphs transparent)
    if let Some(bg) = bg_col {
        let radius = (eff_font * 0.26).min(box_h * 0.45);
        draw_rounded_rect_aa(&mut layer, box_x, box_y, box_w, box_h, radius, bg);
    }

    // Fallback bitmap glyph rasterizer
    let stroke_a = if cfg.background.is_some() {
        (110.0 * opacity).round().clamp(0.0, 255.0) as u8
    } else {
        (210.0 * opacity).round().clamp(0.0, 255.0) as u8
    };
    let stroke_col = [8, 10, 14, stroke_a];
    let stroke_r = (eff_font * 0.065).clamp(1.0, 2.5);

    let text_top = box_y + pad_y;
    for (idx, line) in lines.iter().enumerate() {
        let lw = line_widths[idx];
        let line_x = (box_x + (box_w - lw) * 0.5).max(box_x + 2.0);
        let line_y = text_top + idx as f32 * line_h;

        // 4-direction outline/shadow pass for broadcast readability
        if stroke_a > 0 {
            for &(ox, oy) in &[
                (-stroke_r, 0.0),
                (stroke_r, 0.0),
                (0.0, -stroke_r),
                (0.0, stroke_r),
                (stroke_r * 0.75, stroke_r * 0.85),
            ] {
                draw_caption_line(
                    &mut layer,
                    line_x + ox,
                    line_y + oy,
                    line,
                    eff_font,
                    stroke_col,
                );
            }
        }
        draw_caption_line(&mut layer, line_x, line_y, line, eff_font, fg_col);
    }

    layer
}

fn resolve_karaoke_highlight(
    variables: &BTreeMap<String, Value>,
    track_defaults: Option<&BTreeMap<String, Value>>,
    local_t: f64,
    clip_duration: f64,
    opacity: f32,
) -> (Option<[u8; 4]>, f32) {
    let mut merged: BTreeMap<String, Value> = BTreeMap::new();
    if let Some(td) = track_defaults {
        for (k, v) in td {
            merged.insert(k.clone(), v.clone());
        }
    }
    for container_key in ["trackDefaults", "defaults", "captionStyle"] {
        if let Some(obj) = variables.get(container_key).and_then(Value::as_object) {
            for (k, v) in obj {
                merged.insert(k.clone(), v.clone());
            }
        }
    }
    for (k, v) in variables {
        if !matches!(k.as_str(), "trackDefaults" | "defaults" | "captionStyle") {
            merged.insert(k.clone(), v.clone());
        }
    }

    let explicit_color = [
        "highlightColor",
        "highlight_color",
        "activeColor",
        "active_color",
        "karaokeColor",
        "karaoke_color",
    ]
    .iter()
    .find_map(|k| {
        merged
            .get(*k)
            .and_then(Value::as_str)
            .and_then(parse_css_color)
            .filter(|c| c[3] > 0)
    });

    let karaoke_flag = merged.get("karaoke").is_some_and(|v| match v {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x > 0.0),
        Value::String(s) => {
            let low = s.trim().to_ascii_lowercase();
            !low.is_empty() && !matches!(low.as_str(), "false" | "0" | "off" | "none")
        }
        _ => false,
    });

    let mode_karaoke = ["mode", "highlightMode", "highlight_mode", "style"]
        .iter()
        .any(|k| {
            merged.get(*k).and_then(Value::as_str).is_some_and(|s| {
                matches!(
                    s.trim().to_ascii_lowercase().as_str(),
                    "karaoke" | "word-highlight" | "word_highlight" | "highlight"
                )
            })
        });

    if !karaoke_flag && !mode_karaoke && explicit_color.is_none() {
        return (None, 0.0);
    }

    let base_hl = explicit_color.unwrap_or([255, 224, 51, 255]);
    let hl_a = ((base_hl[3] as f32) * opacity).round().clamp(0.0, 255.0) as u8;
    let progress = merged
        .get("highlightProgress")
        .or_else(|| merged.get("highlight_progress"))
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.0, 1.0) as f32)
        .unwrap_or_else(|| {
            if clip_duration.is_finite() && clip_duration > 1e-6 {
                (local_t / clip_duration).clamp(0.0, 1.0) as f32
            } else {
                1.0
            }
        });

    (Some([base_hl[0], base_hl[1], base_hl[2], hl_a]), progress)
}

fn char_advance(ch: char, font_px: f32) -> f32 {
    if ch == ' ' {
        font_px * 0.36
    } else if is_wide_glyph(ch) {
        font_px * 0.94
    } else if matches!(
        ch,
        'i' | 'l' | 'I' | '!' | '.' | ',' | ':' | ';' | '\'' | '|'
    ) {
        font_px * 0.42
    } else {
        font_px * 0.64
    }
}

fn is_wide_glyph(ch: char) -> bool {
    let cp = ch as u32;
    (0x2E80..=0x9FFF).contains(&cp)
        || (0xAC00..=0xD7AF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFF00..=0xFFEF).contains(&cp)
}

fn measure_line_width(line: &str, font_px: f32) -> f32 {
    line.chars().map(|ch| char_advance(ch, font_px)).sum()
}

fn wrap_caption_lines(text: &str, font_px: f32, max_w: f32) -> Vec<String> {
    let mut out = Vec::new();
    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut current = String::new();
        let mut current_w = 0.0_f32;
        let mut last_space_byte: Option<usize> = None;

        for ch in trimmed.chars() {
            let adv = char_advance(ch, font_px);
            if current_w + adv > max_w && !current.is_empty() {
                if !is_wide_glyph(ch)
                    && ch != ' '
                    && let Some(sp_idx) = last_space_byte
                {
                    let head = current[..sp_idx].trim_end().to_string();
                    let tail = current[sp_idx..].trim_start().to_string();
                    if !head.is_empty() {
                        out.push(head);
                    }
                    current = tail;
                    current.push(ch);
                    current_w = measure_line_width(&current, font_px);
                    last_space_byte = current.rfind(' ');
                    continue;
                }
                out.push(current.trim_end().to_string());
                current.clear();
                current_w = 0.0;
                last_space_byte = None;
                if ch == ' ' {
                    continue;
                }
            }
            if ch == ' ' {
                last_space_byte = Some(current.len());
            }
            current.push(ch);
            current_w += adv;
        }
        if !current.trim().is_empty() {
            out.push(current.trim().to_string());
        }
    }
    out.truncate(4);
    out
}

fn draw_rounded_rect_aa(
    dst: &mut RgbaFrame,
    rx: f32,
    ry: f32,
    rw: f32,
    rh: f32,
    radius: f32,
    color: [u8; 4],
) {
    if color[3] == 0 || rw <= 0.0 || rh <= 0.0 {
        return;
    }
    let r = radius.clamp(0.0, (rw * 0.5).min(rh * 0.5));
    let x0 = (rx.floor() as i32 - 1).max(0) as u32;
    let y0 = (ry.floor() as i32 - 1).max(0) as u32;
    let x1 = ((rx + rw).ceil() as u32 + 1).min(dst.width);
    let y1 = ((ry + rh).ceil() as u32 + 1).min(dst.height);

    let cx = rx + rw * 0.5;
    let cy = ry + rh * 0.5;
    let hx = rw * 0.5 - r;
    let hy = rh * 0.5 - r;

    for y in y0..y1 {
        let py = y as f32 + 0.5;
        let qy = (py - cy).abs() - hy;
        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let qx = (px - cx).abs() - hx;
            let ox = qx.max(0.0);
            let oy = qy.max(0.0);
            let dist = (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r;
            let cov = (0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.004 {
                let a = (color[3] as f32 * cov).round().clamp(0.0, 255.0) as u8;
                blend_straight_pixel(dst, x, y, [color[0], color[1], color[2], a]);
            }
        }
    }
}

fn draw_caption_line(
    dst: &mut RgbaFrame,
    x0: f32,
    y0: f32,
    line: &str,
    font_px: f32,
    color: [u8; 4],
) {
    let mut cursor_x = x0;
    for ch in line.chars() {
        let adv = char_advance(ch, font_px);
        if ch != ' ' {
            if is_wide_glyph(ch) {
                let bitmap = cjk_glyph_8x8(ch);
                let gw = font_px * 0.84;
                let gh = font_px * 0.92;
                let gx = cursor_x + (adv - gw) * 0.5;
                let gy = y0 + (font_px - gh) * 0.5;
                rasterize_bitmap_aa(dst, gx, gy, gw, gh, &bitmap, 8, 8, color);
            } else {
                let bitmap = ascii_glyph_5x7(ch);
                let gw = font_px * 0.54;
                let gh = font_px * 0.88;
                let gx = cursor_x + (adv - gw) * 0.5;
                let gy = y0 + (font_px - gh) * 0.5;
                rasterize_bitmap_aa(dst, gx, gy, gw, gh, &bitmap, 5, 7, color);
            }
        }
        cursor_x += adv;
        if cursor_x >= dst.width as f32 {
            break;
        }
    }
}

/// Bilinearly anti-aliased rasterizer mapping a `cols × rows` bitmask into `dst`.
#[allow(clippy::too_many_arguments)]
fn rasterize_bitmap_aa(
    dst: &mut RgbaFrame,
    gx: f32,
    gy: f32,
    gw: f32,
    gh: f32,
    rows: &[u8],
    cols: usize,
    nrows: usize,
    color: [u8; 4],
) {
    if color[3] == 0 || gw <= 0.5 || gh <= 0.5 {
        return;
    }
    let x0 = (gx.floor() as i32).max(0) as u32;
    let y0 = (gy.floor() as i32).max(0) as u32;
    let x1 = ((gx + gw).ceil() as u32).min(dst.width);
    let y1 = ((gy + gh).ceil() as u32).min(dst.height);

    let bit = |ix: i32, iy: i32| -> f32 {
        if ix < 0 || iy < 0 || ix >= cols as i32 || iy >= nrows as i32 {
            return 0.0;
        }
        let mask = 1u8 << ((cols - 1) - ix as usize);
        if (rows[iy as usize] & mask) != 0 {
            1.0
        } else {
            0.0
        }
    };

    for y in y0..y1 {
        let v = ((y as f32 + 0.5) - gy) / gh * nrows as f32 - 0.5;
        let iy = v.floor() as i32;
        let fy = v - iy as f32;
        for x in x0..x1 {
            let u = ((x as f32 + 0.5) - gx) / gw * cols as f32 - 0.5;
            let ix = u.floor() as i32;
            let fx = u - ix as f32;

            let c00 = bit(ix, iy);
            let c10 = bit(ix + 1, iy);
            let c01 = bit(ix, iy + 1);
            let c11 = bit(ix + 1, iy + 1);
            let top = c00 + (c10 - c00) * fx;
            let bot = c01 + (c11 - c01) * fx;
            let cov = top + (bot - top) * fy;
            // Mild sharpening curve keeps small glyphs crisp while preserving anti-aliased edges
            let sharp = ((cov - 0.22) / 0.56).clamp(0.0, 1.0);
            if sharp > 0.01 {
                let a = (color[3] as f32 * sharp).round().clamp(0.0, 255.0) as u8;
                blend_straight_pixel(dst, x, y, [color[0], color[1], color[2], a]);
            }
        }
    }
}

/// Exact Porter-Duff straight-alpha Source-Over pixel blend.
#[inline]
pub(crate) fn blend_straight_pixel(dst: &mut RgbaFrame, x: u32, y: u32, src: [u8; 4]) {
    if x >= dst.width || y >= dst.height || src[3] == 0 {
        return;
    }
    if src[3] == 255 {
        dst.set_pixel(x, y, src);
        return;
    }
    let bg = dst.get_pixel(x, y);
    if bg[3] == 0 {
        dst.set_pixel(x, y, src);
        return;
    }
    let fa = src[3] as f32 / 255.0;
    let ba = bg[3] as f32 / 255.0;
    let out_a = fa + ba * (1.0 - fa);
    if out_a <= 1e-6 {
        dst.set_pixel(x, y, [0, 0, 0, 0]);
        return;
    }
    let inv = 1.0 / out_a;
    let r = ((src[0] as f32 * fa + bg[0] as f32 * ba * (1.0 - fa)) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    let g = ((src[1] as f32 * fa + bg[1] as f32 * ba * (1.0 - fa)) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    let b = ((src[2] as f32 * fa + bg[2] as f32 * ba * (1.0 - fa)) * inv)
        .round()
        .clamp(0.0, 255.0) as u8;
    let a = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
    dst.set_pixel(x, y, [r, g, b, a]);
}

/// Deterministic 8×8 typographic stroke bitmap for CJK punctuation and ideographs.
fn cjk_glyph_8x8(ch: char) -> [u8; 8] {
    match ch {
        '，' | '、' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30],
        '。' => [0x00, 0x00, 0x00, 0x00, 0x38, 0x44, 0x44, 0x38],
        '！' => [0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x18],
        '？' => [0x3C, 0x66, 0x06, 0x1C, 0x18, 0x00, 0x18, 0x18],
        '：' => [0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x00],
        '；' => [0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x30],
        '·' => [0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00],
        '（' => [0x0C, 0x18, 0x30, 0x30, 0x30, 0x30, 0x18, 0x0C],
        '）' => [0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x0C, 0x18, 0x30],
        '「' | '【' => [0x3E, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x00],
        '」' | '】' => [0x00, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x7C, 0x00],
        '一' => [0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00, 0x00],
        '二' => [0x00, 0x7E, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00],
        '三' => [0x00, 0x7E, 0x00, 0x7E, 0x00, 0xFF, 0x00, 0x00],
        '十' => [0x18, 0x18, 0x18, 0xFF, 0x18, 0x18, 0x18, 0x18],
        '口' => [0x00, 0x7E, 0x42, 0x42, 0x42, 0x42, 0x7E, 0x00],
        '日' => [0x00, 0x7E, 0x42, 0x7E, 0x42, 0x42, 0x7E, 0x00],
        '中' => [0x18, 0x7E, 0x5A, 0x5A, 0x7E, 0x18, 0x18, 0x18],
        '人' => [0x18, 0x18, 0x18, 0x24, 0x24, 0x42, 0x42, 0x81],
        '大' => [0x18, 0x18, 0xFF, 0x18, 0x24, 0x24, 0x42, 0x81],
        _ => {
            // Deterministic structured radical composition for arbitrary CJK ideographs
            let mut h = (ch as u32).wrapping_mul(0x9E37_79B1);
            h ^= h >> 15;
            let mut grid = [0u8; 8];
            let style = h & 3;
            match style {
                0 => {
                    // Top-bottom structure
                    grid[0] = 0x7E;
                    grid[1] = 0x18 | if (h & 4) != 0 { 0x42 } else { 0x00 };
                    grid[2] = 0x7E;
                    grid[3] = 0x5A;
                    grid[4] = 0x7E;
                    grid[5] = 0x24 | if (h & 8) != 0 { 0x42 } else { 0x18 };
                    grid[6] = 0x42 | if (h & 16) != 0 { 0x3C } else { 0x18 };
                    grid[7] = if (h & 32) != 0 { 0x7E } else { 0x81 };
                }
                1 => {
                    // Left-right radical structure
                    grid[0] = 0x60 | ((h >> 4) as u8 & 0x1E);
                    grid[1] = 0xF0 | 0x0E;
                    grid[2] = 0x60 | 0x1A;
                    grid[3] = 0x60 | 0x1E;
                    grid[4] = 0xF0 | 0x0A;
                    grid[5] = 0x60 | 0x1E;
                    grid[6] = 0x60 | 0x0A;
                    grid[7] = 0x60 | if (h & 64) != 0 { 0x1F } else { 0x0E };
                }
                2 => {
                    // Enclosure / frame structure
                    grid[0] = 0x7E;
                    grid[1] = 0x42;
                    grid[2] = 0x5A;
                    grid[3] = 0x7E;
                    grid[4] = 0x5A;
                    grid[5] = 0x42 | if (h & 8) != 0 { 0x18 } else { 0x24 };
                    grid[6] = 0x7E;
                    grid[7] = if (h & 16) != 0 { 0x42 } else { 0x00 };
                }
                _ => {
                    // Center vertical spine + cross strokes
                    grid[0] = 0x18;
                    grid[1] = 0x7E;
                    grid[2] = 0x18;
                    grid[3] = 0xFF;
                    grid[4] = 0x3C;
                    grid[5] = 0x5A;
                    grid[6] = 0x99;
                    grid[7] = 0x18;
                }
            }
            grid
        }
    }
}

/// Full printable ASCII 5×7 bitmap glyph table (`0x21..=0x7E`).
fn ascii_glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '"' => [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '&' => [0x08, 0x14, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        ';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '?' => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x13, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        '\\' => [0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '`' => [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        '~' => [0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00],
        _ => [0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F],
    }
}
