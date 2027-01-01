//! Native export settings modal, destination helpers, and progress state for Viva.

use crate::ui::components::{
    Badge, BadgeVariant, Button, ButtonSize, ButtonVariant, Icon, IconName, IconSize, Modal,
    SegmentItem, SegmentedControl, TaskProgress,
};
use crate::ui::theme::{ActiveVivaTheme, VivaTheme};
use anyhow::{Context as _, Result, bail};
use gpui::{
    AnyElement, App, FontWeight, IntoElement, ParentElement, SharedString, Styled, Window, div,
    prelude::FluentBuilder as _,
};
use rust_i18n::t;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use viva_render::{
    ExportFormat, ExportFpsPreset, ExportJobConfig, ExportProgress, ExportResolutionPreset,
    ExportVideoCodec,
};

type ExportActionHandler = Rc<dyn Fn(ExportModalAction, &mut Window, &mut App)>;

const KNOWN_EXPORT_EXTENSIONS: &[&str] = &[
    "mp4", "mov", "wav", "png", "srt", "vtt", "fcpxml", "xml", "otio",
];

/// Summary banner describing the most recently completed export job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletedExportBanner {
    pub output_path: PathBuf,
    pub srt_path: Option<PathBuf>,
    pub format: ExportFormat,
}

/// Interactive state for the native Export Settings modal and export progress indicator.
#[derive(Debug, Clone)]
pub struct ExportModalState {
    pub is_open: bool,
    pub format: ExportFormat,
    pub codec: ExportVideoCodec,
    pub resolution: ExportResolutionPreset,
    pub fps: ExportFpsPreset,
    pub burn_subtitles: bool,
    pub export_srt_sidecar: bool,
    pub output_dir: PathBuf,
    pub filename: String,
    pub progress: Option<ExportProgress>,
    pub last_completed: Option<CompletedExportBanner>,
}

impl Default for ExportModalState {
    fn default() -> Self {
        Self {
            is_open: false,
            format: ExportFormat::Mp4,
            codec: ExportVideoCodec::H264,
            resolution: ExportResolutionPreset::MatchSequence,
            fps: ExportFpsPreset::MatchSequence,
            burn_subtitles: true,
            export_srt_sidecar: false,
            output_dir: default_export_dir(),
            filename: format!(
                "viva-export.{}",
                recommended_extension(ExportFormat::Mp4, ExportVideoCodec::H264)
            ),
            progress: None,
            last_completed: None,
        }
    }
}

impl ExportModalState {
    /// Open the export modal pre-configured for `format` and `project_title`.
    pub fn open_for_format(&mut self, format: ExportFormat, project_title: &str) {
        self.is_open = true;
        if self.output_dir.as_os_str().is_empty() {
            self.output_dir = default_export_dir();
        }
        let stem = sanitize_export_stem(project_title);
        self.filename = stem;
        self.set_format(format);
    }

    /// Close the export settings modal without altering configured values.
    pub fn close(&mut self) {
        self.is_open = false;
    }

    /// Switch the target export format, keeping codec and filename extension coherent.
    pub fn set_format(&mut self, format: ExportFormat) {
        self.format = format;
        match format {
            ExportFormat::Mp4 => {
                if matches!(
                    self.codec,
                    ExportVideoCodec::ProRes422 | ExportVideoCodec::ProRes4444Alpha
                ) {
                    self.codec = ExportVideoCodec::H264;
                }
            }
            ExportFormat::Mov => {
                if matches!(self.codec, ExportVideoCodec::H264 | ExportVideoCodec::Hevc) {
                    self.codec = ExportVideoCodec::ProRes422;
                }
            }
            ExportFormat::MovAlpha => {
                self.codec = ExportVideoCodec::ProRes4444Alpha;
            }
            _ => {}
        }
        sync_filename_extension(&mut self.filename, self.format, self.codec);
    }

    /// Switch the selected video codec, syncing container format and filename extension.
    pub fn set_codec(&mut self, codec: ExportVideoCodec) {
        self.codec = codec;
        if self.is_video_format() {
            self.format = match codec {
                ExportVideoCodec::H264 | ExportVideoCodec::Hevc => ExportFormat::Mp4,
                ExportVideoCodec::ProRes422 => ExportFormat::Mov,
                ExportVideoCodec::ProRes4444Alpha => ExportFormat::MovAlpha,
            };
            sync_filename_extension(&mut self.filename, self.format, self.codec);
        }
    }

    /// Apply a user-selected save path returned by a native Save dialog.
    pub fn set_destination_path(&mut self, path: PathBuf) {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            self.output_dir = parent.to_path_buf();
        }
        if let Some(name) = path.file_name()
            && !name.is_empty()
        {
            let mut next_name = name.to_string_lossy().into_owned();
            let ext = recommended_extension(self.format, self.codec);
            if !ext.is_empty() && Path::new(&next_name).extension().is_none() {
                next_name.push('.');
                next_name.push_str(ext);
            }
            self.filename = next_name;
        }
    }

    /// Compute the full resolved destination path (`output_dir / filename`).
    pub fn resolved_destination(&self) -> PathBuf {
        let dir = if self.output_dir.as_os_str().is_empty() {
            default_export_dir()
        } else {
            self.output_dir.clone()
        };
        let mut filename = self.filename.trim().to_string();
        if filename.is_empty() {
            filename = "viva-export".to_string();
            sync_filename_extension(&mut filename, self.format, self.codec);
        }
        dir.join(filename)
    }

    /// Build a concrete [`ExportJobConfig`] ready for `viva_render::export_sequence_configured`.
    pub fn build_job_config(&self) -> ExportJobConfig {
        ExportJobConfig {
            format: self.format,
            destination: self.resolved_destination(),
            resolution: self.resolution,
            codec: self.codec,
            fps: self.fps,
            burn_subtitles: self.burn_subtitles,
            export_srt_sidecar: self.export_srt_sidecar,
        }
    }

    /// Whether the currently selected format is a hardware-encoded video container.
    pub fn is_video_format(&self) -> bool {
        matches!(
            self.format,
            ExportFormat::Mp4 | ExportFormat::Mov | ExportFormat::MovAlpha
        )
    }
}

/// Actions emitted by [`render_export_settings_modal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportModalAction {
    SetFormat(ExportFormat),
    SetCodec(ExportVideoCodec),
    SetResolution(ExportResolutionPreset),
    SetFps(ExportFpsPreset),
    ToggleBurnSubtitles,
    ToggleSrtSidecar,
    BrowseDestination,
    ConfirmExport,
    Cancel,
}

/// Return the default export directory (`$HOME/Movies` when present, else `$HOME`, else temp dir).
pub fn default_export_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        let home_path = PathBuf::from(home);
        let movies = home_path.join("Movies");
        if movies.is_dir() {
            return movies;
        }
        if home_path.is_dir() {
            return home_path;
        }
    }
    std::env::temp_dir()
}

/// Recommended filename extension (without leading dot) for `(format, codec)`.
/// Returns `""` for directory-based exports such as [`ExportFormat::Jianying`].
pub fn recommended_extension(format: ExportFormat, codec: ExportVideoCodec) -> &'static str {
    match format {
        ExportFormat::Mp4 => match codec {
            ExportVideoCodec::ProRes422 | ExportVideoCodec::ProRes4444Alpha => "mov",
            ExportVideoCodec::H264 | ExportVideoCodec::Hevc => "mp4",
        },
        ExportFormat::Mov | ExportFormat::MovAlpha => "mov",
        ExportFormat::Wav => "wav",
        ExportFormat::Png => "png",
        ExportFormat::Srt => "srt",
        ExportFormat::Vtt => "vtt",
        ExportFormat::Fcpxml => "fcpxml",
        ExportFormat::PremiereXml => "xml",
        ExportFormat::Otio => "otio",
        ExportFormat::Jianying => "",
    }
}

/// Convert a project or sequence title into a safe, clean filename stem (without extension).
pub fn sanitize_export_stem(title: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    let mut count = 0usize;
    for ch in title.trim().chars() {
        if ch.is_alphanumeric() || ch == '_' {
            out.push(ch);
            prev_sep = false;
            count += 1;
        } else if !prev_sep && !out.is_empty() {
            out.push('-');
            prev_sep = true;
            count += 1;
        }
        if count >= 80 {
            break;
        }
    }
    let trimmed = out.trim_matches(['-', '_']);
    if trimmed.is_empty() {
        "viva-export".to_string()
    } else {
        trimmed.to_string()
    }
}

fn escape_applescript_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' | '\r' => out.push(' '),
            '\0' => {}
            _ => out.push(ch),
        }
    }
    out
}

fn build_choose_file_name_applescript(
    prompt: &str,
    default_dir: &Path,
    default_name: &str,
) -> String {
    let escaped_prompt = escape_applescript_string(prompt);
    let escaped_name = escape_applescript_string(default_name);
    let mut clauses = vec![format!(r#"with prompt "{escaped_prompt}""#)];
    if !escaped_name.is_empty() {
        clauses.push(format!(r#"default name "{escaped_name}""#));
    }
    if default_dir.is_dir() {
        let escaped_dir = escape_applescript_string(&default_dir.to_string_lossy());
        clauses.push(format!(r#"default location (POSIX file "{escaped_dir}")"#));
    }
    format!("POSIX path of (choose file name {})", clauses.join(" "))
}

/// Open the native macOS Save dialog (`choose file name`) via `osascript`.
/// Returns `Ok(None)` when the user cancels (AppleScript error `-128`).
pub fn pick_export_save_path_osascript(
    prompt: &str,
    default_dir: &Path,
    default_name: &str,
) -> Result<Option<PathBuf>> {
    let script = build_choose_file_name_applescript(prompt, default_dir, default_name);
    let output = Command::new("osascript")
        .arg("-e")
        .arg(script)
        .output()
        .context("Failed to execute macOS osascript save dialog")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("-128") || stderr.to_ascii_lowercase().contains("user canceled") {
            return Ok(None);
        }
        bail!("macOS save dialog failed: {}", stderr.trim());
    }
    let chosen = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if chosen.is_empty() {
        Ok(None)
    } else {
        Ok(Some(PathBuf::from(chosen)))
    }
}

/// Reveal `path` in macOS Finder (`open -R <path>`).
pub fn reveal_in_finder(path: &Path) -> Result<()> {
    if !path.exists() {
        bail!("Exported file does not exist: {}", path.display());
    }
    let output = Command::new("open")
        .arg("-R")
        .arg(path)
        .output()
        .with_context(|| format!("Failed to reveal '{}' in Finder", path.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "Failed to reveal '{}' in Finder: {}",
            path.display(),
            stderr.trim()
        );
    }
    Ok(())
}

/// Open an exported media file or folder with its default macOS application (`open <path>`).
pub fn open_exported_media(path: &Path) -> Result<()> {
    if !path.exists() {
        bail!("Exported file does not exist: {}", path.display());
    }
    let output = Command::new("open")
        .arg(path)
        .output()
        .with_context(|| format!("Failed to open '{}'", path.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("Failed to open '{}': {}", path.display(), stderr.trim());
    }
    Ok(())
}

fn sync_filename_extension(filename: &mut String, format: ExportFormat, codec: ExportVideoCodec) {
    let trimmed = filename.trim();
    let stem = strip_known_export_extension(trimmed);
    let clean_stem = if stem.is_empty() { "viva-export" } else { stem };
    let ext = recommended_extension(format, codec);
    if ext.is_empty() {
        *filename = clean_stem.to_string();
    } else {
        *filename = format!("{clean_stem}.{ext}");
    }
}

fn strip_known_export_extension(name: &str) -> &str {
    if let Some((base, ext)) = name.rsplit_once('.')
        && !base.is_empty()
        && KNOWN_EXPORT_EXTENSIONS
            .iter()
            .any(|known| known.eq_ignore_ascii_case(ext))
    {
        return base;
    }
    name
}

fn format_display_label(format: ExportFormat) -> String {
    match format {
        ExportFormat::Mp4 => t!("export.format.mp4").into_owned(),
        ExportFormat::Mov => t!("export.format.mov").into_owned(),
        ExportFormat::MovAlpha => t!("export.format.mov_alpha").into_owned(),
        ExportFormat::Fcpxml => t!("export.format.fcpxml").into_owned(),
        ExportFormat::PremiereXml => t!("export.format.premiere_xml").into_owned(),
        ExportFormat::Otio => t!("export.format.otio").into_owned(),
        ExportFormat::Jianying => t!("export.format.jianying").into_owned(),
        ExportFormat::Wav => t!("export.format.wav").into_owned(),
        ExportFormat::Png => t!("export.format.png").into_owned(),
        ExportFormat::Srt => t!("export.format.srt").into_owned(),
        ExportFormat::Vtt => t!("export.format.vtt").into_owned(),
    }
}

fn render_field_header(
    label: String,
    trailing_badge: Option<Badge>,
    theme: &VivaTheme,
) -> AnyElement {
    div()
        .w_full()
        .flex()
        .items_center()
        .justify_between()
        .gap(theme.spacing.sm)
        .child(
            div()
                .text_size(theme.typography.label)
                .font_weight(FontWeight::MEDIUM)
                .text_color(theme.colors.text.secondary)
                .child(SharedString::from(label)),
        )
        .when_some(trailing_badge, |row, badge| row.child(badge))
        .into_any_element()
}

/// Render the native Export Settings modal using Viva's theme tokens and reusable UI primitives.
#[allow(clippy::too_many_arguments)]
pub fn render_export_settings_modal(
    state: &ExportModalState,
    seq_w: u32,
    seq_h: u32,
    seq_fps: u32,
    busy: bool,
    on_action: impl Fn(ExportModalAction, &mut Window, &mut App) + 'static,
    _window: &mut Window,
    cx: &mut App,
) -> AnyElement {
    let theme = cx.viva_theme().clone();
    let on_action: ExportActionHandler = Rc::new(on_action);

    let (out_w, out_h) = state.resolution.resolve_dimensions(seq_w, seq_h);
    let out_fps = state.fps.resolve_fps(seq_fps);
    let is_video = state.is_video_format();
    let dest_display = state.resolved_destination().display().to_string();

    // Primary export formats shown in the top segmented control.
    const FORMAT_OPTIONS: [ExportFormat; 5] = [
        ExportFormat::Mp4,
        ExportFormat::Mov,
        ExportFormat::Fcpxml,
        ExportFormat::Otio,
        ExportFormat::Jianying,
    ];
    let selected_format_idx = match state.format {
        ExportFormat::Mp4 => Some(0),
        ExportFormat::Mov | ExportFormat::MovAlpha => Some(1),
        ExportFormat::Fcpxml => Some(2),
        ExportFormat::Otio => Some(3),
        ExportFormat::Jianying => Some(4),
        _ => None,
    };

    let format_items = vec![
        SegmentItem::new(t!("export.format.mp4").into_owned())
            .icon(IconName::Film)
            .disabled(busy),
        SegmentItem::new(t!("export.format.mov").into_owned())
            .icon(IconName::Film)
            .disabled(busy),
        SegmentItem::new(t!("export.format.fcpxml").into_owned())
            .icon(IconName::FileCode)
            .disabled(busy),
        SegmentItem::new(t!("export.format.otio").into_owned())
            .icon(IconName::FileBraces)
            .disabled(busy),
        SegmentItem::new(t!("export.format.jianying").into_owned())
            .icon(IconName::Scissors)
            .disabled(busy),
    ];

    let on_format_change = Rc::clone(&on_action);
    let format_control = SegmentedControl::new("export-format-seg", format_items)
        .selected(selected_format_idx.unwrap_or(0))
        .accessibility_label(t!("export.section.format").into_owned())
        .on_change(move |idx, window, cx| {
            if let Some(&fmt) = FORMAT_OPTIONS.get(idx) {
                on_format_change(ExportModalAction::SetFormat(fmt), window, cx);
            }
        });

    let active_format_badge = if selected_format_idx.is_none() {
        Some(Badge::new(format_display_label(state.format)).variant(BadgeVariant::Accent))
    } else if state.format == ExportFormat::MovAlpha {
        Some(Badge::new(t!("export.badge.alpha").into_owned()).variant(BadgeVariant::Accent))
    } else {
        None
    };

    let format_section = div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme.spacing.xs)
        .child(render_field_header(
            t!("export.section.format").into_owned(),
            active_format_badge,
            &theme,
        ))
        .child(format_control);

    // Video settings (Codec, Resolution, FPS) when exporting MP4 / MOV / MOV Alpha.
    let video_section = is_video.then(|| {
        const CODEC_OPTIONS: [ExportVideoCodec; 4] = [
            ExportVideoCodec::H264,
            ExportVideoCodec::Hevc,
            ExportVideoCodec::ProRes422,
            ExportVideoCodec::ProRes4444Alpha,
        ];
        let codec_idx = CODEC_OPTIONS
            .iter()
            .position(|&c| c == state.codec)
            .unwrap_or(0);
        let codec_items = vec![
            SegmentItem::new(t!("export.codec.h264").into_owned()).disabled(busy),
            SegmentItem::new(t!("export.codec.hevc").into_owned()).disabled(busy),
            SegmentItem::new(t!("export.codec.prores_422").into_owned()).disabled(busy),
            SegmentItem::new(t!("export.codec.prores_4444_alpha").into_owned()).disabled(busy),
        ];
        let on_codec = Rc::clone(&on_action);
        let codec_control = SegmentedControl::new("export-codec-seg", codec_items)
            .selected(codec_idx)
            .accessibility_label(t!("export.section.codec").into_owned())
            .on_change(move |idx, window, cx| {
                if let Some(&codec) = CODEC_OPTIONS.get(idx) {
                    on_codec(ExportModalAction::SetCodec(codec), window, cx);
                }
            });
        let codec_hint = if state.codec == ExportVideoCodec::ProRes4444Alpha
            || state.format == ExportFormat::MovAlpha
        {
            t!("export.codec.alpha_hint").into_owned()
        } else {
            t!("export.codec.hardware_hint").into_owned()
        };

        const RES_OPTIONS: [ExportResolutionPreset; 4] = [
            ExportResolutionPreset::MatchSequence,
            ExportResolutionPreset::Hd720p,
            ExportResolutionPreset::Fhd1080p,
            ExportResolutionPreset::Uhd4k,
        ];
        let res_idx = RES_OPTIONS
            .iter()
            .position(|&r| r == state.resolution)
            .unwrap_or(0);
        let res_items = vec![
            SegmentItem::new(t!("export.resolution.match_sequence").into_owned()).disabled(busy),
            SegmentItem::new(t!("export.resolution.hd_720p").into_owned()).disabled(busy),
            SegmentItem::new(t!("export.resolution.fhd_1080p").into_owned()).disabled(busy),
            SegmentItem::new(t!("export.resolution.uhd_4k").into_owned()).disabled(busy),
        ];
        let on_res = Rc::clone(&on_action);
        let res_control = SegmentedControl::new("export-resolution-seg", res_items)
            .selected(res_idx)
            .accessibility_label(t!("export.section.resolution").into_owned())
            .on_change(move |idx, window, cx| {
                if let Some(&preset) = RES_OPTIONS.get(idx) {
                    on_res(ExportModalAction::SetResolution(preset), window, cx);
                }
            });
        let dim_badge =
            Badge::new(t!("export.badge.dimensions", width = out_w, height = out_h).into_owned())
                .variant(BadgeVariant::Outline);

        const FPS_OPTIONS: [ExportFpsPreset; 4] = [
            ExportFpsPreset::MatchSequence,
            ExportFpsPreset::Fps24,
            ExportFpsPreset::Fps30,
            ExportFpsPreset::Fps60,
        ];
        let fps_idx = FPS_OPTIONS
            .iter()
            .position(|&f| f == state.fps)
            .unwrap_or(0);
        let fps_items = vec![
            SegmentItem::new(t!("export.fps.match_sequence").into_owned()).disabled(busy),
            SegmentItem::new(t!("export.fps.fps_24").into_owned()).disabled(busy),
            SegmentItem::new(t!("export.fps.fps_30").into_owned()).disabled(busy),
            SegmentItem::new(t!("export.fps.fps_60").into_owned()).disabled(busy),
        ];
        let on_fps = Rc::clone(&on_action);
        let fps_control = SegmentedControl::new("export-fps-seg", fps_items)
            .selected(fps_idx)
            .accessibility_label(t!("export.section.fps").into_owned())
            .on_change(move |idx, window, cx| {
                if let Some(&preset) = FPS_OPTIONS.get(idx) {
                    on_fps(ExportModalAction::SetFps(preset), window, cx);
                }
            });
        let fps_badge = Badge::new(t!("export.badge.fps_value", fps = out_fps).into_owned())
            .variant(BadgeVariant::Outline);

        div()
            .w_full()
            .flex()
            .flex_col()
            .gap(theme.spacing.md)
            .p(theme.spacing.md)
            .rounded(theme.radii.md)
            .bg(theme.colors.bg.panel)
            .border_1()
            .border_color(theme.colors.border.subtle)
            .child(
                div()
                    .w_full()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs)
                    .child(render_field_header(
                        t!("export.section.codec").into_owned(),
                        None,
                        &theme,
                    ))
                    .child(codec_control)
                    .child(
                        div()
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.tertiary)
                            .child(SharedString::from(codec_hint)),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs)
                    .child(render_field_header(
                        t!("export.section.resolution").into_owned(),
                        Some(dim_badge),
                        &theme,
                    ))
                    .child(res_control),
            )
            .child(
                div()
                    .w_full()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs)
                    .child(render_field_header(
                        t!("export.section.fps").into_owned(),
                        Some(fps_badge),
                        &theme,
                    ))
                    .child(fps_control),
            )
    });

    // Subtitle options (burn-in & .srt sidecar)
    let supports_burn_in = is_video || state.format == ExportFormat::Png;
    let supports_srt_sidecar =
        state.format != ExportFormat::Srt && state.format != ExportFormat::Vtt;

    let on_burn = Rc::clone(&on_action);
    let burn_btn = Button::new("export-toggle-burn-subtitles")
        .variant(ButtonVariant::Secondary)
        .size(ButtonSize::Sm)
        .icon(if state.burn_subtitles {
            IconName::Check
        } else {
            IconName::Captions
        })
        .selected(state.burn_subtitles && supports_burn_in)
        .disabled(busy || !supports_burn_in)
        .label(t!("export.subtitles.burn_in").into_owned())
        .tooltip(t!("export.subtitles.burn_in_hint").into_owned())
        .on_click(move |_, window, cx| {
            on_burn(ExportModalAction::ToggleBurnSubtitles, window, cx);
        });

    let on_srt = Rc::clone(&on_action);
    let srt_btn = Button::new("export-toggle-srt-sidecar")
        .variant(ButtonVariant::Secondary)
        .size(ButtonSize::Sm)
        .icon(if state.export_srt_sidecar {
            IconName::Check
        } else {
            IconName::FileText
        })
        .selected(state.export_srt_sidecar && supports_srt_sidecar)
        .disabled(busy || !supports_srt_sidecar)
        .label(t!("export.subtitles.srt_sidecar").into_owned())
        .tooltip(t!("export.subtitles.srt_sidecar_hint").into_owned())
        .on_click(move |_, window, cx| {
            on_srt(ExportModalAction::ToggleSrtSidecar, window, cx);
        });

    let subtitles_section = div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme.spacing.xs)
        .child(render_field_header(
            t!("export.section.subtitles").into_owned(),
            None,
            &theme,
        ))
        .child(
            div()
                .w_full()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme.spacing.sm)
                .child(burn_btn)
                .child(srt_btn),
        );

    // Save location row
    let on_browse = Rc::clone(&on_action);
    let destination_section = div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme.spacing.xs)
        .child(render_field_header(
            t!("export.section.destination").into_owned(),
            None,
            &theme,
        ))
        .child(
            div()
                .w_full()
                .flex()
                .items_center()
                .justify_between()
                .gap(theme.spacing.sm)
                .p(theme.spacing.sm)
                .rounded(theme.radii.md)
                .bg(theme.colors.bg.panel)
                .border_1()
                .border_color(theme.colors.border.subtle)
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .items_center()
                        .gap(theme.spacing.sm)
                        .child(
                            Icon::new(IconName::FolderOpen)
                                .size(IconSize::Sm)
                                .color(theme.colors.text.secondary),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .font_family("Menlo")
                                .text_size(theme.typography.caption)
                                .text_color(theme.colors.text.primary)
                                .child(SharedString::from(dest_display)),
                        ),
                )
                .child(
                    Button::new("export-browse-location")
                        .variant(ButtonVariant::Secondary)
                        .size(ButtonSize::Sm)
                        .icon(IconName::FolderOpen)
                        .disabled(busy)
                        .label(t!("export.action.choose_location").into_owned())
                        .on_click(move |_, window, cx| {
                            on_browse(ExportModalAction::BrowseDestination, window, cx);
                        }),
                ),
        );

    // Compact summary strip
    let mut summary_badges =
        vec![Badge::new(format_display_label(state.format)).variant(BadgeVariant::Accent)];
    if is_video {
        summary_badges.push(
            Badge::new(t!("export.badge.dimensions", width = out_w, height = out_h).into_owned())
                .variant(BadgeVariant::Neutral),
        );
        summary_badges.push(
            Badge::new(t!("export.badge.fps_value", fps = out_fps).into_owned())
                .variant(BadgeVariant::Neutral),
        );
    }
    if supports_burn_in && state.burn_subtitles {
        summary_badges
            .push(Badge::new(t!("export.badge.burn_in").into_owned()).variant(BadgeVariant::Info));
    }
    if supports_srt_sidecar && state.export_srt_sidecar {
        summary_badges.push(
            Badge::new(t!("export.badge.srt_sidecar").into_owned()).variant(BadgeVariant::Info),
        );
    }

    let summary_strip = div()
        .w_full()
        .flex()
        .flex_wrap()
        .items_center()
        .gap(theme.spacing.xs)
        .children(summary_badges);

    // Active progress bar (when exporting)
    let progress_section = (busy || state.progress.is_some()).then(|| {
        let stage = t!(
            "export.progress.exporting",
            filename = state.filename.as_str()
        )
        .into_owned();
        let mut bar = TaskProgress::new("export-modal-progress", stage).compact(true);
        if let Some(p) = state.progress {
            let pct = (p.fraction() * 100.0).round() as u32;
            bar = bar.progress(p.fraction()).detail(
                t!(
                    "export.progress.detail",
                    completed = p.completed_frames,
                    total = p.total_frames,
                    percent = pct
                )
                .into_owned(),
            );
        } else {
            bar = bar
                .indeterminate()
                .detail(t!("export.progress.preparing").into_owned());
        }
        bar
    });

    let on_confirm = Rc::clone(&on_action);
    let on_cancel = Rc::clone(&on_action);

    Modal::new(
        "viva-export-settings-modal",
        t!("export.modal.title").into_owned(),
    )
    .icon(IconName::Download)
    .description(t!("export.modal.description").into_owned())
    .max_w(theme.spacing.xxl * 24.0)
    .confirm_label(t!("export.action.export").into_owned())
    .cancel_label(t!("export.action.cancel").into_owned())
    .confirm_disabled(busy)
    .confirm_loading(busy)
    .on_confirm(move |_, window, cx| {
        on_confirm(ExportModalAction::ConfirmExport, window, cx);
    })
    .on_cancel(move |window, cx| {
        on_cancel(ExportModalAction::Cancel, window, cx);
    })
    .child(format_section)
    .when_some(video_section, |modal, section| modal.child(section))
    .child(subtitles_section)
    .child(destination_section)
    .child(summary_strip)
    .when_some(progress_section, |modal, prog| modal.child(prog))
    .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_modal_state_defaults_and_video_detection() {
        let state = ExportModalState::default();
        assert!(!state.is_open);
        assert_eq!(state.format, ExportFormat::Mp4);
        assert_eq!(state.codec, ExportVideoCodec::H264);
        assert_eq!(state.resolution, ExportResolutionPreset::MatchSequence);
        assert_eq!(state.fps, ExportFpsPreset::MatchSequence);
        assert!(state.burn_subtitles);
        assert!(!state.export_srt_sidecar);
        assert!(state.is_video_format());
        assert!(state.filename.ends_with(".mp4"));
        assert!(state.progress.is_none());
        assert!(state.last_completed.is_none());
    }

    #[test]
    fn export_modal_state_syncs_extensions_across_formats_and_codecs() {
        let mut state = ExportModalState::default();
        state.open_for_format(ExportFormat::Mp4, "Launch Demo 2027");
        assert!(state.is_open);
        assert_eq!(state.filename, "Launch-Demo-2027.mp4");
        assert_eq!(state.codec, ExportVideoCodec::H264);

        // HEVC stays MP4
        state.set_codec(ExportVideoCodec::Hevc);
        assert_eq!(state.format, ExportFormat::Mp4);
        assert_eq!(state.filename, "Launch-Demo-2027.mp4");

        // ProRes 422 switches container to MOV
        state.set_codec(ExportVideoCodec::ProRes422);
        assert_eq!(state.format, ExportFormat::Mov);
        assert_eq!(state.filename, "Launch-Demo-2027.mov");
        assert!(state.is_video_format());

        // ProRes 4444 Alpha switches container to MovAlpha
        state.set_codec(ExportVideoCodec::ProRes4444Alpha);
        assert_eq!(state.format, ExportFormat::MovAlpha);
        assert_eq!(state.filename, "Launch-Demo-2027.mov");
        assert!(state.is_video_format());

        // Switching to NLE interchange formats updates extension cleanly
        state.set_format(ExportFormat::Fcpxml);
        assert_eq!(state.filename, "Launch-Demo-2027.fcpxml");
        assert!(!state.is_video_format());

        state.set_format(ExportFormat::Otio);
        assert_eq!(state.filename, "Launch-Demo-2027.otio");

        state.set_format(ExportFormat::Jianying);
        assert_eq!(state.filename, "Launch-Demo-2027");

        // Switching back to MP4 restores .mp4 and non-ProRes codec
        state.set_format(ExportFormat::Mp4);
        assert_eq!(state.filename, "Launch-Demo-2027.mp4");
        assert_eq!(state.codec, ExportVideoCodec::H264);

        // Switching directly to MOV selects ProRes 422
        state.set_format(ExportFormat::Mov);
        assert_eq!(state.filename, "Launch-Demo-2027.mov");
        assert_eq!(state.codec, ExportVideoCodec::ProRes422);

        state.close();
        assert!(!state.is_open);
    }

    #[test]
    fn build_job_config_and_destination_path_override() {
        let mut state = ExportModalState::default();
        state.open_for_format(ExportFormat::Mp4, "Final Cut");
        state.resolution = ExportResolutionPreset::Uhd4k;
        state.fps = ExportFpsPreset::Fps60;
        state.burn_subtitles = false;
        state.export_srt_sidecar = true;
        state.set_destination_path(PathBuf::from("/tmp/viva-exports/master"));

        assert_eq!(state.output_dir, PathBuf::from("/tmp/viva-exports"));
        assert_eq!(state.filename, "master.mp4");
        assert_eq!(
            state.resolved_destination(),
            PathBuf::from("/tmp/viva-exports/master.mp4")
        );

        let cfg = state.build_job_config();
        assert_eq!(cfg.format, ExportFormat::Mp4);
        assert_eq!(
            cfg.destination,
            PathBuf::from("/tmp/viva-exports/master.mp4")
        );
        assert_eq!(cfg.resolution, ExportResolutionPreset::Uhd4k);
        assert_eq!(cfg.codec, ExportVideoCodec::H264);
        assert_eq!(cfg.fps, ExportFpsPreset::Fps60);
        assert!(!cfg.burn_subtitles);
        assert!(cfg.export_srt_sidecar);
    }

    #[test]
    fn sanitize_export_stem_handles_unicode_punctuation_and_empty_inputs() {
        assert_eq!(
            sanitize_export_stem("Viva Demo Project"),
            "Viva-Demo-Project"
        );
        assert_eq!(sanitize_export_stem("春季剪辑 / 01"), "春季剪辑-01");
        assert_eq!(sanitize_export_stem("../../../etc/passwd"), "etc-passwd");
        assert_eq!(sanitize_export_stem("   "), "viva-export");
        assert_eq!(sanitize_export_stem("---___---"), "viva-export");
        assert_eq!(sanitize_export_stem("clip_01: final?"), "clip_01-final");
    }

    #[test]
    fn applescript_save_dialog_escapes_quotes_and_backslashes() {
        let script = build_choose_file_name_applescript(
            r#"Save "Video"\Draft"#,
            Path::new("/nonexistent/dir"),
            r#"demo "1".mp4"#,
        );
        assert!(script.contains(r#"with prompt "Save \"Video\"\\Draft""#));
        assert!(script.contains(r#"default name "demo \"1\".mp4""#));
        assert!(!script.contains("default location"));
    }

    #[test]
    fn export_locale_keys_resolve_in_en_and_zh_cn() {
        let keys = [
            "export.modal.title",
            "export.modal.description",
            "export.section.format",
            "export.section.codec",
            "export.section.resolution",
            "export.section.fps",
            "export.section.subtitles",
            "export.section.destination",
            "export.action.export",
            "export.action.choose_location",
            "export.action.reveal_in_finder",
            "export.action.open",
            "export.action.cancel",
            "export.completed.title",
        ];
        for key in keys {
            let en = t!(key, locale = "en");
            let zh = t!(key, locale = "zh-CN");
            assert_ne!(en.as_ref(), key, "missing en translation for {key}");
            assert_ne!(zh.as_ref(), key, "missing zh-CN translation for {key}");
            assert!(!en.trim().is_empty());
            assert!(!zh.trim().is_empty());
        }

        assert_eq!(
            t!(
                "export.progress.detail",
                locale = "en",
                completed = 12,
                total = 30,
                percent = 40
            ),
            "Frame 12 of 30 (40%)"
        );
        assert_eq!(
            t!(
                "export.progress.detail",
                locale = "zh-CN",
                completed = 12,
                total = 30,
                percent = 40
            ),
            "第 12 / 30 帧 (40%)"
        );
        assert_eq!(
            t!(
                "export.completed.banner",
                locale = "en",
                filename = "out.mp4"
            ),
            "Exported out.mp4"
        );
        assert_eq!(
            t!(
                "export.completed.banner",
                locale = "zh-CN",
                filename = "out.mp4"
            ),
            "已导出 out.mp4"
        );
    }
}
