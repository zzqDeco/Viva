//! Project lifecycle helpers for `#shell-header`:
//! - Inline project title rename (`normalize_project_title` + `VivaWorkbench` rename flow)
//! - Workspace archival / Save Project As Folder (`clone_workspace_to_project_folder` + macOS picker)
//! - Pure Pro NLE `J / K / L` shuttle playback rate state machine & badge formatting

use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result, bail};
use gpui::{AppContext as _, Context, Entity, FocusHandle, Focusable, Subscription, Window};
use gpui_component::input::{InputEvent, InputState};
use rust_i18n::t;

use crate::browser_view::pick_folder_via_osascript;
use crate::workbench::VivaWorkbench;

/// Maximum character length enforced on normalized project titles.
const MAX_PROJECT_TITLE_CHARS: usize = 120;
/// Maximum character length for auto-slugged project archive folder names.
const MAX_ARCHIVE_SLUG_CHARS: usize = 48;

/// Runtime state for inline titlebar project rename and Pro NLE `J / K / L` shuttle playback.
#[derive(Default)]
pub struct ProjectLifecycleState {
    pub renaming_title: bool,
    pub rename_input: Option<Entity<InputState>>,
    pub rename_sub: Option<Subscription>,
    pub rename_focus: Option<FocusHandle>,
    /// Shuttle playback rate (`0.0` when stopped, `+1.0/+2.0/+4.0` forward, `-1.0/-2.0/-4.0` reverse).
    pub shuttle_rate: f64,
}

/// Normalizes a user-edited project title: trims surrounding whitespace, collapses internal
/// newlines, tabs, and whitespace runs into single spaces, caps at 120 characters, and returns
/// `None` when empty.
pub fn normalize_project_title(raw: &str) -> Option<String> {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return None;
    }
    let capped: String = collapsed.chars().take(MAX_PROJECT_TITLE_CHARS).collect();
    let trimmed = capped.trim_end();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Produces a clean, filesystem-safe subfolder slug from `title`, falling back to `"viva-project"`.
fn slugify_project_title(title: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = true;
    for ch in title.trim().chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                if slug.chars().count() >= MAX_ARCHIVE_SLUG_CHARS {
                    break;
                }
                slug.push(lower);
            }
            prev_dash = false;
        } else if !prev_dash && slug.chars().count() < MAX_ARCHIVE_SLUG_CHARS {
            slug.push('-');
            prev_dash = true;
        }
        if slug.chars().count() >= MAX_ARCHIVE_SLUG_CHARS {
            break;
        }
    }
    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "viva-project".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Resolves the target directory for Save Project As Folder:
/// if `chosen_dir` is non-empty and not already a Viva project (`source/flova.html` absent),
/// creates a clean collision-free slugged subfolder derived from `project_title`; otherwise
/// archives directly into `chosen_dir`.
pub fn resolve_save_as_target_dir(chosen_dir: &Path, project_title: &str) -> PathBuf {
    let is_viva_project = chosen_dir.join("source").join("flova.html").exists();
    let has_entries = std::fs::read_dir(chosen_dir)
        .ok()
        .and_then(|mut it| it.next())
        .is_some();

    if has_entries && !is_viva_project {
        let slug = slugify_project_title(project_title);
        let base = chosen_dir.join(&slug);
        if !base.exists() {
            return base;
        }
        for suffix in 2..1000 {
            let candidate = chosen_dir.join(format!("{slug}-{suffix}"));
            if !candidate.exists() {
                return candidate;
            }
        }
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        chosen_dir.join(format!("{slug}-{ts}"))
    } else {
        chosen_dir.to_path_buf()
    }
}

/// Lexically normalizes `.` and `..` components on an absolute path without requiring it to exist.
fn lexical_normalize(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let mut out = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Canonicalizes `path`, or canonicalizes its deepest existing ancestor and re-appends any
/// non-existent suffix components. Handles macOS `/tmp` -> `/private/tmp` symlinks reliably even
/// when `dst_root` has not been created yet.
fn resolve_canonical_path(path: &Path) -> PathBuf {
    let normalized = lexical_normalize(path);
    if let Ok(canon) = std::fs::canonicalize(&normalized) {
        return canon;
    }
    let mut missing_tail = Vec::new();
    let mut cursor = normalized.as_path();
    while let Some(name) = cursor.file_name() {
        missing_tail.push(name.to_os_string());
        let Some(parent) = cursor.parent() else {
            break;
        };
        if let Ok(canon_parent) = std::fs::canonicalize(parent) {
            let mut resolved = canon_parent;
            for part in missing_tail.into_iter().rev() {
                resolved.push(part);
            }
            return resolved;
        }
        cursor = parent;
    }
    normalized
}

/// Returns `true` for transient cache/lock files inside `.viva/` that should be skipped when
/// cloning a workspace to a new project folder.
fn is_transient_viva_cache_entry(name: &str) -> bool {
    name == "asr-cache"
        || name == "scratch"
        || (name.starts_with("preview-mix-") && name.ends_with(".wav"))
        || name.ends_with(".tmp")
        || name.ends_with(".viva-tmp")
        || name.ends_with(".lock")
}

/// Recursively copies `src_dir` into `dst_dir`, optionally skipping transient `.viva/` caches.
fn copy_dir_recursive(src_dir: &Path, dst_dir: &Path, skip_viva_caches: bool) -> Result<()> {
    std::fs::create_dir_all(dst_dir)
        .with_context(|| format!("Failed to create directory {}", dst_dir.display()))?;

    for entry in std::fs::read_dir(src_dir)
        .with_context(|| format!("Failed to read directory {}", src_dir.display()))?
    {
        let entry = entry?;
        let file_name = entry.file_name();
        if skip_viva_caches
            && let Some(name_str) = file_name.to_str()
            && is_transient_viva_cache_entry(name_str)
        {
            continue;
        }

        let src_path = entry.path();
        let dst_path = dst_dir.join(&file_name);
        let file_type = entry.file_type()?;

        if file_type.is_dir() {
            copy_dir_recursive(&src_path, &dst_path, skip_viva_caches)?;
        } else if file_type.is_file() {
            std::fs::copy(&src_path, &dst_path).with_context(|| {
                format!(
                    "Failed to copy {} to {}",
                    src_path.display(),
                    dst_path.display()
                )
            })?;
        } else if file_type.is_symlink() {
            // Dereference regular-file symlinks for self-contained archives; skip dir symlinks
            // to guarantee termination and avoid symlink cycles.
            if let Ok(meta) = std::fs::metadata(&src_path)
                && meta.is_file()
            {
                std::fs::copy(&src_path, &dst_path).with_context(|| {
                    format!(
                        "Failed to copy symlink target {} to {}",
                        src_path.display(),
                        dst_path.display()
                    )
                })?;
            }
        }
    }
    Ok(())
}

/// Clones a Viva project workspace at `src_root` into `dst_root` while skipping transient cache
/// artifacts (`preview-mix-*.wav`, `asr-cache/`, `.tmp`, `.lock`).
///
/// Refuses if `dst_root` is equal to or nested inside `src_root` to prevent infinite recursion.
pub fn clone_workspace_to_project_folder(src_root: &Path, dst_root: &Path) -> Result<()> {
    if !src_root.is_dir() {
        bail!(
            "Source project workspace does not exist: {}",
            src_root.display()
        );
    }

    let src_canon = resolve_canonical_path(src_root);
    let dst_canon = resolve_canonical_path(dst_root);
    if dst_canon == src_canon || dst_canon.starts_with(&src_canon) {
        bail!(
            "Destination folder {} cannot be equal to or inside source workspace {}",
            dst_root.display(),
            src_root.display()
        );
    }

    std::fs::create_dir_all(dst_root).with_context(|| {
        format!(
            "Failed to create destination workspace {}",
            dst_root.display()
        )
    })?;

    for dir_name in ["source", "media", "docs", "skills", "outputs"] {
        let src_dir = src_root.join(dir_name);
        if src_dir.is_dir() {
            copy_dir_recursive(&src_dir, &dst_root.join(dir_name), false)?;
        }
    }

    if let Ok(entries) = std::fs::read_dir(src_root) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let is_top_md = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
            if is_top_md && let Some(name) = path.file_name() {
                let dst_md = dst_root.join(name);
                std::fs::copy(&path, &dst_md).with_context(|| {
                    format!("Failed to copy {} to {}", path.display(), dst_md.display())
                })?;
            }
        }
    }

    let src_viva = src_root.join(".viva");
    if src_viva.is_dir() {
        copy_dir_recursive(&src_viva, &dst_root.join(".viva"), true)?;
    }

    Ok(())
}

/// Pure Pro NLE `J / K / L` shuttle playback rate state machine:
/// - `'l' | 'L'`: starts forward `1.0×`, steps `1.0 -> 2.0 -> 4.0×`
/// - `'k' | 'K'`: stops playback (`0.0`)
/// - `'j' | 'J'`: starts reverse `-1.0×`, steps `-1.0 -> -2.0 -> -4.0×`
pub fn next_jkl_shuttle_rate(current_rate: f64, is_playing: bool, key: char) -> f64 {
    let valid_rate = if current_rate.is_finite() {
        current_rate
    } else {
        0.0
    };
    match key {
        'l' | 'L' => {
            if !is_playing || valid_rate <= 0.0 {
                1.0
            } else if valid_rate < 1.5 {
                2.0
            } else {
                4.0
            }
        }
        'k' | 'K' => 0.0,
        'j' | 'J' => {
            if !is_playing || valid_rate >= 0.0 {
                -1.0
            } else if valid_rate > -1.5 {
                -2.0
            } else {
                -4.0
            }
        }
        _ => valid_rate,
    }
}

/// Formats a compact shuttle speed badge (e.g. `"2×"`, `"4×"`, `"-1×"`, `"-2×"`, `"-4×"`, or
/// `"{rate:.1}×"` for fractional rates). Returns `None` when stopped or playing at normal `1×`.
pub fn format_shuttle_rate_badge(rate: f64, is_playing: bool) -> Option<String> {
    if !is_playing || !rate.is_finite() || rate.abs() < 0.05 || (rate - 1.0).abs() < 0.05 {
        return None;
    }
    let rounded = rate.round();
    if (rate - rounded).abs() < 0.05 {
        Some(format!("{}×", rounded as i64))
    } else {
        Some(format!("{rate:.1}×"))
    }
}

impl VivaWorkbench {
    /// Opens the inline titlebar rename editor populated with the active project title.
    pub fn begin_inline_project_rename(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let input = if let Some(existing) = self.shell.project.rename_input.clone() {
            existing
        } else {
            let placeholder = t!("shell.project.rename_placeholder").into_owned();
            let created = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
            let fh = created.read(cx).focus_handle(cx);
            let sub = cx.subscribe_in(
                &created,
                window,
                |this, _state, ev: &InputEvent, window, cx| match ev {
                    InputEvent::PressEnter { .. } => {
                        this.commit_inline_project_rename(Some(window), cx);
                    }
                    InputEvent::Blur => {
                        this.commit_inline_project_rename(None, cx);
                    }
                    _ => {}
                },
            );
            self.shell.project.rename_input = Some(created.clone());
            self.shell.project.rename_focus = Some(fh);
            self.shell.project.rename_sub = Some(sub);
            created
        };

        let current_title = self.doc.title.clone();
        input.update(cx, |state, cx| {
            state.set_value(current_title, window, cx);
        });
        self.shell.project.renaming_title = true;
        if let Some(ref fh) = self.shell.project.rename_focus {
            window.focus(fh, cx);
        }
        cx.notify();
    }

    /// Commits the inline titlebar project rename if non-empty and changed, creating a revision.
    pub fn commit_inline_project_rename(
        &mut self,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        if !self.shell.project.renaming_title {
            return;
        }
        let raw = self
            .shell
            .project
            .rename_input
            .as_ref()
            .map(|input| input.read(cx).value().to_string())
            .unwrap_or_default();
        self.shell.project.renaming_title = false;

        if let Some(next) = normalize_project_title(&raw)
            && next != self.doc.title
        {
            self.doc.title = next.clone();
            let commit_msg = t!("shell.project.renamed_commit", title = next.as_str()).into_owned();
            self.commit_doc(&commit_msg);
            self.status_banner =
                t!("shell.project.renamed_banner", title = next.as_str()).into_owned();
        }

        if let Some(w) = window {
            w.focus(&self.focus_handle, cx);
        }
        cx.notify();
    }

    /// Cancels inline project rename without modifying `self.doc.title`.
    pub(crate) fn cancel_inline_project_rename(
        &mut self,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        self.shell.project.renaming_title = false;
        if let Some(w) = window {
            w.focus(&self.focus_handle, cx);
        }
        cx.notify();
    }

    /// Prompts for a destination folder via macOS `osascript`, archives the current workspace
    /// into it (skipping transient caches) on a background executor, and switches to the copy.
    pub(crate) fn trigger_save_project_as_folder(&mut self, cx: &mut Context<Self>) {
        let prompt = t!("shell.project.save_as_folder_prompt").into_owned();
        let src_root = self.workspace.root.clone();
        let project_title = self.doc.title.clone();
        self.status_banner = t!("shell.status.opening_folder_picker").into_owned();
        cx.notify();

        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    let Some(chosen_dir) = pick_folder_via_osascript(&prompt)? else {
                        return Ok::<Option<PathBuf>, anyhow::Error>(None);
                    };
                    let target_dir = resolve_save_as_target_dir(&chosen_dir, &project_title);
                    clone_workspace_to_project_folder(&src_root, &target_dir)?;
                    Ok(Some(target_dir))
                })
                .await;

            let _ = this.update(cx, |view, cx| match result {
                Ok(Some(target_dir)) => {
                    view.switch_project_workspace(target_dir.clone(), false, cx);
                    if view.workspace.root == target_dir {
                        if view
                            .pending_toasts
                            .last()
                            .is_some_and(|(level, _)| *level == 1)
                        {
                            view.pending_toasts.pop();
                        }
                        let path_str = view.workspace.root.display().to_string();
                        let banner = t!(
                            "shell.status.project_saved_as",
                            title = view.doc.title.as_str(),
                            path = path_str.as_str()
                        )
                        .into_owned();
                        view.status_banner = banner.clone();
                        view.push_toast(1, banner);
                        cx.notify();
                    }
                }
                Ok(None) => {
                    view.status_banner = t!("shell.status.project_folder_cancelled").into_owned();
                    cx.notify();
                }
                Err(e) => {
                    let msg = t!("shell.status.project_save_as_failed", error = e.to_string())
                        .into_owned();
                    view.status_banner = msg.clone();
                    view.push_toast(3, msg);
                    cx.notify();
                }
            });
        })
        .detach();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()))
    }

    #[test]
    fn normalize_project_title_trims_collapses_caps_and_rejects_empty() {
        assert_eq!(normalize_project_title(""), None);
        assert_eq!(normalize_project_title("   \t\n\r  "), None);
        assert_eq!(
            normalize_project_title("  My Summer\n\tVlog\r\nEdit  "),
            Some("My Summer Vlog Edit".to_string())
        );
        assert_eq!(
            normalize_project_title("   Alpha   Beta   "),
            Some("Alpha Beta".to_string())
        );

        let long_ascii = "a".repeat(160);
        let norm_ascii = normalize_project_title(&long_ascii).expect("capped ascii");
        assert_eq!(norm_ascii.chars().count(), 120);

        let long_cjk = "剪".repeat(135);
        let norm_cjk = normalize_project_title(&long_cjk).expect("capped cjk");
        assert_eq!(norm_cjk.chars().count(), 120);
    }

    #[test]
    fn next_jkl_shuttle_rate_covers_all_transitions() {
        // From stopped: L -> +1, J -> -1, K -> 0
        assert_eq!(next_jkl_shuttle_rate(0.0, false, 'l'), 1.0);
        assert_eq!(next_jkl_shuttle_rate(0.0, false, 'L'), 1.0);
        assert_eq!(next_jkl_shuttle_rate(0.0, false, 'j'), -1.0);
        assert_eq!(next_jkl_shuttle_rate(0.0, false, 'J'), -1.0);
        assert_eq!(next_jkl_shuttle_rate(2.0, false, 'k'), 0.0);
        assert_eq!(next_jkl_shuttle_rate(2.0, false, 'K'), 0.0);
        // Paused with stale positive rate still starts at 1x on L and -1x on J
        assert_eq!(next_jkl_shuttle_rate(4.0, false, 'l'), 1.0);
        assert_eq!(next_jkl_shuttle_rate(-2.0, false, 'j'), -1.0);

        // Forward stepping: 1 -> 2 -> 4 -> 4
        assert_eq!(next_jkl_shuttle_rate(1.0, true, 'l'), 2.0);
        assert_eq!(next_jkl_shuttle_rate(2.0, true, 'l'), 4.0);
        assert_eq!(next_jkl_shuttle_rate(4.0, true, 'L'), 4.0);

        // Reversing direction immediately drops to -1x (or +1x)
        assert_eq!(next_jkl_shuttle_rate(4.0, true, 'j'), -1.0);
        assert_eq!(next_jkl_shuttle_rate(1.0, true, 'J'), -1.0);
        assert_eq!(next_jkl_shuttle_rate(-4.0, true, 'l'), 1.0);
        assert_eq!(next_jkl_shuttle_rate(-1.0, true, 'L'), 1.0);

        // Reverse stepping: -1 -> -2 -> -4 -> -4
        assert_eq!(next_jkl_shuttle_rate(-1.0, true, 'j'), -2.0);
        assert_eq!(next_jkl_shuttle_rate(-2.0, true, 'j'), -4.0);
        assert_eq!(next_jkl_shuttle_rate(-4.0, true, 'J'), -4.0);

        // K always stops
        assert_eq!(next_jkl_shuttle_rate(4.0, true, 'k'), 0.0);
        assert_eq!(next_jkl_shuttle_rate(-2.0, true, 'K'), 0.0);
    }

    #[test]
    fn format_shuttle_rate_badge_formats_and_hides_normal_or_stopped() {
        assert_eq!(format_shuttle_rate_badge(0.0, false), None);
        assert_eq!(format_shuttle_rate_badge(2.0, false), None);
        assert_eq!(format_shuttle_rate_badge(0.0, true), None);
        assert_eq!(format_shuttle_rate_badge(1.0, true), None);
        assert_eq!(format_shuttle_rate_badge(1.02, true), None);
        assert_eq!(format_shuttle_rate_badge(f64::NAN, true), None);

        assert_eq!(format_shuttle_rate_badge(2.0, true), Some("2×".to_string()));
        assert_eq!(format_shuttle_rate_badge(4.0, true), Some("4×".to_string()));
        assert_eq!(
            format_shuttle_rate_badge(-1.0, true),
            Some("-1×".to_string())
        );
        assert_eq!(
            format_shuttle_rate_badge(-2.0, true),
            Some("-2×".to_string())
        );
        assert_eq!(
            format_shuttle_rate_badge(-4.0, true),
            Some("-4×".to_string())
        );
        assert_eq!(
            format_shuttle_rate_badge(1.5, true),
            Some("1.5×".to_string())
        );
        assert_eq!(
            format_shuttle_rate_badge(-0.5, true),
            Some("-0.5×".to_string())
        );
    }

    #[test]
    fn clone_workspace_copies_project_tree_skips_caches_and_rejects_self_nested() {
        let root = unique_temp_dir("viva-archive-test");
        let src = root.join("src-proj");
        let dst = root.join("dst-proj");

        std::fs::create_dir_all(src.join("source")).unwrap();
        std::fs::create_dir_all(src.join("media")).unwrap();
        std::fs::create_dir_all(src.join("docs")).unwrap();
        std::fs::create_dir_all(src.join("skills/editing")).unwrap();
        std::fs::create_dir_all(src.join("outputs/exports")).unwrap();
        std::fs::create_dir_all(src.join(".viva/chat_sessions")).unwrap();
        std::fs::create_dir_all(src.join(".viva/revisions")).unwrap();
        std::fs::create_dir_all(src.join(".viva/annotations")).unwrap();
        std::fs::create_dir_all(src.join(".viva/captures")).unwrap();
        std::fs::create_dir_all(src.join(".viva/asr-cache")).unwrap();
        std::fs::create_dir_all(src.join(".viva/scratch")).unwrap();

        std::fs::write(src.join("source/flova.html"), "<timeline/>").unwrap();
        std::fs::write(src.join("media/clip.mp4"), b"video-bytes").unwrap();
        std::fs::write(src.join("docs/brief.md"), "# Brief").unwrap();
        std::fs::write(src.join("skills/editing/SKILL.md"), "# Skill").unwrap();
        std::fs::write(src.join("outputs/exports/cut.mp4"), b"export-bytes").unwrap();
        std::fs::write(src.join("DESIGN.md"), "# Design").unwrap();
        std::fs::write(src.join("AGENTS.md"), "# Rules").unwrap();
        std::fs::write(src.join(".viva/media-map.json"), r#"{"assets":[]}"#).unwrap();
        std::fs::write(src.join(".viva/assets_meta.json"), r#"{}"#).unwrap();
        std::fs::write(src.join(".viva/chat_sessions/s1.json"), r#"{"id":"s1"}"#).unwrap();
        std::fs::write(src.join(".viva/revisions/rev1.json"), r#"{"id":"rev1"}"#).unwrap();
        std::fs::write(src.join(".viva/annotations/ptf.png"), b"png").unwrap();
        std::fs::write(src.join(".viva/captures/cap.png"), b"cap").unwrap();
        // Transient caches that MUST be skipped
        std::fs::write(src.join(".viva/preview-mix-0.wav"), b"wav-cache").unwrap();
        std::fs::write(src.join(".viva/preview-mix-1.wav"), b"wav-cache-1").unwrap();
        std::fs::write(src.join(".viva/asr-cache/seg-0.json"), b"asr-cache").unwrap();
        std::fs::write(src.join(".viva/scratch/tmp.bin"), b"scratch").unwrap();

        // Self and nested destinations must be rejected
        assert!(clone_workspace_to_project_folder(&src, &src).is_err());
        assert!(clone_workspace_to_project_folder(&src, &src.join("nested-archive")).is_err());
        assert!(clone_workspace_to_project_folder(&src, &src.join("media/sub/copy")).is_err());

        // Valid sibling destination succeeds
        clone_workspace_to_project_folder(&src, &dst).expect("clone succeeds");

        assert_eq!(
            std::fs::read_to_string(dst.join("source/flova.html")).unwrap(),
            "<timeline/>"
        );
        assert_eq!(
            std::fs::read(dst.join("media/clip.mp4")).unwrap(),
            b"video-bytes"
        );
        assert!(dst.join("docs/brief.md").is_file());
        assert!(dst.join("skills/editing/SKILL.md").is_file());
        assert!(dst.join("outputs/exports/cut.mp4").is_file());
        assert!(dst.join("DESIGN.md").is_file());
        assert!(dst.join("AGENTS.md").is_file());
        assert!(dst.join(".viva/media-map.json").is_file());
        assert!(dst.join(".viva/assets_meta.json").is_file());
        assert!(dst.join(".viva/chat_sessions/s1.json").is_file());
        assert!(dst.join(".viva/revisions/rev1.json").is_file());
        assert!(dst.join(".viva/annotations/ptf.png").is_file());
        assert!(dst.join(".viva/captures/cap.png").is_file());

        // Transient caches must NOT exist in the cloned workspace
        assert!(!dst.join(".viva/preview-mix-0.wav").exists());
        assert!(!dst.join(".viva/preview-mix-1.wav").exists());
        assert!(!dst.join(".viva/asr-cache").exists());
        assert!(!dst.join(".viva/scratch").exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_save_as_target_dir_slugs_non_empty_parent_and_reuses_empty() {
        let root = unique_temp_dir("viva-save-as-target");
        let empty_dir = root.join("empty");
        let busy_dir = root.join("busy");
        let viva_dir = root.join("existing-viva");

        std::fs::create_dir_all(&empty_dir).unwrap();
        std::fs::create_dir_all(&busy_dir).unwrap();
        std::fs::write(busy_dir.join("notes.txt"), "keep").unwrap();
        std::fs::create_dir_all(viva_dir.join("source")).unwrap();
        std::fs::write(viva_dir.join("source/flova.html"), "<timeline/>").unwrap();

        assert_eq!(
            resolve_save_as_target_dir(&empty_dir, "My Summer Film"),
            empty_dir
        );
        assert_eq!(
            resolve_save_as_target_dir(&busy_dir, "My Summer Film!"),
            busy_dir.join("my-summer-film")
        );
        assert_eq!(
            resolve_save_as_target_dir(&viva_dir, "My Summer Film"),
            viva_dir
        );

        // Collision handling when slug folder already exists
        std::fs::create_dir_all(busy_dir.join("my-summer-film")).unwrap();
        assert_eq!(
            resolve_save_as_target_dir(&busy_dir, "My Summer Film!"),
            busy_dir.join("my-summer-film-2")
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn project_lifecycle_locale_keys_resolve_in_en_and_zh_cn() {
        let keys = [
            "shell.project.rename_tooltip",
            "shell.project.rename_placeholder",
            "shell.project.renamed_commit",
            "shell.project.renamed_banner",
            "shell.project.save_as_folder_prompt",
            "shell.status.project_saved_as",
            "shell.status.project_save_as_failed",
            "shell.shuttle.rate_banner",
        ];
        for key in keys {
            let en = t!(key, locale = "en").into_owned();
            let zh = t!(key, locale = "zh-CN").into_owned();
            assert_ne!(en, key, "missing en translation for {key}");
            assert_ne!(zh, key, "missing zh-CN translation for {key}");
            assert!(!en.trim().is_empty(), "empty en translation for {key}");
            assert!(!zh.trim().is_empty(), "empty zh-CN translation for {key}");
        }
    }
}
