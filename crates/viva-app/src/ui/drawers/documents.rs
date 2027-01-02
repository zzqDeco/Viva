//! Project Documents drawer and full center Markdown editor (`AGENTS.md`, `docs/**/*.md`,
//! `skills/**/*.md`, and root `*.md` files).

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context as _, Result, bail};
use gpui::{
    AppContext as _, Context, Focusable, FontWeight, InteractiveElement, IntoElement, KeyDownEvent,
    MouseButton, ParentElement, SharedString, StatefulInteractiveElement, Styled, Window, div,
    prelude::FluentBuilder as _, px,
};
use gpui_component::input::{Input, InputEvent, InputState, Textarea, TextareaState};
use gpui_kit_assets::IconName;
use rust_i18n::t;

use crate::ui::chat::{ContextChipItem, ContextChipKind};
use crate::ui::components::badge::{Badge, BadgeVariant};
use crate::ui::components::button::{Button, ButtonSize, ButtonVariant, IconButton};
use crate::ui::components::icon::{Icon, IconName as CompIconName, IconSize};
use crate::ui::components::panel_header::PanelHeader;
use crate::ui::components::states::EmptyState;
use crate::ui::drawers::CenterSurface;
use crate::ui::theme::{ActiveVivaTheme, SUBHEADER_HEIGHT_PX, VivaTheme};
use crate::workbench::VivaWorkbench;

/// Unsaved indicator dot diameter in pixels (avoids token-size collision with 2/4/8/12/14/16/20/24).
const UNSAVED_DOT_DIAMETER_PX: f32 = 6.0;

/// Logical grouping for project Markdown documents shown in the Documents drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ProjectDocCategory {
    Design,
    Agents,
    Docs,
    Skills,
}

impl ProjectDocCategory {
    pub fn group_label_key(self) -> &'static str {
        match self {
            Self::Design => "drawers.documents.group_design",
            Self::Agents => "drawers.documents.group_agents",
            Self::Docs => "drawers.documents.group_docs",
            Self::Skills => "drawers.documents.group_skills",
        }
    }

    pub fn icon(self) -> IconName {
        match self {
            Self::Design => IconName::WandSparkles,
            Self::Agents => IconName::FileText,
            Self::Docs => IconName::BookOpen,
            Self::Skills => IconName::Sparkles,
        }
    }
}

/// Discovered project Markdown document metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectDocEntry {
    /// Forward-slash relative path from project root (e.g. `"AGENTS.md"`, `"docs/script.md"`).
    pub rel_path: String,
    /// Filename shown prominently in drawer rows.
    pub display_name: String,
    pub category: ProjectDocCategory,
    pub size_bytes: u64,
}

fn is_markdown_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("md"))
}

fn collect_markdown_recursive(
    project_root: &Path,
    dir: &Path,
    category: ProjectDocCategory,
    seen: &mut HashSet<String>,
    out: &mut Vec<ProjectDocEntry>,
) {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = read_dir
        .filter_map(|e| e.ok().map(|ent| ent.path()))
        .collect();
    entries.sort();

    for path in entries {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            collect_markdown_recursive(project_root, &path, category, seen, out);
        } else if path.is_file() && is_markdown_file(&path) {
            let Ok(rel) = path.strip_prefix(project_root) else {
                continue;
            };
            let rel_str = rel
                .components()
                .filter_map(|c| match c {
                    Component::Normal(os) => os.to_str(),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("/");
            if rel_str.is_empty() || !seen.insert(rel_str.clone()) {
                continue;
            }
            let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            out.push(ProjectDocEntry {
                rel_path: rel_str,
                display_name: name.to_string(),
                category,
                size_bytes,
            });
        }
    }
}

/// Scans `project_root` for project Markdown documents:
/// - `DESIGN.md` at project root (`ProjectDocCategory::Design`)
/// - `AGENTS.md` at project root (`ProjectDocCategory::Agents`)
/// - Top-level `*.md` files (`ProjectDocCategory::Docs`)
/// - `docs/**/*.md` (`ProjectDocCategory::Docs`)
/// - `skills/**/*.md` (`ProjectDocCategory::Skills`)
pub fn scan_project_documents(project_root: &Path) -> Vec<ProjectDocEntry> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    // 0. Root DESIGN.md (living editing blueprint)
    let design_path = project_root.join(viva_timeline::DESIGN_DOC_FILENAME);
    if design_path.is_file() {
        let size_bytes = std::fs::metadata(&design_path)
            .map(|m| m.len())
            .unwrap_or(0);
        seen.insert(viva_timeline::DESIGN_DOC_FILENAME.to_string());
        out.push(ProjectDocEntry {
            rel_path: viva_timeline::DESIGN_DOC_FILENAME.to_string(),
            display_name: viva_timeline::DESIGN_DOC_FILENAME.to_string(),
            category: ProjectDocCategory::Design,
            size_bytes,
        });
    }

    // 1. Root AGENTS.md
    let agents_path = project_root.join("AGENTS.md");
    if agents_path.is_file() {
        let size_bytes = std::fs::metadata(&agents_path)
            .map(|m| m.len())
            .unwrap_or(0);
        seen.insert("AGENTS.md".to_string());
        out.push(ProjectDocEntry {
            rel_path: "AGENTS.md".to_string(),
            display_name: "AGENTS.md".to_string(),
            category: ProjectDocCategory::Agents,
            size_bytes,
        });
    }

    // 2. Other top-level *.md files (e.g., README.md, script.md)
    if let Ok(read_dir) = std::fs::read_dir(project_root) {
        let mut root_mds: Vec<PathBuf> = read_dir
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .filter(|p| p.is_file() && is_markdown_file(p))
            .collect();
        root_mds.sort();
        for path in root_mds {
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') || !seen.insert(name.to_string()) {
                continue;
            }
            let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            out.push(ProjectDocEntry {
                rel_path: name.to_string(),
                display_name: name.to_string(),
                category: ProjectDocCategory::Docs,
                size_bytes,
            });
        }
    }

    // 3. docs/**/*.md
    let docs_dir = project_root.join("docs");
    if docs_dir.is_dir() {
        collect_markdown_recursive(
            project_root,
            &docs_dir,
            ProjectDocCategory::Docs,
            &mut seen,
            &mut out,
        );
    }

    // 4. skills/**/*.md
    let skills_dir = project_root.join("skills");
    if skills_dir.is_dir() {
        collect_markdown_recursive(
            project_root,
            &skills_dir,
            ProjectDocCategory::Skills,
            &mut seen,
            &mut out,
        );
    }

    out.sort_by(|a, b| {
        a.category
            .cmp(&b.category)
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });
    out
}

/// Validates and normalizes a user-supplied relative Markdown path inside the project workspace.
pub fn normalize_doc_rel_path(raw: &str) -> Result<String> {
    let trimmed = raw.trim().replace('\\', "/");
    let stripped = trimmed.trim_start_matches("./").trim_start_matches('/');
    if stripped.is_empty() {
        bail!("Document path cannot be empty");
    }

    let mut segments: Vec<String> = Vec::new();
    for seg in stripped.split('/') {
        let s = seg.trim();
        if s.is_empty() || s == "." {
            continue;
        }
        if s == ".." || s.starts_with('.') {
            bail!("Invalid path segment '{s}'");
        }
        segments.push(s.to_string());
    }
    if segments.is_empty() {
        bail!("Document path cannot be empty");
    }

    // Put bare custom filenames (other than DESIGN.md / AGENTS.md / README.md) under `docs/`.
    if segments.len() == 1 {
        let single = segments[0].as_str();
        if single.eq_ignore_ascii_case("DESIGN.md") || single.eq_ignore_ascii_case("DESIGN") {
            return Ok(viva_timeline::DESIGN_DOC_FILENAME.to_string());
        }
        if single.eq_ignore_ascii_case("AGENTS.md") || single.eq_ignore_ascii_case("AGENTS") {
            return Ok(viva_timeline::AGENTS_DOC_FILENAME.to_string());
        }
        let is_root_special =
            single.eq_ignore_ascii_case("README.md") || single.eq_ignore_ascii_case("README");
        if !is_root_special {
            segments.insert(0, "docs".to_string());
        }
    }

    if let Some(last) = segments.last_mut()
        && !last.to_ascii_lowercase().ends_with(".md")
    {
        last.push_str(".md");
    }

    Ok(segments.join("/"))
}

fn starter_markdown_for_path(rel_path: &str) -> String {
    match rel_path {
        "DESIGN.md" => {
            viva_timeline::default_design_doc_markdown_for_locale("Viva", &rust_i18n::locale())
        }
        "AGENTS.md" => "# Project Rules (AGENTS.md)\n\n\
- Aspect ratio & pacing guidelines for this edit.\n\
- Brand colors, caption typography, and music loudness target (-14 LUFS).\n\
- Preferred transition style and forbidden cuts.\n"
            .to_string(),
        "docs/script.md" => "# Video Script\n\n\
## Hook (0:00 - 0:05)\n\n\
## Main Story\n\n\
## Call to Action\n"
            .to_string(),
        "skills/editing-style.md" => "# Editing Style Skill\n\n\
## Cuts & Rhythm\n\
- Tighten silent pauses longer than 0.4s.\n\
- Match B-roll cuts to beat markers when music is present.\n\n\
## Visual Grade\n\
- Keep skin tones neutral and exposure consistent across shots.\n"
            .to_string(),
        _ => {
            let stem = Path::new(rel_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Document");
            format!("# {stem}\n\n")
        }
    }
}

/// Creates a new project Markdown document at `raw_rel_path` without ever overwriting an
/// existing file. Returns `(normalized_rel_path, created_new)`.
pub fn create_project_document(
    project_root: &Path,
    raw_rel_path: &str,
    starter_override: Option<&str>,
) -> Result<(String, bool)> {
    let rel_path = normalize_doc_rel_path(raw_rel_path)?;
    let target = project_root.join(&rel_path);
    if target.exists() {
        return Ok((rel_path, false));
    }
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create parent directory {}", parent.display()))?;
    }
    let content = starter_override
        .map(str::to_string)
        .unwrap_or_else(|| starter_markdown_for_path(&rel_path));
    save_project_document(project_root, &rel_path, &content)?;
    Ok((rel_path, true))
}

/// Atomically writes UTF-8 Markdown `content` to `<project_root>/<rel_path>`.
pub fn save_project_document(project_root: &Path, rel_path: &str, content: &str) -> Result<()> {
    let normalized = rel_path.replace('\\', "/");
    if normalized.is_empty()
        || normalized.starts_with('/')
        || normalized.split('/').any(|seg| seg == "..")
    {
        bail!("Unsafe relative document path: '{rel_path}'");
    }
    let target = project_root.join(&normalized);
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("doc.md");
    let tmp = target.with_file_name(format!(".{file_name}.viva-tmp"));
    std::fs::write(&tmp, content.as_bytes())
        .with_context(|| format!("Failed to write temporary file {}", tmp.display()))?;
    std::fs::rename(&tmp, &target)
        .with_context(|| format!("Failed to atomically save {}", target.display()))?;
    Ok(())
}

fn doc_count_label(count: usize) -> String {
    if count == 1 {
        t!("drawers.documents.count.one", count = count).into_owned()
    } else {
        t!("drawers.documents.count.other", count = count).into_owned()
    }
}

fn lucide_icon(name: IconName, size: IconSize, color: gpui::Hsla) -> Icon {
    Icon::new(name).size(size).color(color)
}

impl VivaWorkbench {
    pub(crate) fn refresh_project_documents(&mut self) {
        self.drawers_ui.doc_files = scan_project_documents(&self.workspace.root);
        self.drawers_ui.doc_files_project_root = Some(self.workspace.root.clone());
    }

    fn ensure_project_documents_loaded(&mut self) {
        if self.drawers_ui.doc_files_project_root.as_deref() != Some(self.workspace.root.as_path())
        {
            self.refresh_project_documents();
            self.drawers_ui.doc_editor_loaded_path = None;
            self.drawers_ui.doc_editor_dirty = false;
            self.drawers_ui.doc_editor_status = None;
            self.drawers_ui.doc_editor_pending_reload_text = None;
            self.drawers_ui.doc_editor_disk_conflict = false;
        }
    }

    fn ensure_doc_create_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::Entity<InputState> {
        if let Some(existing) = self.drawers_ui.doc_create_input.clone() {
            return existing;
        }
        let placeholder = t!("drawers.documents.create_placeholder").into_owned();
        let input = cx.new(|cx| InputState::new(window, cx).placeholder(placeholder));
        let focus_handle = input.read(cx).focus_handle(cx);
        let sub = cx.subscribe_in(
            &input,
            window,
            |this, state, ev: &InputEvent, window, cx| {
                if matches!(ev, InputEvent::PressEnter { .. }) {
                    let raw = state.read(cx).value().to_string();
                    if !raw.trim().is_empty() {
                        this.create_and_open_project_doc(&raw, window, cx);
                        state.update(cx, |s, cx| s.set_value(String::new(), window, cx));
                    }
                }
            },
        );
        self.drawers_ui.doc_create_input = Some(input.clone());
        self.drawers_ui.doc_create_sub = Some(sub);
        self.drawers_ui.doc_create_focus = Some(focus_handle);
        input
    }

    fn ensure_doc_editor_state(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> gpui::Entity<TextareaState> {
        if let Some(existing) = self.drawers_ui.doc_editor_state.clone() {
            return existing;
        }
        let placeholder = t!("drawers.documents.editor_placeholder").into_owned();
        let state = cx.new(|cx| {
            TextareaState::new(window, cx)
                .soft_wrap(true)
                .placeholder(placeholder)
        });
        let focus_handle = state.read(cx).focus_handle(cx);
        let sub = cx.subscribe(&state, |this, st, ev: &InputEvent, cx| {
            if matches!(ev, InputEvent::Change) {
                let current = st.read(cx).value();
                let is_dirty = current.as_ref() != this.drawers_ui.doc_editor_saved_snapshot;
                if this.drawers_ui.doc_editor_dirty != is_dirty {
                    this.drawers_ui.doc_editor_dirty = is_dirty;
                }
                if is_dirty {
                    this.drawers_ui.doc_editor_status = None;
                }
                cx.notify();
            }
        });
        self.drawers_ui.doc_editor_state = Some(state.clone());
        self.drawers_ui.doc_editor_sub = Some(sub);
        self.drawers_ui.doc_editor_focus = Some(focus_handle);
        state
    }

    fn load_doc_into_editor(
        &mut self,
        rel_path: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let state = self.ensure_doc_editor_state(window, cx);
        let full_path = self.workspace.root.join(rel_path);
        let text = match std::fs::read_to_string(&full_path) {
            Ok(s) => s,
            Err(err) => {
                self.drawers_ui.doc_editor_status = Some(
                    t!(
                        "drawers.documents.read_failed",
                        path = rel_path,
                        error = err
                    )
                    .into_owned(),
                );
                String::new()
            }
        };
        self.drawers_ui.doc_editor_saved_snapshot = text.clone();
        self.drawers_ui.doc_editor_loaded_path = Some(rel_path.to_string());
        self.drawers_ui.doc_editor_dirty = false;
        self.drawers_ui.doc_editor_status = None;
        self.drawers_ui.doc_editor_pending_reload_text = None;
        self.drawers_ui.doc_editor_disk_conflict = false;
        state.update(cx, |s, cx| {
            s.set_value(text, window, cx);
        });
    }

    pub(crate) fn open_project_document(
        &mut self,
        rel_path: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.drawers_ui.active_center_surface = CenterSurface::DocumentEditor {
            rel_path: rel_path.to_string(),
        };
        self.load_doc_into_editor(rel_path, window, cx);
        self.persist_project_workbench_state(cx);
        cx.notify();
    }

    /// Ensures `<project_root>/DESIGN.md` exists, opens the Documents drawer, and displays
    /// `DESIGN.md` in the center Markdown editor for manual editing or AI sync inspection.
    pub(crate) fn open_or_create_design_blueprint(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let locale = rust_i18n::locale();
        match viva_timeline::ensure_design_doc_exists(
            &self.workspace.root,
            &self.doc.title,
            &locale,
        ) {
            Ok((_, created_new)) => {
                self.refresh_project_documents();
                self.open_drawer(crate::workbench::LeftTab::Documents);
                self.status_banner = if created_new {
                    t!(
                        "drawers.documents.created_banner",
                        path = viva_timeline::DESIGN_DOC_FILENAME
                    )
                    .into_owned()
                } else {
                    t!(
                        "drawers.documents.opened_existing_banner",
                        path = viva_timeline::DESIGN_DOC_FILENAME
                    )
                    .into_owned()
                };
                self.open_project_document(viva_timeline::DESIGN_DOC_FILENAME, window, cx);
            }
            Err(err) => {
                self.status_banner =
                    t!("drawers.documents.create_failed", error = err).into_owned();
                cx.notify();
            }
        }
    }

    /// Refreshes the project documents list from disk and hot-reloads the currently open Markdown
    /// editor when an AI assistant or external tool updates the file on disk (preserving unsaved
    /// user edits behind a conflict badge if `doc_editor_dirty == true`).
    pub(crate) fn sync_project_documents_from_disk(&mut self, cx: &mut Context<Self>) {
        self.refresh_project_documents();
        let Some(loaded_rel) = self.drawers_ui.doc_editor_loaded_path.clone() else {
            cx.notify();
            return;
        };
        let Ok(disk_text) = std::fs::read_to_string(self.workspace.root.join(&loaded_rel)) else {
            cx.notify();
            return;
        };
        if disk_text == self.drawers_ui.doc_editor_saved_snapshot {
            cx.notify();
            return;
        }
        if !self.drawers_ui.doc_editor_dirty {
            self.drawers_ui.doc_editor_saved_snapshot = disk_text.clone();
            self.drawers_ui.doc_editor_pending_reload_text = Some(disk_text);
            self.drawers_ui.doc_editor_disk_conflict = false;
            self.drawers_ui.doc_editor_status =
                Some(t!("drawers.documents.synced_from_ai").into_owned());
        } else {
            self.drawers_ui.doc_editor_disk_conflict = true;
        }
        cx.notify();
    }

    fn create_and_open_project_doc(
        &mut self,
        raw_rel_path: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match create_project_document(&self.workspace.root, raw_rel_path, None) {
            Ok((rel_path, created_new)) => {
                self.refresh_project_documents();
                self.drawers_ui.doc_create_open = false;
                self.status_banner = if created_new {
                    t!("drawers.documents.created_banner", path = rel_path.as_str()).into_owned()
                } else {
                    t!(
                        "drawers.documents.opened_existing_banner",
                        path = rel_path.as_str()
                    )
                    .into_owned()
                };
                self.open_project_document(&rel_path, window, cx);
            }
            Err(err) => {
                self.status_banner =
                    t!("drawers.documents.create_failed", error = err).into_owned();
                cx.notify();
            }
        }
    }

    pub(crate) fn save_active_project_document(&mut self, rel_path: &str, cx: &mut Context<Self>) {
        let Some(ref editor_state) = self.drawers_ui.doc_editor_state else {
            return;
        };
        let content = editor_state.read(cx).value().to_string();
        match save_project_document(&self.workspace.root, rel_path, &content) {
            Ok(()) => {
                self.drawers_ui.doc_editor_saved_snapshot = content;
                self.drawers_ui.doc_editor_dirty = false;
                self.drawers_ui.doc_editor_pending_reload_text = None;
                self.drawers_ui.doc_editor_disk_conflict = false;
                self.drawers_ui.doc_editor_status =
                    Some(t!("drawers.documents.saved").into_owned());
                self.status_banner =
                    t!("drawers.documents.saved_banner", path = rel_path).into_owned();
                self.refresh_project_documents();
            }
            Err(err) => {
                let msg = t!(
                    "drawers.documents.save_failed",
                    path = rel_path,
                    error = err
                )
                .into_owned();
                self.drawers_ui.doc_editor_status = Some(msg.clone());
                self.status_banner = msg;
            }
        }
        cx.notify();
    }

    pub(crate) fn attach_document_to_chat(
        &mut self,
        rel_path: &str,
        display_name: &str,
        cx: &mut Context<Self>,
    ) {
        self.chat_ui.attach_chip(ContextChipItem {
            id: format!("doc:{rel_path}"),
            kind: ContextChipKind::Document,
            label: format!("@{display_name}"),
            reference: format!("@doc:{rel_path}"),
            auto_attached: false,
        });
        self.status_banner = t!("drawers.documents.attached_status", path = rel_path).into_owned();
        cx.notify();
    }

    fn render_doc_row(
        entry: &ProjectDocEntry,
        is_active: bool,
        is_dirty: bool,
        theme: &VivaTheme,
        cx: &mut Context<Self>,
    ) -> gpui::AnyElement {
        let rel_open = entry.rel_path.clone();
        let rel_attach = entry.rel_path.clone();
        let name_attach = entry.display_name.clone();
        let icon = entry.category.icon();

        div()
            .id(SharedString::from(format!(
                "drawer-doc-row-{}",
                entry.rel_path
            )))
            .w_full()
            .flex_shrink_0()
            .flex()
            .items_center()
            .gap(theme.spacing.sm)
            .px(theme.spacing.sm)
            .py(theme.spacing.sm)
            .rounded(theme.radii.md)
            .bg(if is_active {
                theme.colors.bg.selected
            } else {
                theme.colors.bg.elevated
            })
            .border_1()
            .border_color(if is_active {
                theme.colors.border.focus
            } else {
                theme.colors.border.subtle
            })
            .hover(|s| {
                s.bg(if is_active {
                    theme.colors.bg.selected
                } else {
                    theme.colors.bg.hover
                })
                .border_color(theme.colors.border.strong)
            })
            .cursor_pointer()
            .on_click(cx.listener(move |this, _, window, cx| {
                this.open_project_document(&rel_open, window, cx);
            }))
            .child(lucide_icon(
                icon,
                IconSize::Md,
                if is_active {
                    theme.colors.accent_text
                } else {
                    theme.colors.text.secondary
                },
            ))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .child(
                                div()
                                    .min_w_0()
                                    .truncate()
                                    .text_size(theme.typography.label)
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.colors.text.primary)
                                    .child(SharedString::from(entry.display_name.clone())),
                            )
                            .when(entry.category == ProjectDocCategory::Design, |el| {
                                el.child(
                                    Badge::new(
                                        t!("drawers.documents.ai_synced_badge").into_owned(),
                                    )
                                    .variant(BadgeVariant::Accent),
                                )
                            })
                            .when(is_dirty, |el| {
                                el.child(
                                    div()
                                        .flex_shrink_0()
                                        .w(px(UNSAVED_DOT_DIAMETER_PX))
                                        .h(px(UNSAVED_DOT_DIAMETER_PX))
                                        .rounded(theme.radii.full)
                                        .bg(theme.colors.warning),
                                )
                            }),
                    )
                    .child(
                        div()
                            .min_w_0()
                            .truncate()
                            .font_family("Menlo")
                            .text_size(theme.typography.caption)
                            .text_color(theme.colors.text.tertiary)
                            .child(SharedString::from(entry.rel_path.clone())),
                    ),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(
                        IconButton::new(
                            SharedString::from(format!("drawer-doc-attach-{}", entry.rel_path)),
                            CompIconName::AtSign,
                        )
                        .size(ButtonSize::Sm)
                        .icon_size(IconSize::Sm)
                        .variant(ButtonVariant::Ghost)
                        .tooltip(t!("drawers.documents.attach_to_chat").into_owned())
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.attach_document_to_chat(&rel_attach, &name_attach, cx);
                        })),
                    ),
            )
            .into_any_element()
    }

    /// Renders the left-rail Documents drawer (`AGENTS.md`, `docs/**/*.md`, `skills/**/*.md`).
    pub(crate) fn render_documents_drawer(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        self.ensure_project_documents_loaded();
        let theme = cx.viva_theme().clone();
        let docs = self.drawers_ui.doc_files.clone();
        let doc_count = docs.len();
        let create_open = self.drawers_ui.doc_create_open;
        let scroll_handle = self.drawers_ui.doc_scroll_handle.clone();
        let active_doc_path = match &self.drawers_ui.active_center_surface {
            CenterSurface::DocumentEditor { rel_path } => Some(rel_path.clone()),
            _ => None,
        };
        let dirty_doc_path = if self.drawers_ui.doc_editor_dirty {
            self.drawers_ui.doc_editor_loaded_path.clone()
        } else {
            None
        };

        let header = PanelHeader::new(t!("drawers.documents.title").into_owned())
            .subtitle(doc_count_label(doc_count))
            .action(
                IconButton::new("drawer-docs-refresh", CompIconName::RefreshCw)
                    .size(ButtonSize::Sm)
                    .icon_size(IconSize::Sm)
                    .variant(ButtonVariant::Ghost)
                    .tooltip(t!("drawers.documents.refresh_tooltip").into_owned())
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.refresh_project_documents();
                        cx.notify();
                    })),
            )
            .action(
                Button::new("drawer-docs-new")
                    .label(t!("drawers.documents.new_doc").into_owned())
                    .icon(CompIconName::Plus)
                    .variant(if create_open {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    })
                    .size(ButtonSize::Sm)
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.drawers_ui.doc_create_open = !this.drawers_ui.doc_create_open;
                        cx.notify();
                    })),
            );

        let create_panel = if create_open {
            let input_entity = self.ensure_doc_create_input(window, cx);
            let input_for_submit = input_entity.clone();
            Some(
                div()
                    .flex_shrink_0()
                    .px(theme.spacing.lg)
                    .py(theme.spacing.md)
                    .bg(theme.colors.bg.panel)
                    .border_b_1()
                    .border_color(theme.colors.border.subtle)
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.sm)
                    .child(
                        div()
                            .key_context("DocumentCreateInput")
                            .flex()
                            .items_center()
                            .gap(theme.spacing.xs)
                            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                cx.stop_propagation();
                            })
                            .on_key_down(|ev: &KeyDownEvent, _, cx| {
                                let ks = &ev.keystroke;
                                let mods = ks.modifiers;
                                if !(mods.platform && matches!(ks.key.as_str(), "k" | "q"))
                                    && (ks.key_char.is_none() || mods.platform || mods.control)
                                {
                                    // Keep printable characters propagating so macOS NSTextInputClient / GPUI IME
                                    // delivers them to the focused `Input`; `handle_stage_key_down` is still
                                    // shielded by `is_any_text_input_focused`.
                                    cx.stop_propagation();
                                }
                            })
                            .child(div().flex_1().min_w_0().child(Input::new(&input_entity)))
                            .child(
                                Button::new("drawer-docs-create-confirm")
                                    .label(t!("drawers.documents.create_confirm").into_owned())
                                    .variant(ButtonVariant::Primary)
                                    .size(ButtonSize::Sm)
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        let raw = input_for_submit.read(cx).value().to_string();
                                        if !raw.trim().is_empty() {
                                            this.create_and_open_project_doc(&raw, window, cx);
                                            input_for_submit.update(cx, |s, cx| {
                                                s.set_value(String::new(), window, cx);
                                            });
                                        }
                                    })),
                            )
                            .child(
                                IconButton::new("drawer-docs-create-cancel", CompIconName::X)
                                    .size(ButtonSize::Sm)
                                    .icon_size(IconSize::Sm)
                                    .variant(ButtonVariant::Ghost)
                                    .tooltip(t!("drawers.documents.create_cancel").into_owned())
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.drawers_ui.doc_create_open = false;
                                        cx.notify();
                                    })),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(theme.spacing.xs)
                            .child(
                                div()
                                    .text_size(theme.typography.caption)
                                    .text_color(theme.colors.text.tertiary)
                                    .child(t!("drawers.documents.quick_templates").into_owned()),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .gap(theme.spacing.xs)
                                    .child(
                                        Button::new("drawer-docs-tpl-design")
                                            .label(t!("drawers.documents.tpl_design").into_owned())
                                            .icon(CompIconName::WandSparkles)
                                            .variant(ButtonVariant::Secondary)
                                            .size(ButtonSize::Sm)
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.open_or_create_design_blueprint(window, cx);
                                            })),
                                    )
                                    .child(
                                        Button::new("drawer-docs-tpl-agents")
                                            .label(t!("drawers.documents.tpl_agents").into_owned())
                                            .icon(CompIconName::FileText)
                                            .variant(ButtonVariant::Secondary)
                                            .size(ButtonSize::Sm)
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.create_and_open_project_doc(
                                                    "AGENTS.md",
                                                    window,
                                                    cx,
                                                );
                                            })),
                                    )
                                    .child(
                                        Button::new("drawer-docs-tpl-script")
                                            .label(t!("drawers.documents.tpl_script").into_owned())
                                            .icon(CompIconName::BookOpen)
                                            .variant(ButtonVariant::Secondary)
                                            .size(ButtonSize::Sm)
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.create_and_open_project_doc(
                                                    "docs/script.md",
                                                    window,
                                                    cx,
                                                );
                                            })),
                                    )
                                    .child(
                                        Button::new("drawer-docs-tpl-skill")
                                            .label(t!("drawers.documents.tpl_skill").into_owned())
                                            .icon(CompIconName::Sparkles)
                                            .variant(ButtonVariant::Secondary)
                                            .size(ButtonSize::Sm)
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.create_and_open_project_doc(
                                                    "skills/editing-style.md",
                                                    window,
                                                    cx,
                                                );
                                            })),
                                    ),
                            ),
                    ),
            )
        } else {
            None
        };

        let body: gpui::AnyElement = if docs.is_empty() {
            EmptyState::new(t!("drawers.documents.empty_title").into_owned())
                .icon(CompIconName::FileText)
                .description(t!("drawers.documents.empty_description").into_owned())
                .compact(true)
                .action(
                    Button::new("drawer-docs-empty-design")
                        .label(t!("drawers.documents.tpl_design").into_owned())
                        .icon(CompIconName::WandSparkles)
                        .variant(ButtonVariant::Primary)
                        .size(ButtonSize::Sm)
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.open_or_create_design_blueprint(window, cx);
                        })),
                )
                .action(
                    Button::new("drawer-docs-empty-agents")
                        .label(t!("drawers.documents.tpl_agents").into_owned())
                        .icon(CompIconName::FileText)
                        .variant(ButtonVariant::Secondary)
                        .size(ButtonSize::Sm)
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.create_and_open_project_doc("AGENTS.md", window, cx);
                        })),
                )
                .action(
                    Button::new("drawer-docs-empty-script")
                        .label(t!("drawers.documents.tpl_script").into_owned())
                        .icon(CompIconName::BookOpen)
                        .variant(ButtonVariant::Secondary)
                        .size(ButtonSize::Sm)
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.create_and_open_project_doc("docs/script.md", window, cx);
                        })),
                )
                .into_any_element()
        } else {
            let mut scroll = div()
                .id("drawer-docs-scroll")
                .flex_1()
                .min_h_0()
                .w_full()
                .overflow_y_scroll()
                .track_scroll(&scroll_handle)
                .px(theme.spacing.lg)
                .py(theme.spacing.md)
                .flex()
                .flex_col()
                .gap(theme.spacing.md);

            for cat in [
                ProjectDocCategory::Design,
                ProjectDocCategory::Agents,
                ProjectDocCategory::Docs,
                ProjectDocCategory::Skills,
            ] {
                let items: Vec<&ProjectDocEntry> =
                    docs.iter().filter(|d| d.category == cat).collect();
                if items.is_empty() {
                    continue;
                }
                let mut group = div()
                    .w_full()
                    .flex_shrink_0()
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.xs)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .px(theme.spacing.xs)
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(theme.spacing.xs)
                                    .child(lucide_icon(
                                        cat.icon(),
                                        IconSize::Sm,
                                        theme.colors.text.tertiary,
                                    ))
                                    .child(
                                        div()
                                            .text_size(theme.typography.caption)
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.colors.text.secondary)
                                            .child(t!(cat.group_label_key()).into_owned()),
                                    ),
                            )
                            .child(
                                Badge::new(SharedString::from(items.len().to_string()))
                                    .variant(BadgeVariant::Neutral),
                            ),
                    );
                for entry in items {
                    let is_active = active_doc_path.as_deref() == Some(entry.rel_path.as_str());
                    let is_dirty = dirty_doc_path.as_deref() == Some(entry.rel_path.as_str());
                    group =
                        group.child(Self::render_doc_row(entry, is_active, is_dirty, &theme, cx));
                }
                scroll = scroll.child(group);
            }

            scroll.into_any_element()
        };

        div()
            .id("drawer-documents-root")
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.colors.bg.sidebar)
            .child(header)
            .when_some(create_panel, |el, panel| el.child(panel))
            .child(body)
    }

    /// Renders the full-height center Markdown Document Editor surface for `rel_path`.
    #[allow(dead_code)]
    pub(crate) fn render_document_editor_surface(
        &mut self,
        rel_path: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let editor_state = self.ensure_doc_editor_state(window, cx);
        if self.drawers_ui.doc_editor_loaded_path.as_deref() != Some(rel_path) {
            self.load_doc_into_editor(rel_path, window, cx);
        } else if let Some(reloaded) = self.drawers_ui.doc_editor_pending_reload_text.take() {
            editor_state.update(cx, |s, cx| {
                s.set_value(reloaded, window, cx);
            });
        }

        let theme = cx.viva_theme().clone();
        let is_dirty = self.drawers_ui.doc_editor_dirty;
        let has_disk_conflict = self.drawers_ui.doc_editor_disk_conflict;
        let is_design_blueprint = rel_path == viva_timeline::DESIGN_DOC_FILENAME;
        let status_label = self.drawers_ui.doc_editor_status.clone();
        let display_name = Path::new(rel_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(rel_path)
            .to_string();
        let rel_for_attach = rel_path.to_string();
        let name_for_attach = display_name;
        let rel_for_save = rel_path.to_string();
        let rel_for_reload = rel_path.to_string();
        let rel_for_key = rel_path.to_string();

        let header_bar = div()
            .id("doc-editor-header")
            .h(px(SUBHEADER_HEIGHT_PX))
            .flex_shrink_0()
            .w_full()
            .px(theme.spacing.lg)
            .bg(theme.colors.bg.panel)
            .border_b_1()
            .border_color(theme.colors.border.subtle)
            .flex()
            .items_center()
            .justify_between()
            .gap(theme.spacing.sm)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.sm)
                    .child(
                        Button::new("doc-editor-back")
                            .label(t!("drawers.documents.back_to_composition").into_owned())
                            .icon(CompIconName::ArrowLeft)
                            .variant(ButtonVariant::Ghost)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.drawers_ui.active_center_surface = CenterSurface::Composition;
                                this.persist_project_workbench_state(cx);
                                cx.notify();
                            })),
                    )
                    .child(lucide_icon(
                        IconName::FileText,
                        IconSize::Sm,
                        theme.colors.accent_text,
                    ))
                    .child(
                        div()
                            .min_w_0()
                            .truncate()
                            .font_family("Menlo")
                            .text_size(theme.typography.label)
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.colors.text.primary)
                            .child(SharedString::from(rel_path.to_string())),
                    )
                    .when(is_design_blueprint, |row| {
                        row.child(
                            Badge::new(t!("drawers.documents.ai_synced_detail").into_owned())
                                .variant(BadgeVariant::Accent),
                        )
                    })
                    .when(has_disk_conflict, |row| {
                        row.child(
                            Badge::new(t!("drawers.documents.disk_updated_badge").into_owned())
                                .variant(BadgeVariant::Warning),
                        )
                    })
                    .when(is_dirty, |row| {
                        row.child(
                            div()
                                .flex_shrink_0()
                                .flex()
                                .items_center()
                                .gap(theme.spacing.xs)
                                .child(
                                    div()
                                        .w(px(UNSAVED_DOT_DIAMETER_PX))
                                        .h(px(UNSAVED_DOT_DIAMETER_PX))
                                        .rounded(theme.radii.full)
                                        .bg(theme.colors.warning),
                                )
                                .child(
                                    Badge::new(t!("drawers.documents.unsaved").into_owned())
                                        .variant(BadgeVariant::Warning),
                                ),
                        )
                    })
                    .when(!is_dirty, |row| {
                        row.when_some(status_label, |r, status| {
                            r.child(Badge::new(status).variant(BadgeVariant::Success))
                        })
                    }),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .gap(theme.spacing.xs)
                    .when(has_disk_conflict, |row| {
                        row.child(
                            Button::new("doc-editor-reload-disk")
                                .label(t!("drawers.documents.reload_from_disk").into_owned())
                                .icon(CompIconName::RefreshCw)
                                .variant(ButtonVariant::Secondary)
                                .size(ButtonSize::Sm)
                                .on_click(cx.listener(move |this, _, window, cx| {
                                    this.load_doc_into_editor(&rel_for_reload, window, cx);
                                    cx.notify();
                                })),
                        )
                    })
                    .child(
                        Button::new("doc-editor-attach")
                            .label(t!("drawers.documents.attach_to_chat").into_owned())
                            .icon(CompIconName::AtSign)
                            .variant(ButtonVariant::Secondary)
                            .size(ButtonSize::Sm)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.attach_document_to_chat(&rel_for_attach, &name_for_attach, cx);
                            })),
                    )
                    .child(
                        Button::new("doc-editor-save")
                            .label(t!("drawers.documents.save").into_owned())
                            .icon(CompIconName::Save)
                            .variant(ButtonVariant::Primary)
                            .size(ButtonSize::Sm)
                            .disabled(!is_dirty)
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.save_active_project_document(&rel_for_save, cx);
                            })),
                    ),
            );

        let editor_body = div()
            .id("doc-editor-textarea-wrap")
            .key_context("DocumentEditor")
            .flex_1()
            .min_h_0()
            .w_full()
            .p(theme.spacing.md)
            .bg(theme.colors.bg.canvas)
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, _, cx| {
                let ks = &ev.keystroke;
                let mods = ks.modifiers;
                if mods.platform && ks.key.as_str() == "s" {
                    this.save_active_project_document(&rel_for_key, cx);
                    cx.stop_propagation();
                } else if !(mods.platform && matches!(ks.key.as_str(), "k" | "q"))
                    && (ks.key_char.is_none() || mods.platform || mods.control || mods.alt)
                {
                    // Keep printable characters propagating so macOS NSTextInputClient / GPUI IME
                    // delivers them to the focused `Textarea`; `handle_stage_key_down` is still
                    // shielded by `is_any_text_input_focused`.
                    cx.stop_propagation();
                }
            }))
            .child(
                div()
                    .size_full()
                    .rounded(theme.radii.md)
                    .bg(theme.colors.bg.elevated)
                    .border_1()
                    .border_color(theme.colors.border.subtle)
                    .p(theme.spacing.md)
                    .child(
                        Textarea::new(&editor_state)
                            .h(gpui::relative(1.0))
                            .w_full()
                            .appearance(false)
                            .bordered(false),
                    ),
            );

        div()
            .id("center-document-editor-surface")
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .bg(theme.colors.bg.canvas)
            .child(header_bar)
            .child(editor_body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_project_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir =
            std::env::temp_dir().join(format!("viva-docs-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn scan_project_documents_discovers_agents_docs_skills_and_root_md() {
        let root = make_temp_project_dir("scan");
        std::fs::write(root.join("AGENTS.md"), "# Rules").unwrap();
        std::fs::write(root.join("README.md"), "# Readme").unwrap();
        std::fs::write(root.join("notes.txt"), "ignored").unwrap();
        std::fs::create_dir_all(root.join("docs/sub")).unwrap();
        std::fs::write(root.join("docs/script.md"), "# Script").unwrap();
        std::fs::write(root.join("docs/sub/shotlist.md"), "# Shots").unwrap();
        std::fs::create_dir_all(root.join("skills")).unwrap();
        std::fs::write(root.join("skills/editing-style.md"), "# Style").unwrap();
        std::fs::create_dir_all(root.join(".viva")).unwrap();
        std::fs::write(root.join(".viva/hidden.md"), "hidden").unwrap();

        let found = scan_project_documents(&root);
        let paths: Vec<(&str, ProjectDocCategory)> = found
            .iter()
            .map(|d| (d.rel_path.as_str(), d.category))
            .collect();

        assert_eq!(
            paths,
            vec![
                ("AGENTS.md", ProjectDocCategory::Agents),
                ("README.md", ProjectDocCategory::Docs),
                ("docs/script.md", ProjectDocCategory::Docs),
                ("docs/sub/shotlist.md", ProjectDocCategory::Docs),
                ("skills/editing-style.md", ProjectDocCategory::Skills),
            ]
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn create_and_save_project_document_never_overwrites_existing() {
        let root = make_temp_project_dir("create-save");

        let (rel1, created1) = create_project_document(&root, "script", None).unwrap();
        assert_eq!(rel1, "docs/script.md");
        assert!(created1);
        assert!(root.join("docs/script.md").is_file());

        save_project_document(&root, &rel1, "# Custom Script\nHello Viva").unwrap();

        let (rel2, created2) = create_project_document(&root, "docs/script.md", None).unwrap();
        assert_eq!(rel2, "docs/script.md");
        assert!(!created2);
        assert_eq!(
            std::fs::read_to_string(root.join("docs/script.md")).unwrap(),
            "# Custom Script\nHello Viva"
        );

        assert!(create_project_document(&root, "../escape.md", None).is_err());
        assert!(save_project_document(&root, "../escape.md", "bad").is_err());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn scan_project_documents_places_design_blueprint_first_and_normalizes_root_design_md() {
        let root = make_temp_project_dir("design-first");
        assert_eq!(normalize_doc_rel_path("design").unwrap(), "DESIGN.md");
        assert_eq!(normalize_doc_rel_path("DESIGN.md").unwrap(), "DESIGN.md");
        assert_eq!(normalize_doc_rel_path("agents").unwrap(), "AGENTS.md");

        let (rel, created) = create_project_document(&root, "design", None).unwrap();
        assert_eq!(rel, "DESIGN.md");
        assert!(created);
        std::fs::write(root.join("AGENTS.md"), "# Rules").unwrap();
        std::fs::create_dir_all(root.join("docs")).unwrap();
        std::fs::write(root.join("docs/script.md"), "# Script").unwrap();

        let found = scan_project_documents(&root);
        let pairs: Vec<(&str, ProjectDocCategory)> = found
            .iter()
            .map(|d| (d.rel_path.as_str(), d.category))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("DESIGN.md", ProjectDocCategory::Design),
                ("AGENTS.md", ProjectDocCategory::Agents),
                ("docs/script.md", ProjectDocCategory::Docs),
            ]
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
