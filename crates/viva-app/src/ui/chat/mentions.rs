//! Composer `@` mention and `/` slash command trigger parsing and completion helpers.

use std::path::Path;

/// Kind of autocomplete popup active inside the chat composer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComposerTriggerKind {
    /// `/` slash command (e.g. `/remove-pauses`, `/add-captions`, `/export`).
    Slash,
    /// `@` mention (e.g. `@clip`, `@asset`, `@effect`, `@time`, `@shot-a`).
    Mention,
}

/// Active trigger span detected directly behind the caret in the composer text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveTrigger {
    pub kind: ComposerTriggerKind,
    /// Byte offset of the leading `/` or `@` character.
    pub start_byte: usize,
    /// Byte offset of the caret (exclusive end of the query token).
    pub end_byte: usize,
    /// Substring typed after the trigger symbol (without leading `/` or `@`).
    pub query: String,
}

fn clamp_char_boundary(text: &str, byte_offset: usize) -> usize {
    let mut idx = byte_offset.min(text.len());
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Returns `true` if `ch` is allowed as a preceding boundary before `/` or `@`.
fn is_trigger_boundary(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '(' | '['
                | '{'
                | ','
                | ';'
                | ':'
                | '"'
                | '\''
                | '，'
                | '。'
                | '；'
                | '：'
                | '（'
                | '【'
        )
}

/// Parses an active `/` slash command or `@` mention immediately preceding `cursor_byte`.
///
/// Rules:
/// - Trigger symbol must appear at index 0 or immediately after whitespace / punctuation boundary
///   (so `foo@bar.com` and `https://example.com` do NOT open the popup).
/// - No whitespace may occur between the trigger symbol and `cursor_byte`.
pub fn parse_composer_trigger(text: &str, cursor_byte: usize) -> Option<ActiveTrigger> {
    let end = clamp_char_boundary(text, cursor_byte);
    let prefix = &text[..end];

    let mut last_trigger: Option<(usize, ComposerTriggerKind)> = None;
    for (byte_idx, ch) in prefix.char_indices() {
        if ch.is_whitespace() {
            last_trigger = None;
            continue;
        }
        if ch == '@' || ch == '/' {
            let valid_start = prefix[..byte_idx]
                .chars()
                .next_back()
                .is_none_or(is_trigger_boundary);
            if valid_start {
                let kind = if ch == '/' {
                    ComposerTriggerKind::Slash
                } else {
                    ComposerTriggerKind::Mention
                };
                last_trigger = Some((byte_idx, kind));
            }
        }
    }

    let (start_byte, kind) = last_trigger?;
    let query_start = start_byte + 1;
    let query = prefix[query_start..end].to_string();

    // For slash commands, reject nested paths like "/foo/bar"
    if kind == ComposerTriggerKind::Slash && query.contains('/') {
        return None;
    }

    Some(ActiveTrigger {
        kind,
        start_byte,
        end_byte: end,
        query,
    })
}

/// Replaces `trigger.start_byte..trigger.end_byte` with `insert_text` (adding a trailing space
/// when not already present) and returns `(new_text, new_cursor_byte)`.
pub fn apply_trigger_completion(
    text: &str,
    trigger: &ActiveTrigger,
    insert_text: &str,
) -> (String, usize) {
    let start = clamp_char_boundary(text, trigger.start_byte);
    let end = clamp_char_boundary(text, trigger.end_byte).max(start);

    let after = &text[end..];
    let needs_space = !insert_text.ends_with(' ')
        && !after.starts_with(char::is_whitespace)
        && !insert_text.is_empty();

    let mut out = String::with_capacity(text.len() + insert_text.len() + 2);
    out.push_str(&text[..start]);
    out.push_str(insert_text);
    if needs_space {
        out.push(' ');
    }
    let new_cursor = out.len();
    out.push_str(after);
    (out, new_cursor)
}

/// Lightweight chip attached to the composer prompt context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContextChipKind {
    Clip,
    Asset,
    Effect,
    Time,
    /// Annotated preview canvas region created by Point-to-Fix.
    FrameRegion,
    /// Project Markdown document referenced via `@doc:<rel_path>`.
    Document,
    /// Quoted snippet from an earlier chat message or text selection.
    Quote,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextChipItem {
    pub id: String,
    pub kind: ContextChipKind,
    pub label: String,
    /// Structured reference appended to the outgoing agent prompt.
    pub reference: String,
    /// True when automatically attached from the current canvas selection.
    pub auto_attached: bool,
}

/// Formats a Point-to-Fix annotated canvas region into a deterministic structured reference
/// attached to the outgoing agent prompt context.
pub fn format_frame_region_reference(
    image_path: &Path,
    time_sec: f64,
    rect_norm: [f32; 4],
    hit_clip_id: Option<&str>,
) -> String {
    let [x, y, w, h] = rect_norm;
    let t = if time_sec.is_finite() {
        time_sec.max(0.0)
    } else {
        0.0
    };
    let path_str = image_path.to_string_lossy();
    match hit_clip_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(clip_id) => format!(
            "frame_region(file=\"{path_str}\", t={t:.2}, rect=[{x:.3},{y:.3},{w:.3},{h:.3}], clip=\"{clip_id}\")"
        ),
        None => format!(
            "frame_region(file=\"{path_str}\", t={t:.2}, rect=[{x:.3},{y:.3},{w:.3},{h:.3}])"
        ),
    }
}

/// Formats a workspace-relative Markdown path into a canonical `@doc:<rel_path>` mention token.
pub fn format_doc_mention_token(rel_path: &str) -> String {
    let normalized = rel_path
        .trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_string();
    format!("@doc:{normalized}")
}

/// Scans `<workspace_root>/{DESIGN.md, AGENTS.md, *.md, docs/*.md, skills/*.md}` (and immediate
/// one-level subdirectories such as `skills/<name>/SKILL.md`) for `@doc:` autocomplete candidates,
/// keeping `DESIGN.md` at the very top when present.
pub fn scan_project_markdown_docs(workspace_root: &Path) -> Vec<String> {
    let mut found = Vec::new();
    let has_design = workspace_root
        .join(viva_timeline::DESIGN_DOC_FILENAME)
        .is_file();

    let agents_md = workspace_root.join(viva_timeline::AGENTS_DOC_FILENAME);
    if agents_md.is_file() {
        found.push(viva_timeline::AGENTS_DOC_FILENAME.to_string());
    }

    if let Ok(entries) = std::fs::read_dir(workspace_root) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.')
                || name == viva_timeline::DESIGN_DOC_FILENAME
                || name == viva_timeline::AGENTS_DOC_FILENAME
            {
                continue;
            }
            if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
            {
                found.push(name.to_string());
            }
        }
    }

    for folder in ["docs", "skills"] {
        let dir = workspace_root.join(folder);
        collect_markdown_files_bounded(&dir, workspace_root, 2, &mut found);
    }

    found.sort();
    found.dedup();
    if has_design {
        found.insert(0, viva_timeline::DESIGN_DOC_FILENAME.to_string());
    }
    found
}

fn collect_markdown_files_bounded(
    dir: &Path,
    workspace_root: &Path,
    depth_remaining: usize,
    out: &mut Vec<String>,
) {
    if depth_remaining == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_file() {
            let is_md = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"));
            if is_md && let Ok(rel) = path.strip_prefix(workspace_root) {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if !rel_str.is_empty() {
                    out.push(rel_str);
                }
            }
        } else if path.is_dir() && depth_remaining > 1 {
            collect_markdown_files_bounded(&path, workspace_root, depth_remaining - 1, out);
        }
    }
}

/// Maximum Unicode characters retained inside a single `<quoted_context>` prompt block.
const MAX_QUOTE_CONTEXT_CHARS: usize = 2400;
/// Maximum Unicode characters displayed inside the compact composer Quote chip label.
const MAX_QUOTE_CHIP_LABEL_CHARS: usize = 26;

fn fnv1a_quote_hash(source_label: Option<&str>, body: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let prime: u64 = 0x0000_0100_0000_01b3;
    if let Some(src) = source_label {
        for b in src.as_bytes() {
            hash ^= u64::from(*b);
            hash = hash.wrapping_mul(prime);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(prime);
    }
    for b in body.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(prime);
    }
    hash
}

/// Constructs a [`ContextChipKind::Quote`] chip from a selected or message-level snippet so the
/// user can reference earlier conversation text cleanly without manually copy-pasting quotes.
pub fn build_quote_context_chip(
    snippet: &str,
    source_label: Option<&str>,
) -> Option<ContextChipItem> {
    let trimmed = snippet.trim();
    if trimmed.is_empty() {
        return None;
    }

    let capped = if trimmed.chars().count() <= MAX_QUOTE_CONTEXT_CHARS {
        trimmed.to_string()
    } else {
        let prefix: String = trimmed
            .chars()
            .take(MAX_QUOTE_CONTEXT_CHARS.saturating_sub(1))
            .collect();
        format!("{}…", prefix.trim_end())
    };

    let collapsed = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    let preview = if collapsed.chars().count() <= MAX_QUOTE_CHIP_LABEL_CHARS {
        collapsed
    } else {
        let prefix: String = collapsed
            .chars()
            .take(MAX_QUOTE_CHIP_LABEL_CHARS.saturating_sub(1))
            .collect();
        format!("{}…", prefix.trim_end())
    };
    let label = format!("“{preview}”");

    let clean_source = source_label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.replace('"', "'"));
    let hash = fnv1a_quote_hash(clean_source.as_deref(), trimmed);
    let safe_body = capped.replace("</quoted_context>", "<\\/quoted_context>");
    let reference = match clean_source {
        Some(src) => format!("<quoted_context source=\"{src}\">\n{safe_body}\n</quoted_context>"),
        None => format!("<quoted_context>\n{safe_body}\n</quoted_context>"),
    };

    Some(ContextChipItem {
        id: format!("quote:{hash:016x}"),
        kind: ContextChipKind::Quote,
        label,
        reference,
        auto_attached: false,
    })
}

/// Formats the outgoing prompt with attached context chips prepended as structured headers.
///
/// Inline entity references (`@clip:`, `@doc:`, `frame_region(...)`, etc.) emit `[Context: ...]`
/// while [`ContextChipKind::Quote`] chips emit dedicated `<quoted_context>` blocks immediately
/// preceding the user's instruction.
pub fn compose_prompt_with_context(prompt: &str, chips: &[ContextChipItem]) -> String {
    if chips.is_empty() {
        return prompt.to_string();
    }
    let mut inline_refs = Vec::new();
    let mut quote_blocks = Vec::new();
    for chip in chips {
        if chip.kind == ContextChipKind::Quote {
            quote_blocks.push(chip.reference.as_str());
        } else {
            inline_refs.push(chip.reference.as_str());
        }
    }

    let mut sections: Vec<String> = Vec::new();
    if !inline_refs.is_empty() {
        sections.push(format!("[Context: {}]", inline_refs.join(", ")));
    }
    for block in quote_blocks {
        sections.push(block.to_string());
    }
    sections.push(prompt.to_string());
    sections.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_slash_and_mention_triggers() {
        let t = parse_composer_trigger("/rem", 4).unwrap();
        assert_eq!(t.kind, ComposerTriggerKind::Slash);
        assert_eq!(t.start_byte, 0);
        assert_eq!(t.query, "rem");

        let t2 = parse_composer_trigger("apply @fx", 9).unwrap();
        assert_eq!(t2.kind, ComposerTriggerKind::Mention);
        assert_eq!(t2.start_byte, 6);
        assert_eq!(t2.query, "fx");

        // Trigger after CJK text & comma works
        let s = "给，@shot";
        let t3 = parse_composer_trigger(s, s.len()).unwrap();
        assert_eq!(t3.kind, ComposerTriggerKind::Mention);
        assert_eq!(t3.query, "shot");
    }

    #[test]
    fn rejects_email_and_urls_and_closed_tokens() {
        assert!(parse_composer_trigger("email foo@bar.com", 17).is_none());
        assert!(parse_composer_trigger("see https://viva.app", 20).is_none());
        assert!(parse_composer_trigger("/export done", 12).is_none());
        assert!(parse_composer_trigger("/a/b", 4).is_none());
    }

    #[test]
    fn apply_completion_replaces_trigger_and_advances_cursor() {
        let text = "please @sh now";
        let trigger = parse_composer_trigger(text, 10).unwrap();
        let (next, cursor) = apply_trigger_completion(text, &trigger, "@clip:shot-a");
        assert_eq!(next, "please @clip:shot-a now");
        assert_eq!(cursor, "please @clip:shot-a".len());

        let (next2, cursor2) = apply_trigger_completion(
            "/exp",
            &parse_composer_trigger("/exp", 4).unwrap(),
            "/export",
        );
        assert_eq!(next2, "/export ");
        assert_eq!(cursor2, "/export ".len());
    }

    #[test]
    fn compose_prompt_prepends_context_chips() {
        let chips = vec![ContextChipItem {
            id: "clip:shot-a".into(),
            kind: ContextChipKind::Clip,
            label: "shot-a".into(),
            reference: "@clip:shot-a".into(),
            auto_attached: true,
        }];
        assert_eq!(
            compose_prompt_with_context("add grain", &chips),
            "[Context: @clip:shot-a]\nadd grain"
        );
        assert_eq!(compose_prompt_with_context("add grain", &[]), "add grain");
    }

    #[test]
    fn frame_region_and_document_chips_compose_and_format_deterministically() {
        let img = Path::new("/tmp/project/.viva/captures/p2f_123.png");
        let with_clip =
            format_frame_region_reference(img, 12.5, [0.1, 0.2, 0.35, 0.4], Some("shot-a"));
        assert_eq!(
            with_clip,
            "frame_region(file=\"/tmp/project/.viva/captures/p2f_123.png\", t=12.50, rect=[0.100,0.200,0.350,0.400], clip=\"shot-a\")"
        );

        let without_clip = format_frame_region_reference(img, -1.0, [0.0, 0.0, 1.0, 1.0], None);
        assert_eq!(
            without_clip,
            "frame_region(file=\"/tmp/project/.viva/captures/p2f_123.png\", t=0.00, rect=[0.000,0.000,1.000,1.000])"
        );

        assert_eq!(format_doc_mention_token("AGENTS.md"), "@doc:AGENTS.md");
        assert_eq!(
            format_doc_mention_token("./docs\\brand.md"),
            "@doc:docs/brand.md"
        );

        let chips = vec![
            ContextChipItem {
                id: "frame_region:12.50".into(),
                kind: ContextChipKind::FrameRegion,
                label: "Frame 00:12:15".into(),
                reference: with_clip.clone(),
                auto_attached: false,
            },
            ContextChipItem {
                id: "doc:AGENTS.md".into(),
                kind: ContextChipKind::Document,
                label: "AGENTS.md".into(),
                reference: format_doc_mention_token("AGENTS.md"),
                auto_attached: false,
            },
        ];
        let prompt = compose_prompt_with_context("Fix logo contrast", &chips);
        assert_eq!(
            prompt,
            format!("[Context: {with_clip}, @doc:AGENTS.md]\nFix logo contrast")
        );
    }

    #[test]
    fn quote_context_chips_deduplicate_truncate_and_compose_cleanly() {
        assert!(build_quote_context_chip("   \n\t  ", None).is_none());

        let q1 = build_quote_context_chip("Trim the intro to 3.5s", Some("Assistant"))
            .expect("non-empty quote chip");
        let q1_dup = build_quote_context_chip("Trim the intro to 3.5s", Some("Assistant"))
            .expect("duplicate quote chip");
        assert_eq!(q1.kind, ContextChipKind::Quote);
        assert_eq!(q1.id, q1_dup.id);
        assert_eq!(q1.label, "“Trim the intro to 3.5s”");
        assert_eq!(
            q1.reference,
            "<quoted_context source=\"Assistant\">\nTrim the intro to 3.5s\n</quoted_context>"
        );

        let clip_chip = ContextChipItem {
            id: "clip:shot-a".into(),
            kind: ContextChipKind::Clip,
            label: "shot-a".into(),
            reference: "@clip:shot-a".into(),
            auto_attached: true,
        };
        let composed = compose_prompt_with_context("Keep the piano solo intact", &[clip_chip, q1]);
        assert_eq!(
            composed,
            "[Context: @clip:shot-a]\n<quoted_context source=\"Assistant\">\nTrim the intro to 3.5s\n</quoted_context>\nKeep the piano solo intact"
        );
    }

    #[test]
    fn scans_workspace_markdown_docs_in_agents_docs_and_skills() {
        let root = std::env::temp_dir().join(format!("viva-doc-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("docs")).unwrap();
        std::fs::create_dir_all(root.join("skills/color")).unwrap();

        std::fs::write(root.join("AGENTS.md"), "# Rules\n").unwrap();
        std::fs::write(root.join("docs/style.md"), "# Style\n").unwrap();
        std::fs::write(root.join("docs/notes.txt"), "ignore\n").unwrap();
        std::fs::write(root.join("skills/captions.md"), "# Captions\n").unwrap();
        std::fs::write(root.join("skills/color/SKILL.md"), "# Color\n").unwrap();

        let docs = scan_project_markdown_docs(&root);
        assert_eq!(
            docs,
            vec![
                "AGENTS.md".to_string(),
                "docs/style.md".to_string(),
                "skills/captions.md".to_string(),
                "skills/color/SKILL.md".to_string(),
            ]
        );

        std::fs::write(root.join("DESIGN.md"), "# Blueprint\n").unwrap();
        let with_design = scan_project_markdown_docs(&root);
        assert_eq!(with_design.first().map(String::as_str), Some("DESIGN.md"));
        assert!(with_design.contains(&"AGENTS.md".to_string()));

        let _ = std::fs::remove_dir_all(&root);
    }
}
