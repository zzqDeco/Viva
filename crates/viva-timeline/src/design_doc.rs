//! Canonical project editing blueprint (`DESIGN.md`) template, atomic persistence,
//! bounded context reader, and deterministic content fingerprinting.
//!
//! Kept strictly dependency-free inside `viva-timeline` so both `viva-acp` (context injection
//! & MCP tools) and `viva-app` (Documents drawer & live editor) share one source of truth.

use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};

/// Canonical filename for Viva's living project editing blueprint at the workspace root.
pub const DESIGN_DOC_FILENAME: &str = "DESIGN.md";

/// Canonical filename for optional static project rules at the workspace root.
pub const AGENTS_DOC_FILENAME: &str = "AGENTS.md";

/// Default character budget for injecting `DESIGN.md` into ACP session context.
pub const MAX_DESIGN_DOC_CONTEXT_CHARS: usize = 12_000;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Snapshot of `<project_root>/DESIGN.md` and `<project_root>/AGENTS.md` on disk.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProjectDesignSnapshot {
    /// Trimmed, char-bounded contents of `DESIGN.md` when present and non-empty.
    pub design_md: Option<String>,
    /// Trimmed, char-bounded contents of `AGENTS.md` when present and non-empty.
    pub agents_md: Option<String>,
    /// Deterministic 64-bit FNV-1a fingerprint over the raw bytes of `DESIGN.md` and `AGENTS.md`
    /// (`0` when neither document exists with non-empty content).
    pub fingerprint: u64,
}

impl ProjectDesignSnapshot {
    /// Returns `true` when either `DESIGN.md` or `AGENTS.md` has non-empty content.
    pub fn has_any(&self) -> bool {
        self.design_md.is_some() || self.agents_md.is_some()
    }
}

/// Generates the default structured 4-section `DESIGN.md` editing blueprint in the active locale
/// (`"en"` -> English; otherwise Chinese default).
pub fn default_design_doc_markdown_for_locale(project_title: &str, locale: &str) -> String {
    let title = project_title.trim();
    let title = if title.is_empty() {
        if locale.to_ascii_lowercase().starts_with("en") {
            "Untitled Project"
        } else {
            "未命名项目"
        }
    } else {
        title
    };

    if locale.to_ascii_lowercase().starts_with("en") {
        format!(
            "# Editing Blueprint — {title}\n\n\
> Living project editing specification co-maintained by you and the AI assistant. Edit any section manually at any time — the AI assistant automatically reads this file before editing and updates it when structural or stylistic changes are made.\n\n\
## 1. Overview & Target Specs\n\
- **Goal & Audience**: (Describe what this video should achieve and who will watch it)\n\
- **Format & Frame Rate**: 1920×1080 (16:9) @ 30fps\n\
- **Target Duration**: (e.g. 60–90 seconds)\n\
- **Loudness Target**: -14 LUFS integrated\n\n\
## 2. Hard Creative Constraints (Human-Owned)\n\
<!-- AI_CONTRACT: Never delete or violate user-authored constraints in this section unless the user explicitly asks to change them. -->\n\
- Keep the opening hook tight and clear within the first 3–5 seconds.\n\
- Avoid jarring or flashy transitions unless explicitly requested.\n\
- Preserve natural speaker cadence and accurate terminology in captions.\n\n\
## 3. Story Structure & Editing Logic\n\
- **Act 1 · Hook (0:00–0:05)**: Grab attention with the core premise or visual payoff.\n\
- **Act 2 · Main Story**: Build the narrative cleanly; tighten dead air and cover jump cuts with B-roll.\n\
- **Act 3 · Climax / Demo**: Highlight the key proof point with rhythmic cuts synced to music beats.\n\
- **Act 4 · Outro / CTA**: Land cleanly on a concise closing line or brand card.\n\n\
## 4. Visual & Audio Styling + Decision Log\n\
- **Captions & Titles**: Clean high-contrast typography inside the title-safe area.\n\
- **Color & Look**: Neutral skin tones, consistent exposure across consecutive shots.\n\
- **Audio & Music**: Duck BGM under speech (-8 dB to -12 dB) with smooth fades.\n\
- **Editorial Decisions**: *(AI assistant appends major structural or styling decisions here as the edit evolves.)*\n"
        )
    } else {
        format!(
            "# 剪辑设计蓝图 — {title}\n\n\
> 本文件是项目的「活剪辑文档」，由你与 AI 助手共同维护。你可以随时手动修改其中任意规则——AI 在剪辑前会自动读取并遵循这里的约束，在调整成片结构、节奏或包装风格时也会同步更新本文档。\n\n\
## 1. 成片目标与规格\n\
- **创作目标与受众**：（说明这条视频的核心表达、目标观众与期望情绪）\n\
- **画幅与帧率**：1920×1080（16:9）@ 30fps\n\
- **目标时长**：（例如 60–90 秒）\n\
- **响度标准**：-14 LUFS\n\n\
## 2. 硬性创作约束（手动修改优先，AI 严格遵循）\n\
<!-- AI_CONTRACT: 严禁删除或违背本节用户手写的硬性约束，除非用户明确要求修改约束本身。 -->\n\
- 开场前 3–5 秒快速抛出核心看点或痛点，避免冗长铺垫。\n\
- 除非明确要求，不使用花哨突兀的转场特效。\n\
- 保留主讲人自然说话气口，字幕专有名词保持准确统一。\n\n\
## 3. 分幕叙事与剪辑逻辑\n\
- **第一幕 · 开场 Hook（0:00–0:05）**：直击主题或展示最强视觉瞬间。\n\
- **第二幕 · 主体叙事**：紧凑推进内容，裁剪无效长停顿，适时切入 B-roll 覆盖跳剪。\n\
- **第三幕 · 核心亮点 / 演示**：结合音乐节拍增强剪辑节奏感，突出关键细节。\n\
- **第四幕 · 收尾引导**：干脆收束并承接品牌落版或行动号召。\n\n\
## 4. 视听包装规范与决策记录\n\
- **字幕与花字**：清晰高对比度排版，严格位于字幕安全区内。\n\
- **调色与画面质感**：肤色自然，相邻镜头曝光与色温保持一致。\n\
- **配乐与混音**：有人声时自动压低背景音乐（-8 dB 至 -12 dB）并做好淡入淡出。\n\
- **关键剪辑决策记录**：*（AI 助手在执行结构性或风格性调整后会在此同步记录演进要点。）*\n"
        )
    }
}

/// Generates the default Chinese `DESIGN.md` blueprint for `project_title`.
pub fn default_design_doc_markdown(project_title: &str) -> String {
    default_design_doc_markdown_for_locale(project_title, "zh-CN")
}

/// Atomically writes UTF-8 Markdown `content` to `<project_root>/DESIGN.md` via a sibling temp file.
pub fn write_design_doc_atomic(project_root: &Path, content: &str) -> Result<PathBuf> {
    fs::create_dir_all(project_root).with_context(|| {
        format!(
            "Failed to ensure project root exists at {}",
            project_root.display()
        )
    })?;
    let target = project_root.join(DESIGN_DOC_FILENAME);
    let tmp = project_root.join(".DESIGN.md.viva-tmp");
    let mut normalized = content.to_string();
    if !normalized.is_empty() && !normalized.ends_with('\n') {
        normalized.push('\n');
    }
    fs::write(&tmp, normalized.as_bytes())
        .with_context(|| format!("Failed to write temporary {}", tmp.display()))?;
    fs::rename(&tmp, &target).with_context(|| {
        format!(
            "Failed to atomically move {} to {}",
            tmp.display(),
            target.display()
        )
    })?;
    Ok(target)
}

/// Ensures `<project_root>/DESIGN.md` exists without ever overwriting an existing file.
/// Returns `(path, created_new)`.
pub fn ensure_design_doc_exists(
    project_root: &Path,
    project_title: &str,
    locale: &str,
) -> Result<(PathBuf, bool)> {
    let target = project_root.join(DESIGN_DOC_FILENAME);
    if target.is_file() {
        return Ok((target, false));
    }
    let starter = default_design_doc_markdown_for_locale(project_title, locale);
    let written = write_design_doc_atomic(project_root, &starter)?;
    Ok((written, true))
}

#[inline]
fn fnv_mix_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn truncate_chars_with_marker(raw: &str, max_chars: usize, marker: &str) -> String {
    let trimmed = raw.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        return trimmed.to_string();
    }
    let keep = max_chars.saturating_sub(marker.chars().count());
    let prefix: String = trimmed.chars().take(keep).collect();
    format!("{}{marker}", prefix.trim_end())
}

fn read_non_empty_file(path: &Path) -> Option<String> {
    if !path.is_file() {
        return None;
    }
    let raw = fs::read_to_string(path).ok()?;
    if raw.trim().is_empty() {
        return None;
    }
    Some(raw)
}

/// Reads `<project_root>/DESIGN.md` and `<project_root>/AGENTS.md` with char-boundary truncation
/// and a deterministic 64-bit fingerprint over their raw contents.
pub fn read_project_design_context(project_root: &Path, max_chars: usize) -> ProjectDesignSnapshot {
    let raw_design = read_non_empty_file(&project_root.join(DESIGN_DOC_FILENAME));
    let raw_agents = read_non_empty_file(&project_root.join(AGENTS_DOC_FILENAME));

    if raw_design.is_none() && raw_agents.is_none() {
        return ProjectDesignSnapshot::default();
    }

    let mut hash = FNV_OFFSET_BASIS;
    hash = fnv_mix_bytes(hash, b"DESIGN.md:");
    if let Some(ref d) = raw_design {
        hash = fnv_mix_bytes(hash, d.as_bytes());
    }
    hash = fnv_mix_bytes(hash, b"\0AGENTS.md:");
    if let Some(ref a) = raw_agents {
        hash = fnv_mix_bytes(hash, a.as_bytes());
    }
    // Guarantee non-zero fingerprint whenever at least one document is present.
    if hash == 0 {
        hash = 1;
    }

    let budget = max_chars.max(128);
    let agents_budget = (budget / 2).max(2_000).min(budget);

    let design_md =
        raw_design.map(|d| truncate_chars_with_marker(&d, budget, "\n… [DESIGN.md truncated]"));
    let agents_md = raw_agents
        .map(|a| truncate_chars_with_marker(&a, agents_budget, "\n… [AGENTS.md truncated]"));

    ProjectDesignSnapshot {
        design_md,
        agents_md,
        fingerprint: hash,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "viva-design-doc-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn default_templates_render_structured_sections_in_en_and_zh() {
        let zh = default_design_doc_markdown_for_locale("产品发布片", "zh-CN");
        assert!(zh.contains("# 剪辑设计蓝图 — 产品发布片"));
        assert!(zh.contains("## 1. 成片目标与规格"));
        assert!(zh.contains("## 2. 硬性创作约束"));
        assert!(zh.contains("## 3. 分幕叙事与剪辑逻辑"));
        assert!(zh.contains("## 4. 视听包装规范与决策记录"));
        assert!(zh.contains("AI_CONTRACT:"));

        let en = default_design_doc_markdown_for_locale("Launch Film", "en");
        assert!(en.contains("# Editing Blueprint — Launch Film"));
        assert!(en.contains("## 1. Overview & Target Specs"));
        assert!(en.contains("## 2. Hard Creative Constraints (Human-Owned)"));
        assert!(en.contains("## 3. Story Structure & Editing Logic"));
        assert!(en.contains("## 4. Visual & Audio Styling + Decision Log"));
        assert!(en.contains("AI_CONTRACT:"));
    }

    #[test]
    fn ensure_design_doc_exists_never_overwrites_existing_file() {
        let root = unique_temp_dir("no-overwrite");
        let (path1, created1) = ensure_design_doc_exists(&root, "Demo", "zh-CN").unwrap();
        assert!(created1);
        assert!(path1.is_file());

        write_design_doc_atomic(&root, "# Custom Blueprint\n- Keep intro under 3s").unwrap();
        let (path2, created2) = ensure_design_doc_exists(&root, "Demo", "en").unwrap();
        assert!(!created2);
        assert_eq!(path1, path2);
        assert_eq!(
            fs::read_to_string(&path2).unwrap(),
            "# Custom Blueprint\n- Keep intro under 3s\n"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn read_project_design_context_tracks_fingerprint_and_multibyte_truncation() {
        let root = unique_temp_dir("fingerprint");
        let empty = read_project_design_context(&root, MAX_DESIGN_DOC_CONTEXT_CHARS);
        assert!(!empty.has_any());
        assert_eq!(empty.fingerprint, 0);

        write_design_doc_atomic(&root, "# 剪辑蓝图\n- 禁用炫技转场").unwrap();
        let snap1 = read_project_design_context(&root, MAX_DESIGN_DOC_CONTEXT_CHARS);
        assert!(snap1.has_any());
        assert_ne!(snap1.fingerprint, 0);
        assert!(snap1.design_md.as_deref().unwrap().contains("禁用炫技转场"));
        assert!(snap1.agents_md.is_none());

        // Stable across identical reads
        let snap1_again = read_project_design_context(&root, MAX_DESIGN_DOC_CONTEXT_CHARS);
        assert_eq!(snap1.fingerprint, snap1_again.fingerprint);

        // Changes immediately when user edits DESIGN.md
        write_design_doc_atomic(&root, "# 剪辑蓝图\n- 片头控制在 2.5 秒内").unwrap();
        let snap2 = read_project_design_context(&root, MAX_DESIGN_DOC_CONTEXT_CHARS);
        assert_ne!(snap1.fingerprint, snap2.fingerprint);

        // Multibyte CJK truncation never panics on char boundaries
        let long_cjk = "剪辑逻辑约束。".repeat(80);
        write_design_doc_atomic(&root, &long_cjk).unwrap();
        let truncated = read_project_design_context(&root, 160);
        let text = truncated.design_md.unwrap();
        assert!(text.ends_with("[DESIGN.md truncated]"));
        assert!(text.chars().count() <= 160);

        let _ = fs::remove_dir_all(&root);
    }
}
