//! Pure, single-pass, UTF-8-safe Markdown and timecode/clip-mention parser for assistant chat
//! messages.
//!
//! Designed for 120Hz streaming render loops: zero regex, zero backtracking, minimal allocations,
//! and strict false-positive guards so aspect ratios (`16:9`, `9:16`, `4:3`, `21:9`) and URLs
//! (`https://example.com:8080/a`) are never misparsed as timecodes.

/// Column alignment inside a GFM pipe table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MdTableAlign {
    Left,
    Center,
    Right,
}

/// Single bullet-list entry preserving indentation depth and optional GFM task checkbox.
#[derive(Debug, Clone, PartialEq)]
pub struct MdBulletItem {
    pub depth: u8,
    pub checked: Option<bool>,
    pub inlines: Vec<MdInline>,
}

/// Inline span inside a parsed Markdown block.
#[derive(Debug, Clone, PartialEq)]
pub enum MdInline {
    Text(String),
    Bold(String),
    Italic(String),
    Code(String),
    BoldCode(String),
    Link {
        label: String,
        url: String,
        bold: bool,
    },
    Timecode {
        display: String,
        seconds: f64,
    },
    ClipMention {
        raw: String,
        clip_id: String,
    },
}

/// Top-level Markdown block rendered inside an assistant chat message.
#[derive(Debug, Clone, PartialEq)]
pub enum MdBlock {
    Heading {
        level: u8,
        inlines: Vec<MdInline>,
    },
    Paragraph(Vec<MdInline>),
    BulletList(Vec<MdBulletItem>),
    OrderedList(Vec<(usize, Vec<MdInline>)>),
    CodeBlock {
        language: Option<String>,
        code: String,
    },
    Blockquote(Vec<MdInline>),
    HorizontalRule,
    Table {
        headers: Vec<Vec<MdInline>>,
        alignments: Vec<MdTableAlign>,
        rows: Vec<Vec<Vec<MdInline>>>,
    },
}

enum OpenBlock<'a> {
    None,
    ParagraphSingle(&'a str),
    ParagraphMulti(String),
    BulletList(Vec<MdBulletItem>),
    OrderedList(Vec<(usize, Vec<MdInline>)>),
    BlockquoteSingle(&'a str),
    BlockquoteMulti(String),
    CodeBlock {
        fence_len: usize,
        language: Option<String>,
        code: String,
        has_lines: bool,
    },
    Table {
        headers: Vec<Vec<MdInline>>,
        alignments: Vec<MdTableAlign>,
        rows: Vec<Vec<Vec<MdInline>>>,
    },
}

/// Parses an assistant response into structured [`MdBlock`] elements in a single pass.
///
/// Unclosed fenced code blocks (common while tokens are still streaming) are gracefully closed
/// at end-of-input so partial code renders cleanly without flickering back to plain text.
pub fn parse_assistant_markdown(text: &str, fps: u32) -> Vec<MdBlock> {
    if text.is_empty() {
        return Vec::new();
    }

    let lines: Vec<&str> = text.lines().collect();
    let mut blocks = Vec::new();
    let mut open = OpenBlock::None;
    let mut line_idx = 0_usize;

    while line_idx < lines.len() {
        let line = lines[line_idx];

        if let OpenBlock::CodeBlock {
            fence_len,
            code,
            has_lines,
            ..
        } = &mut open
        {
            if is_closing_fence(line, *fence_len) {
                flush_open(&mut open, &mut blocks, fps);
            } else {
                if *has_lines {
                    code.push('\n');
                }
                code.push_str(line);
                *has_lines = true;
            }
            line_idx += 1;
            continue;
        }

        if line.trim().is_empty() {
            flush_open(&mut open, &mut blocks, fps);
            line_idx += 1;
            continue;
        }

        if let Some((fence_len, language)) = parse_opening_fence(line) {
            flush_open(&mut open, &mut blocks, fps);
            open = OpenBlock::CodeBlock {
                fence_len,
                language,
                code: String::new(),
                has_lines: false,
            };
            line_idx += 1;
            continue;
        }

        if let OpenBlock::Table { headers, rows, .. } = &mut open {
            if is_table_data_row(line) {
                let col_count = headers.len();
                let mut raw_cells = split_table_row_cells(line);
                raw_cells.truncate(col_count);
                while raw_cells.len() < col_count {
                    raw_cells.push(String::new());
                }
                let parsed_row = raw_cells
                    .into_iter()
                    .map(|cell| parse_inline_spans(&cell, fps))
                    .collect();
                rows.push(parsed_row);
                line_idx += 1;
                continue;
            }
            flush_open(&mut open, &mut blocks, fps);
        }

        if let Some(&next_line) = lines.get(line_idx + 1)
            && let Some(header_cells) = parse_table_header_cells(line)
            && let Some(alignments) = parse_table_delimiter_row(next_line)
            && header_cells.len() == alignments.len()
        {
            flush_open(&mut open, &mut blocks, fps);
            let headers = header_cells
                .into_iter()
                .map(|cell| parse_inline_spans(&cell, fps))
                .collect();
            open = OpenBlock::Table {
                headers,
                alignments,
                rows: Vec::new(),
            };
            line_idx += 2;
            continue;
        }

        if is_horizontal_rule(line) {
            flush_open(&mut open, &mut blocks, fps);
            blocks.push(MdBlock::HorizontalRule);
            line_idx += 1;
            continue;
        }

        if let Some((level, content)) = parse_heading(line) {
            flush_open(&mut open, &mut blocks, fps);
            blocks.push(MdBlock::Heading {
                level,
                inlines: parse_inline_spans(content, fps),
            });
            line_idx += 1;
            continue;
        }

        if let Some(item) = parse_bullet_item(line, fps) {
            match &mut open {
                OpenBlock::BulletList(items) => items.push(item),
                _ => {
                    flush_open(&mut open, &mut blocks, fps);
                    open = OpenBlock::BulletList(vec![item]);
                }
            }
            line_idx += 1;
            continue;
        }

        if let Some((num, item_text)) = parse_ordered_item(line) {
            let parsed = parse_inline_spans(item_text, fps);
            match &mut open {
                OpenBlock::OrderedList(items) => items.push((num, parsed)),
                _ => {
                    flush_open(&mut open, &mut blocks, fps);
                    open = OpenBlock::OrderedList(vec![(num, parsed)]);
                }
            }
            line_idx += 1;
            continue;
        }

        if let Some(quote_text) = parse_blockquote_line(line) {
            match &mut open {
                OpenBlock::BlockquoteSingle(first) => {
                    let mut combined = String::with_capacity(first.len() + 1 + quote_text.len());
                    combined.push_str(first);
                    combined.push('\n');
                    combined.push_str(quote_text);
                    open = OpenBlock::BlockquoteMulti(combined);
                }
                OpenBlock::BlockquoteMulti(buf) => {
                    buf.push('\n');
                    buf.push_str(quote_text);
                }
                _ => {
                    flush_open(&mut open, &mut blocks, fps);
                    open = OpenBlock::BlockquoteSingle(quote_text);
                }
            }
            line_idx += 1;
            continue;
        }

        match &mut open {
            OpenBlock::ParagraphSingle(first) => {
                let mut combined = String::with_capacity(first.len() + 1 + line.len());
                combined.push_str(first);
                combined.push('\n');
                combined.push_str(line);
                open = OpenBlock::ParagraphMulti(combined);
            }
            OpenBlock::ParagraphMulti(buf) => {
                buf.push('\n');
                buf.push_str(line);
            }
            _ => {
                flush_open(&mut open, &mut blocks, fps);
                open = OpenBlock::ParagraphSingle(line);
            }
        }
        line_idx += 1;
    }

    flush_open(&mut open, &mut blocks, fps);
    blocks
}

fn flush_open(open: &mut OpenBlock<'_>, blocks: &mut Vec<MdBlock>, fps: u32) {
    match std::mem::replace(open, OpenBlock::None) {
        OpenBlock::None => {}
        OpenBlock::ParagraphSingle(s) => {
            blocks.push(MdBlock::Paragraph(parse_inline_spans(s, fps)));
        }
        OpenBlock::ParagraphMulti(s) => {
            blocks.push(MdBlock::Paragraph(parse_inline_spans(&s, fps)));
        }
        OpenBlock::BulletList(items) => {
            blocks.push(MdBlock::BulletList(items));
        }
        OpenBlock::OrderedList(items) => {
            blocks.push(MdBlock::OrderedList(items));
        }
        OpenBlock::BlockquoteSingle(s) => {
            blocks.push(MdBlock::Blockquote(parse_inline_spans(s, fps)));
        }
        OpenBlock::BlockquoteMulti(s) => {
            blocks.push(MdBlock::Blockquote(parse_inline_spans(&s, fps)));
        }
        OpenBlock::CodeBlock { language, code, .. } => {
            blocks.push(MdBlock::CodeBlock { language, code });
        }
        OpenBlock::Table {
            headers,
            alignments,
            rows,
        } => {
            blocks.push(MdBlock::Table {
                headers,
                alignments,
                rows,
            });
        }
    }
}

fn is_horizontal_rule(line: &str) -> bool {
    let trimmed = line.trim();
    let mut marker: Option<char> = None;
    let mut count = 0_usize;
    for ch in trimmed.chars() {
        if ch == ' ' || ch == '\t' {
            continue;
        }
        if !matches!(ch, '-' | '*' | '_') {
            return false;
        }
        match marker {
            None => marker = Some(ch),
            Some(prev) if prev != ch => return false,
            _ => {}
        }
        count += 1;
    }
    count >= 3
}

fn split_table_row_cells(line: &str) -> Vec<String> {
    let mut trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix('|') {
        trimmed = rest;
    }
    if trimmed.ends_with('|') && !trimmed.ends_with("\\|") {
        trimmed = &trimmed[..trimmed.len() - 1];
    }

    let mut cells = Vec::new();
    let mut current = String::new();
    let mut in_backticks = false;
    let mut chars = trimmed.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\\' && !in_backticks && chars.peek() == Some(&'|') {
            chars.next();
            current.push('|');
            continue;
        }
        if ch == '`' {
            in_backticks = !in_backticks;
            current.push(ch);
            continue;
        }
        if ch == '|' && !in_backticks {
            cells.push(current.trim().to_string());
            current.clear();
            continue;
        }
        current.push(ch);
    }
    cells.push(current.trim().to_string());
    cells
}

fn parse_table_header_cells(line: &str) -> Option<Vec<String>> {
    if !line.contains('|') {
        return None;
    }
    let cells = split_table_row_cells(line);
    if cells.is_empty() || cells.iter().all(|c| c.is_empty()) {
        return None;
    }
    Some(cells)
}

fn parse_table_delimiter_row(line: &str) -> Option<Vec<MdTableAlign>> {
    if !line.contains('|') {
        return None;
    }
    let cells = split_table_row_cells(line);
    if cells.is_empty() {
        return None;
    }
    let mut alignments = Vec::with_capacity(cells.len());
    for cell in cells {
        let s = cell.trim();
        if s.is_empty() {
            return None;
        }
        let left_colon = s.starts_with(':');
        let right_colon = s.ends_with(':');
        let inner = s
            .strip_prefix(':')
            .unwrap_or(s)
            .strip_suffix(':')
            .unwrap_or(s.strip_prefix(':').unwrap_or(s));
        if inner.is_empty() || !inner.bytes().all(|b| b == b'-') {
            return None;
        }
        let align = match (left_colon, right_colon) {
            (true, true) => MdTableAlign::Center,
            (false, true) => MdTableAlign::Right,
            _ => MdTableAlign::Left,
        };
        alignments.push(align);
    }
    Some(alignments)
}

fn is_table_data_row(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() || !trimmed.contains('|') {
        return false;
    }
    parse_opening_fence(line).is_none()
        && parse_heading(line).is_none()
        && !is_horizontal_rule(line)
}

fn parse_opening_fence(line: &str) -> Option<(usize, Option<String>)> {
    let trimmed = line.trim_start();
    let fence_len = trimmed.bytes().take_while(|&b| b == b'`').count();
    if fence_len < 3 {
        return None;
    }
    let rest = trimmed[fence_len..].trim();
    if rest.contains('`') {
        return None;
    }
    let language = (!rest.is_empty()).then(|| rest.to_string());
    Some((fence_len, language))
}

fn is_closing_fence(line: &str, opening_len: usize) -> bool {
    let trimmed = line.trim();
    trimmed.len() >= opening_len && trimmed.bytes().all(|b| b == b'`')
}

fn parse_heading(line: &str) -> Option<(u8, &str)> {
    let trimmed = line.trim_start();
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) && trimmed.as_bytes().get(hashes) == Some(&b' ') {
        Some((hashes as u8, trimmed[hashes + 1..].trim()))
    } else {
        None
    }
}

fn parse_bullet_item(line: &str, fps: u32) -> Option<MdBulletItem> {
    let mut indent_cols = 0_usize;
    let mut content_start = line.len();
    for (idx, ch) in line.char_indices() {
        match ch {
            ' ' => indent_cols += 1,
            '\t' => indent_cols += 2,
            _ => {
                content_start = idx;
                break;
            }
        }
    }
    let trimmed = &line[content_start..];
    let after_marker = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("• "))?;
    let depth = (indent_cols / 2).min(3) as u8;
    let (checked, text_part) = if let Some(rest) = after_marker
        .strip_prefix("[x] ")
        .or_else(|| after_marker.strip_prefix("[X] "))
    {
        (Some(true), rest)
    } else if let Some(rest) = after_marker.strip_prefix("[ ] ") {
        (Some(false), rest)
    } else {
        (None, after_marker)
    };
    Some(MdBulletItem {
        depth,
        checked,
        inlines: parse_inline_spans(text_part, fps),
    })
}

fn parse_ordered_item(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_start();
    let digits_len = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if digits_len == 0 {
        return None;
    }
    let rest = trimmed[digits_len..].strip_prefix(". ")?;
    let num = trimmed[..digits_len].parse::<usize>().ok()?;
    Some((num, rest))
}

fn parse_blockquote_line(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    trimmed
        .strip_prefix("> ")
        .or_else(|| (trimmed == ">").then_some(""))
}

/// Parses inline Markdown spans (`**bold**`, `*italic*`, `` `code` ``, `[label](url)`,
/// `@clip:<id>`, and timecodes) in a single UTF-8 char-boundary-safe pass, coalescing adjacent
/// plain text spans.
pub fn parse_inline_spans(line: &str, fps: u32) -> Vec<MdInline> {
    parse_inline_spans_impl(line, fps, false)
}

fn parse_inline_spans_impl(line: &str, fps: u32, bold: bool) -> Vec<MdInline> {
    if line.is_empty() {
        return Vec::new();
    }

    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut out: Vec<MdInline> = Vec::new();
    let mut plain_start = 0_usize;
    let mut i = 0_usize;

    while i < len {
        let b = bytes[i];
        if b >= 0x80 {
            i += line[i..].chars().next().map_or(1, char::len_utf8);
            continue;
        }

        match b {
            b'`' => {
                if let Some((code_text, next_i)) = try_parse_inline_code(line, i) {
                    push_plain_styled(&mut out, &line[plain_start..i], bold);
                    if bold {
                        out.push(MdInline::BoldCode(code_text.to_string()));
                    } else {
                        out.push(MdInline::Code(code_text.to_string()));
                    }
                    i = next_i;
                    plain_start = i;
                    continue;
                }
            }
            b'*' if !bold && i + 1 < len && bytes[i + 1] == b'*' => {
                if let Some((bold_text, next_i)) = try_parse_bold(line, i) {
                    push_plain_styled(&mut out, &line[plain_start..i], bold);
                    if bold_text.contains('`') || bold_text.contains("](") {
                        for nested in parse_inline_spans_impl(bold_text, fps, true) {
                            push_inline_coalescing(&mut out, nested);
                        }
                    } else {
                        push_inline_coalescing(&mut out, MdInline::Bold(bold_text.to_string()));
                    }
                    i = next_i;
                    plain_start = i;
                    continue;
                }
            }
            b'*' if !bold => {
                if let Some((italic_text, next_i)) = try_parse_italic(line, i) {
                    push_plain_styled(&mut out, &line[plain_start..i], bold);
                    out.push(MdInline::Italic(italic_text.to_string()));
                    i = next_i;
                    plain_start = i;
                    continue;
                }
            }
            b'@' => {
                if let Some((raw, clip_id, next_i)) = try_parse_clip_mention(line, i) {
                    push_plain_styled(&mut out, &line[plain_start..i], bold);
                    out.push(MdInline::ClipMention {
                        raw: raw.to_string(),
                        clip_id: clip_id.to_string(),
                    });
                    i = next_i;
                    plain_start = i;
                    continue;
                }
            }
            b'[' => {
                if let Some((label, url, next_i)) = try_parse_link(line, i) {
                    push_plain_styled(&mut out, &line[plain_start..i], bold);
                    out.push(MdInline::Link { label, url, bold });
                    i = next_i;
                    plain_start = i;
                    continue;
                }
                if let Some((display, seconds, next_i)) = try_parse_bracketed_timecode(line, i, fps)
                {
                    push_plain_styled(&mut out, &line[plain_start..i], bold);
                    out.push(MdInline::Timecode {
                        display: display.to_string(),
                        seconds,
                    });
                    i = next_i;
                    plain_start = i;
                    continue;
                }
            }
            b'0'..=b'9' => {
                if let Some((display, seconds, next_i)) =
                    try_parse_unbracketed_timecode(line, i, fps)
                {
                    push_plain_styled(&mut out, &line[plain_start..i], bold);
                    out.push(MdInline::Timecode {
                        display: display.to_string(),
                        seconds,
                    });
                    i = next_i;
                    plain_start = i;
                    continue;
                }
            }
            _ => {}
        }

        i += 1;
    }

    if plain_start < len {
        push_plain_styled(&mut out, &line[plain_start..len], bold);
    }

    out
}

fn push_inline_coalescing(out: &mut Vec<MdInline>, span: MdInline) {
    match (out.last_mut(), span) {
        (Some(MdInline::Text(prev)), MdInline::Text(next)) => prev.push_str(&next),
        (Some(MdInline::Bold(prev)), MdInline::Bold(next)) => prev.push_str(&next),
        (_, other) => out.push(other),
    }
}

fn push_plain_styled(out: &mut Vec<MdInline>, slice: &str, bold: bool) {
    if slice.is_empty() {
        return;
    }
    if bold {
        push_inline_coalescing(out, MdInline::Bold(slice.to_string()));
    } else {
        push_inline_coalescing(out, MdInline::Text(slice.to_string()));
    }
}

fn try_parse_inline_code(line: &str, start: usize) -> Option<(&str, usize)> {
    let bytes = line.as_bytes();
    let mut j = start + 1;
    while j < bytes.len() {
        match bytes[j] {
            b'\n' => return None,
            b'`' => {
                return (j > start + 1).then(|| (&line[start + 1..j], j + 1));
            }
            _ => j += 1,
        }
    }
    None
}

fn try_parse_bold(line: &str, start: usize) -> Option<(&str, usize)> {
    let bytes = line.as_bytes();
    let mut j = start + 2;
    while j + 1 < bytes.len() {
        if bytes[j] == b'\n' {
            return None;
        }
        if bytes[j] == b'`'
            && let Some((_, after_code)) = try_parse_inline_code(line, j)
        {
            j = after_code;
            continue;
        }
        if bytes[j] == b'*' && bytes[j + 1] == b'*' {
            let content = &line[start + 2..j];
            if !content.is_empty() && !content.trim().is_empty() {
                return Some((content, j + 2));
            }
            return None;
        }
        j += 1;
    }
    None
}

fn try_parse_italic(line: &str, start: usize) -> Option<(&str, usize)> {
    let bytes = line.as_bytes();
    let first = *bytes.get(start + 1)?;
    if first == b'*' || first.is_ascii_whitespace() {
        return None;
    }
    let mut j = start + 1;
    while j < bytes.len() {
        match bytes[j] {
            b'\n' => return None,
            b'*' => {
                if bytes.get(j + 1) == Some(&b'*') {
                    return None;
                }
                if j > start + 1 && !bytes[j - 1].is_ascii_whitespace() {
                    let content = &line[start + 1..j];
                    if !content.trim().is_empty() {
                        return Some((content, j + 1));
                    }
                }
                return None;
            }
            _ => j += 1,
        }
    }
    None
}

fn try_parse_link(line: &str, start: usize) -> Option<(String, String, usize)> {
    let bytes = line.as_bytes();
    let mut j = start + 1;
    let mut bracket_depth = 1_usize;
    let mut close_bracket = None;

    while j < bytes.len() {
        match bytes[j] {
            b'\n' => return None,
            b'[' => bracket_depth += 1,
            b']' => {
                bracket_depth -= 1;
                if bracket_depth == 0 {
                    close_bracket = Some(j);
                    break;
                }
            }
            _ => {}
        }
        j += 1;
    }

    let close_bracket = close_bracket?;
    if bytes.get(close_bracket + 1) != Some(&b'(') {
        return None;
    }

    let url_start = close_bracket + 2;
    let mut k = url_start;
    let mut paren_depth = 1_usize;
    let mut close_paren = None;

    while k < bytes.len() {
        match bytes[k] {
            b'\n' | b' ' | b'\t' => return None,
            b'(' => paren_depth += 1,
            b')' => {
                paren_depth -= 1;
                if paren_depth == 0 {
                    close_paren = Some(k);
                    break;
                }
            }
            _ => {}
        }
        k += 1;
    }

    let close_paren = close_paren?;
    let url = &line[url_start..close_paren];
    let valid_scheme = (url.starts_with("http://") && url.len() > "http://".len())
        || (url.starts_with("https://") && url.len() > "https://".len())
        || (url.starts_with("mailto:") && url.len() > "mailto:".len());
    if !valid_scheme {
        return None;
    }

    let raw_label = &line[start + 1..close_bracket];
    let clean_label: String = raw_label.chars().filter(|&c| c != '`').collect();
    if clean_label.trim().is_empty() {
        return None;
    }

    Some((clean_label, url.to_string(), close_paren + 1))
}

fn is_clip_id_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn try_parse_clip_mention(line: &str, start: usize) -> Option<(&str, &str, usize)> {
    let bytes = line.as_bytes();
    if start > 0 && bytes[start - 1].is_ascii_alphanumeric() {
        return None;
    }
    if !line[start..].starts_with("@clip:") {
        return None;
    }
    let id_start = start + 6;
    let mut end = id_start;
    while end < bytes.len() && is_clip_id_byte(bytes[end]) {
        end += 1;
    }
    if end == id_start {
        return None;
    }
    Some((&line[start..end], &line[id_start..end], end))
}

fn is_forbidden_tc_prefix(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b':')
}

fn is_forbidden_tc_suffix(bytes: &[u8], pos: usize) -> bool {
    let Some(&next) = bytes.get(pos) else {
        return false;
    };
    if next.is_ascii_alphanumeric() || matches!(next, b'/' | b':') {
        return true;
    }
    next == b'.' && bytes.get(pos + 1).is_some_and(u8::is_ascii_digit)
}

fn read_two_digits(bytes: &[u8], pos: usize) -> Option<u32> {
    let d0 = *bytes.get(pos)?;
    let d1 = *bytes.get(pos + 1)?;
    if d0.is_ascii_digit() && d1.is_ascii_digit() {
        Some(((d0 - b'0') as u32) * 10 + ((d1 - b'0') as u32))
    } else {
        None
    }
}

fn parse_timecode_core(line: &str, start: usize, fps: u32) -> Option<(f64, usize)> {
    let bytes = line.as_bytes();
    let max_ff = fps.max(24).max(60);
    let fps_f64 = fps.max(1) as f64;

    let p0 = read_two_digits(bytes, start)?;
    if bytes.get(start + 2) != Some(&b':') {
        return None;
    }
    let p1 = read_two_digits(bytes, start + 3)?;
    let pos = start + 5;

    if bytes.get(pos) == Some(&b':') {
        let p2 = read_two_digits(bytes, pos + 1)?;
        let pos3 = pos + 3;
        if bytes.get(pos3) == Some(&b':') {
            // 4-part HH:MM:SS:FF
            let p3 = read_two_digits(bytes, pos3 + 1)?;
            if p1 >= 60 || p2 >= 60 || p3 >= max_ff {
                return None;
            }
            let seconds =
                (p0 as f64) * 3600.0 + (p1 as f64) * 60.0 + (p2 as f64) + (p3 as f64 / fps_f64);
            return Some((seconds, pos3 + 3));
        }

        // 3-part MM:SS:FF
        if p1 >= 60 || p2 >= max_ff {
            return None;
        }
        let seconds = (p0 as f64) * 60.0 + (p1 as f64) + (p2 as f64 / fps_f64);
        return Some((seconds, pos3));
    }

    // 2-part MM:SS or MM:SS.d / MM:SS.dd / MM:SS.ddd
    if p1 >= 60 {
        return None;
    }
    if bytes.get(pos) == Some(&b'.') && bytes.get(pos + 1).is_some_and(u8::is_ascii_digit) {
        let frac_start = pos + 1;
        let mut frac_end = frac_start;
        while frac_end < bytes.len() && bytes[frac_end].is_ascii_digit() {
            frac_end += 1;
        }
        let frac_len = frac_end - frac_start;
        if !(1..=3).contains(&frac_len) {
            return None;
        }
        let mut frac_val = 0_u32;
        for &d in &bytes[frac_start..frac_end] {
            frac_val = frac_val * 10 + (d - b'0') as u32;
        }
        let scale = match frac_len {
            1 => 10.0,
            2 => 100.0,
            _ => 1000.0,
        };
        let seconds = (p0 as f64) * 60.0 + (p1 as f64) + (frac_val as f64 / scale);
        return Some((seconds, frac_end));
    }

    let seconds = (p0 as f64) * 60.0 + (p1 as f64);
    Some((seconds, pos))
}

fn try_parse_bracketed_timecode(line: &str, start: usize, fps: u32) -> Option<(&str, f64, usize)> {
    let bytes = line.as_bytes();
    if start > 0 && is_forbidden_tc_prefix(bytes[start - 1]) {
        return None;
    }
    let (seconds, tc_end) = parse_timecode_core(line, start + 1, fps)?;
    if bytes.get(tc_end) != Some(&b']') {
        return None;
    }
    Some((&line[start + 1..tc_end], seconds, tc_end + 1))
}

fn try_parse_unbracketed_timecode(
    line: &str,
    start: usize,
    fps: u32,
) -> Option<(&str, f64, usize)> {
    let bytes = line.as_bytes();
    if start > 0 && is_forbidden_tc_prefix(bytes[start - 1]) {
        return None;
    }
    let (seconds, tc_end) = parse_timecode_core(line, start, fps)?;
    if is_forbidden_tc_suffix(bytes, tc_end) {
        return None;
    }
    Some((&line[start..tc_end], seconds, tc_end))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-6,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn parses_all_block_types_and_merges_paragraphs() {
        let md = "\
# Main Summary
## Section Details
### Fine Point

First paragraph line 1
First paragraph line 2

- Bullet dash
* Bullet star
• Bullet dot

1. First step
2. Second step

> Keep natural pacing
> across cuts

```rust
let x = 1;
```";

        let blocks = parse_assistant_markdown(md, 30);
        assert_eq!(
            blocks,
            vec![
                MdBlock::Heading {
                    level: 1,
                    inlines: vec![MdInline::Text("Main Summary".into())],
                },
                MdBlock::Heading {
                    level: 2,
                    inlines: vec![MdInline::Text("Section Details".into())],
                },
                MdBlock::Heading {
                    level: 3,
                    inlines: vec![MdInline::Text("Fine Point".into())],
                },
                MdBlock::Paragraph(vec![MdInline::Text(
                    "First paragraph line 1\nFirst paragraph line 2".into()
                )]),
                MdBlock::BulletList(vec![
                    MdBulletItem {
                        depth: 0,
                        checked: None,
                        inlines: vec![MdInline::Text("Bullet dash".into())],
                    },
                    MdBulletItem {
                        depth: 0,
                        checked: None,
                        inlines: vec![MdInline::Text("Bullet star".into())],
                    },
                    MdBulletItem {
                        depth: 0,
                        checked: None,
                        inlines: vec![MdInline::Text("Bullet dot".into())],
                    },
                ]),
                MdBlock::OrderedList(vec![
                    (1, vec![MdInline::Text("First step".into())]),
                    (2, vec![MdInline::Text("Second step".into())]),
                ]),
                MdBlock::Blockquote(vec![MdInline::Text(
                    "Keep natural pacing\nacross cuts".into()
                )]),
                MdBlock::CodeBlock {
                    language: Some("rust".into()),
                    code: "let x = 1;".into(),
                },
            ]
        );
    }

    #[test]
    fn gracefully_closes_unclosed_code_fence_while_streaming() {
        let md = "Running command:\n```bash\nviva clip trim --at 00:12";
        let blocks = parse_assistant_markdown(md, 30);
        assert_eq!(
            blocks,
            vec![
                MdBlock::Paragraph(vec![MdInline::Text("Running command:".into())]),
                MdBlock::CodeBlock {
                    language: Some("bash".into()),
                    code: "viva clip trim --at 00:12".into(),
                },
            ]
        );
    }

    #[test]
    fn parses_bold_inline_code_and_clip_mentions() {
        let spans = parse_inline_spans(
            "Applied **film grain** (`grain=0.25`) on @clip:shot-a and @clip:b_roll_02.",
            30,
        );
        assert_eq!(
            spans,
            vec![
                MdInline::Text("Applied ".into()),
                MdInline::Bold("film grain".into()),
                MdInline::Text(" (".into()),
                MdInline::Code("grain=0.25".into()),
                MdInline::Text(") on ".into()),
                MdInline::ClipMention {
                    raw: "@clip:shot-a".into(),
                    clip_id: "shot-a".into(),
                },
                MdInline::Text(" and ".into()),
                MdInline::ClipMention {
                    raw: "@clip:b_roll_02".into(),
                    clip_id: "b_roll_02".into(),
                },
                MdInline::Text(".".into()),
            ]
        );
    }

    #[test]
    fn parses_timecode_formats_accurately_at_30fps() {
        let spans = parse_inline_spans("Check 00:12, [01:05.5], 00:01:06, and 00:00:01:15.", 30);
        let tcs: Vec<(&str, f64)> = spans
            .iter()
            .filter_map(|s| match s {
                MdInline::Timecode { display, seconds } => Some((display.as_str(), *seconds)),
                _ => None,
            })
            .collect();

        assert_eq!(tcs.len(), 4);
        assert_eq!(tcs[0].0, "00:12");
        assert_close(tcs[0].1, 12.0);
        assert_eq!(tcs[1].0, "01:05.5");
        assert_close(tcs[1].1, 65.5);
        assert_eq!(tcs[2].0, "00:01:06");
        assert_close(tcs[2].1, 1.2);
        assert_eq!(tcs[3].0, "00:00:01:15");
        assert_close(tcs[3].1, 1.5);
    }

    #[test]
    fn rejects_aspect_ratios_urls_and_invalid_timecodes() {
        let line = "Keep 16:9, 9:16, 4:3, and 21:9 aspect ratios; see https://example.com:8080/a or http://127.0.0.1:8080 and 00:60 or 00:12:99 or 00:01:02:03:04.";
        let spans = parse_inline_spans(line, 30);
        assert_eq!(spans, vec![MdInline::Text(line.to_string())]);
    }

    #[test]
    fn handles_cjk_utf8_boundaries_safely() {
        let line =
            "建议在00:12和[01:05.5]处微调@clip:shot-a，保留**柔和颗粒**和`lut=rec709`，输出16:9。";
        let spans = parse_inline_spans(line, 30);
        assert_eq!(
            spans,
            vec![
                MdInline::Text("建议在".into()),
                MdInline::Timecode {
                    display: "00:12".into(),
                    seconds: 12.0,
                },
                MdInline::Text("和".into()),
                MdInline::Timecode {
                    display: "01:05.5".into(),
                    seconds: 65.5,
                },
                MdInline::Text("处微调".into()),
                MdInline::ClipMention {
                    raw: "@clip:shot-a".into(),
                    clip_id: "shot-a".into(),
                },
                MdInline::Text("，保留".into()),
                MdInline::Bold("柔和颗粒".into()),
                MdInline::Text("和".into()),
                MdInline::Code("lut=rec709".into()),
                MdInline::Text("，输出16:9。".into()),
            ]
        );
    }

    #[test]
    fn plain_text_coalesces_into_single_span_fast_path() {
        let text = "Completed edit pass #01: trimmed silence, balanced voiceover loudness, and verified safe zones.";
        let blocks = parse_assistant_markdown(text, 30);
        assert_eq!(
            blocks,
            vec![MdBlock::Paragraph(vec![MdInline::Text(text.to_string())])]
        );
    }

    #[test]
    fn handles_bracketed_ranges_fractional_and_streaming_edge_cases() {
        // Bracketed single timecode and range inside brackets
        let spans = parse_inline_spans("Trim [00:12] and [00:24 - 01:05.25] at 24fps 00:01:12", 24);
        let tcs: Vec<(&str, f64)> = spans
            .iter()
            .filter_map(|s| match s {
                MdInline::Timecode { display, seconds } => Some((display.as_str(), *seconds)),
                _ => None,
            })
            .collect();
        assert_eq!(tcs.len(), 4);
        assert_eq!(tcs[0].0, "00:12");
        assert_close(tcs[0].1, 12.0);
        assert_eq!(tcs[1].0, "00:24");
        assert_close(tcs[1].1, 24.0);
        assert_eq!(tcs[2].0, "01:05.25");
        assert_close(tcs[2].1, 65.25);
        assert_eq!(tcs[3].0, "00:01:12");
        assert_close(tcs[3].1, 1.5);

        // Unclosed inline streaming markers stay plain text without panicking
        let streaming = "Working on **bold and `code and @clip: ";
        assert_eq!(
            parse_inline_spans(streaming, 30),
            vec![MdInline::Text(streaming.to_string())]
        );

        // Timecodes inside inline code and email-like @clip mentions are not extracted
        let protected = "Run `seek 00:12` or contact user@clip:shot-a at path/00:12/file v00:12 00:12x 3.00:12.";
        assert_eq!(
            parse_inline_spans(protected, 30),
            vec![
                MdInline::Text("Run ".into()),
                MdInline::Code("seek 00:12".into()),
                MdInline::Text(
                    " or contact user@clip:shot-a at path/00:12/file v00:12 00:12x 3.00:12.".into()
                ),
            ]
        );
    }

    #[test]
    fn parses_inline_links_inside_headings_lists_and_blockquotes() {
        let md = "\
## Pacing at 00:12

- Cut @clip:intro_01 at [00:01:06]
1. Boost **dialogue** near 00:00:01:15

> Check `audio_gain` on @clip:vo-main";

        let blocks = parse_assistant_markdown(md, 30);
        assert_eq!(blocks.len(), 4);
        assert!(matches!(
            &blocks[0],
            MdBlock::Heading { level: 2, inlines }
                if matches!(inlines.last(), Some(MdInline::Timecode { display, .. }) if display == "00:12")
        ));
        assert!(matches!(
            &blocks[1],
            MdBlock::BulletList(items) if items.len() == 1 && items[0].inlines.iter().any(|i| matches!(i, MdInline::ClipMention { clip_id, .. } if clip_id == "intro_01"))
        ));
        assert!(matches!(
            &blocks[2],
            MdBlock::OrderedList(items) if items.len() == 1 && items[0].0 == 1 && items[0].1.iter().any(|i| matches!(i, MdInline::Bold(b) if b == "dialogue"))
        ));
        assert!(matches!(
            &blocks[3],
            MdBlock::Blockquote(inlines) if inlines.iter().any(|i| matches!(i, MdInline::Code(c) if c == "audio_gain"))
        ));
    }

    #[test]
    fn parses_gfm_tables_with_alignments_and_inline_pipes() {
        let md = "\
| 维度 | 现状 | 指标 |
| :--- | :---: | ---: |
| 语言 | `Rust | GPUI` | **99%** |
| 协议 | ACP v1 | 46 |";

        let blocks = parse_assistant_markdown(md, 30);
        assert_eq!(
            blocks,
            vec![MdBlock::Table {
                headers: vec![
                    vec![MdInline::Text("维度".into())],
                    vec![MdInline::Text("现状".into())],
                    vec![MdInline::Text("指标".into())],
                ],
                alignments: vec![
                    MdTableAlign::Left,
                    MdTableAlign::Center,
                    MdTableAlign::Right,
                ],
                rows: vec![
                    vec![
                        vec![MdInline::Text("语言".into())],
                        vec![MdInline::Code("Rust | GPUI".into())],
                        vec![MdInline::Bold("99%".into())],
                    ],
                    vec![
                        vec![MdInline::Text("协议".into())],
                        vec![MdInline::Text("ACP v1".into())],
                        vec![MdInline::Text("46".into())],
                    ],
                ],
            }]
        );
    }

    #[test]
    fn parses_horizontal_rules_nested_bullets_and_task_lists() {
        let md = "\
Intro line
---
***
___
- Top item
  - Nested depth 1
    - Nested depth 2
\t\t\t- Clamped depth 3
- [x] Completed task
- [X] Uppercase completed
- [ ] Pending task";

        let blocks = parse_assistant_markdown(md, 30);
        assert_eq!(blocks.len(), 5);
        assert_eq!(blocks[1], MdBlock::HorizontalRule);
        assert_eq!(blocks[2], MdBlock::HorizontalRule);
        assert_eq!(blocks[3], MdBlock::HorizontalRule);
        let MdBlock::BulletList(items) = &blocks[4] else {
            panic!("expected BulletList, got {:?}", blocks[4]);
        };
        assert_eq!(items.len(), 7);
        assert_eq!((items[0].depth, items[0].checked), (0, None));
        assert_eq!((items[1].depth, items[1].checked), (1, None));
        assert_eq!((items[2].depth, items[2].checked), (2, None));
        assert_eq!((items[3].depth, items[3].checked), (3, None));
        assert_eq!((items[4].depth, items[4].checked), (0, Some(true)));
        assert_eq!((items[5].depth, items[5].checked), (0, Some(true)));
        assert_eq!((items[6].depth, items[6].checked), (0, Some(false)));
    }

    #[test]
    fn parses_italic_bold_code_and_nested_bold_links_like_singee_summary() {
        let s1 = parse_inline_spans(
            "仓库 **`zzqDeco/singee`（v0.8.0）** 是 *本地优先* 工具。",
            30,
        );
        assert_eq!(
            s1,
            vec![
                MdInline::Text("仓库 ".into()),
                MdInline::BoldCode("zzqDeco/singee".into()),
                MdInline::Bold("（v0.8.0）".into()),
                MdInline::Text(" 是 ".into()),
                MdInline::Italic("本地优先".into()),
                MdInline::Text(" 工具。".into()),
            ]
        );

        let s2 = parse_inline_spans(
            "参考 **[Singee (`github.com/zzqDeco/singee`)](https://github.com/zzqDeco/singee)** 和 [Rust](https://en.wikipedia.org/wiki/Rust_(programming_language))。",
            30,
        );
        assert_eq!(
            s2,
            vec![
                MdInline::Text("参考 ".into()),
                MdInline::Link {
                    label: "Singee (github.com/zzqDeco/singee)".into(),
                    url: "https://github.com/zzqDeco/singee".into(),
                    bold: true,
                },
                MdInline::Text(" 和 ".into()),
                MdInline::Link {
                    label: "Rust".into(),
                    url: "https://en.wikipedia.org/wiki/Rust_(programming_language)".into(),
                    bold: false,
                },
                MdInline::Text("。".into()),
            ]
        );

        // False-positive guards: math multiplication and unsafe URL schemes stay plain text
        let safe = parse_inline_spans(
            "2 * 3 * 4 and [bad](javascript:alert(1)) and * spaced *",
            30,
        );
        assert_eq!(
            safe,
            vec![MdInline::Text(
                "2 * 3 * 4 and [bad](javascript:alert(1)) and * spaced *".into()
            )]
        );
    }
}
