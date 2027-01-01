//! Pure, single-pass, UTF-8-safe Markdown and timecode/clip-mention parser for assistant chat
//! messages.
//!
//! Designed for 120Hz streaming render loops: zero regex, zero backtracking, minimal allocations,
//! and strict false-positive guards so aspect ratios (`16:9`, `9:16`, `4:3`, `21:9`) and URLs
//! (`https://example.com:8080/a`) are never misparsed as timecodes.

/// Inline span inside a parsed Markdown block.
#[derive(Debug, Clone, PartialEq)]
pub enum MdInline {
    Text(String),
    Bold(String),
    Code(String),
    Timecode { display: String, seconds: f64 },
    ClipMention { raw: String, clip_id: String },
}

/// Top-level Markdown block rendered inside an assistant chat message.
#[derive(Debug, Clone, PartialEq)]
pub enum MdBlock {
    Heading {
        level: u8,
        inlines: Vec<MdInline>,
    },
    Paragraph(Vec<MdInline>),
    BulletList(Vec<Vec<MdInline>>),
    OrderedList(Vec<(usize, Vec<MdInline>)>),
    CodeBlock {
        language: Option<String>,
        code: String,
    },
    Blockquote(Vec<MdInline>),
}

enum OpenBlock<'a> {
    None,
    ParagraphSingle(&'a str),
    ParagraphMulti(String),
    BulletList(Vec<Vec<MdInline>>),
    OrderedList(Vec<(usize, Vec<MdInline>)>),
    BlockquoteSingle(&'a str),
    BlockquoteMulti(String),
    CodeBlock {
        fence_len: usize,
        language: Option<String>,
        code: String,
        has_lines: bool,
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

    let mut blocks = Vec::new();
    let mut open = OpenBlock::None;

    for line in text.lines() {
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
            continue;
        }

        if line.trim().is_empty() {
            flush_open(&mut open, &mut blocks, fps);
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
            continue;
        }

        if let Some((level, content)) = parse_heading(line) {
            flush_open(&mut open, &mut blocks, fps);
            blocks.push(MdBlock::Heading {
                level,
                inlines: parse_inline_spans(content, fps),
            });
            continue;
        }

        if let Some(item_text) = parse_bullet_item(line) {
            let parsed = parse_inline_spans(item_text, fps);
            match &mut open {
                OpenBlock::BulletList(items) => items.push(parsed),
                _ => {
                    flush_open(&mut open, &mut blocks, fps);
                    open = OpenBlock::BulletList(vec![parsed]);
                }
            }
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
    }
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

fn parse_bullet_item(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("• "))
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

/// Parses inline Markdown spans (`**bold**`, `` `code` ``, `@clip:<id>`, and timecodes) in a
/// single UTF-8 char-boundary-safe pass, coalescing adjacent plain text spans.
pub fn parse_inline_spans(line: &str, fps: u32) -> Vec<MdInline> {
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
                    push_plain(&mut out, &line[plain_start..i]);
                    out.push(MdInline::Code(code_text.to_string()));
                    i = next_i;
                    plain_start = i;
                    continue;
                }
            }
            b'*' if i + 1 < len && bytes[i + 1] == b'*' => {
                if let Some((bold_text, next_i)) = try_parse_bold(line, i) {
                    push_plain(&mut out, &line[plain_start..i]);
                    out.push(MdInline::Bold(bold_text.to_string()));
                    i = next_i;
                    plain_start = i;
                    continue;
                }
            }
            b'@' => {
                if let Some((raw, clip_id, next_i)) = try_parse_clip_mention(line, i) {
                    push_plain(&mut out, &line[plain_start..i]);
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
                if let Some((display, seconds, next_i)) = try_parse_bracketed_timecode(line, i, fps)
                {
                    push_plain(&mut out, &line[plain_start..i]);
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
                    push_plain(&mut out, &line[plain_start..i]);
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
        push_plain(&mut out, &line[plain_start..len]);
    }

    out
}

fn push_plain(out: &mut Vec<MdInline>, slice: &str) {
    if slice.is_empty() {
        return;
    }
    if let Some(MdInline::Text(prev)) = out.last_mut() {
        prev.push_str(slice);
    } else {
        out.push(MdInline::Text(slice.to_string()));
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
                    vec![MdInline::Text("Bullet dash".into())],
                    vec![MdInline::Text("Bullet star".into())],
                    vec![MdInline::Text("Bullet dot".into())],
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
            MdBlock::BulletList(items) if items.len() == 1 && items[0].iter().any(|i| matches!(i, MdInline::ClipMention { clip_id, .. } if clip_id == "intro_01"))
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
}
