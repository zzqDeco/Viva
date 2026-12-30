//! Composer `@` mention and `/` slash command trigger parsing and completion helpers.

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

/// Formats the outgoing prompt with attached context chips prepended as a structured header.
pub fn compose_prompt_with_context(prompt: &str, chips: &[ContextChipItem]) -> String {
    if chips.is_empty() {
        return prompt.to_string();
    }
    let refs: Vec<String> = chips.iter().map(|c| c.reference.clone()).collect();
    format!("[Context: {}]\n{}", refs.join(", "), prompt)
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
}
