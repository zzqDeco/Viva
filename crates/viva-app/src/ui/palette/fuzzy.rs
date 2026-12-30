//! Unicode-safe fuzzy matching and ranking for the Viva command palette and composer completions.

/// Result of matching a query string against a single candidate field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuzzyMatch {
    /// Higher is better. Exact/prefix/word-boundary matches score highest.
    pub score: i32,
    /// Character indices (0-based Unicode scalar positions, not byte offsets) matched in the target.
    pub matched_indices: Vec<usize>,
}

const SCORE_EXACT: i32 = 10_000;
const SCORE_PREFIX: i32 = 5_000;
const SCORE_SUBSTRING: i32 = 2_000;
const SCORE_CHAR_MATCH: i32 = 120;
const SCORE_CONSECUTIVE: i32 = 180;
const SCORE_WORD_BOUNDARY: i32 = 220;
const SCORE_FIRST_CHAR: i32 = 300;
const PENALTY_GAP_START: i32 = -25;
const PENALTY_GAP_STEP: i32 = -8;
const PENALTY_LENGTH_PER_CHAR: i32 = -2;

fn is_word_separator(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '-' | '_' | '.' | '/' | ':' | '(' | ')' | '[' | ']' | '@'
        )
}

/// Computes a Unicode/CJK-safe fuzzy match of `query` against `target`.
///
/// Returns `None` if not every non-whitespace character of `query` appears in order in `target`.
/// An empty (or whitespace-only) query matches every target with score `0` and no highlights.
pub fn fuzzy_match(query: &str, target: &str) -> Option<FuzzyMatch> {
    let q_trimmed = query.trim();
    if q_trimmed.is_empty() {
        return Some(FuzzyMatch {
            score: 0,
            matched_indices: Vec::new(),
        });
    }

    let q_chars: Vec<char> = q_trimmed
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(|c| c.to_lowercase())
        .collect();
    if q_chars.is_empty() {
        return Some(FuzzyMatch {
            score: 0,
            matched_indices: Vec::new(),
        });
    }

    // Build lowercased target chars paired with their original scalar index.
    let mut t_orig_indices = Vec::new();
    let mut t_lower = Vec::new();
    let mut t_is_boundary = Vec::new();
    let mut prev_sep = true;
    let mut prev_lower = false;

    for (orig_idx, ch) in target.chars().enumerate() {
        let is_upper = ch.is_uppercase();
        let sep = is_word_separator(ch);
        let boundary = prev_sep || (is_upper && prev_lower);
        for lc in ch.to_lowercase() {
            t_orig_indices.push(orig_idx);
            t_lower.push(lc);
            t_is_boundary.push(boundary);
        }
        prev_sep = sep;
        prev_lower = ch.is_lowercase();
    }

    if q_chars.len() > t_lower.len() {
        return None;
    }

    // Fast path: exact match (case-insensitive).
    if t_lower == q_chars {
        let mut indices: Vec<usize> = t_orig_indices.clone();
        indices.dedup();
        return Some(FuzzyMatch {
            score: SCORE_EXACT,
            matched_indices: indices,
        });
    }

    // Fast path: prefix match.
    if t_lower.starts_with(&q_chars) {
        let mut indices: Vec<usize> = t_orig_indices[..q_chars.len()].to_vec();
        indices.dedup();
        let len_penalty = (t_lower.len().saturating_sub(q_chars.len()) as i32) * 3;
        return Some(FuzzyMatch {
            score: SCORE_PREFIX + SCORE_FIRST_CHAR - len_penalty,
            matched_indices: indices,
        });
    }

    // Check contiguous substring match (including word-boundary bonus).
    let mut best_substr: Option<(usize, i32)> = None;
    for start in 0..=(t_lower.len() - q_chars.len()) {
        if t_lower[start..start + q_chars.len()] == q_chars[..] {
            let mut s = SCORE_SUBSTRING - (start as i32) * 4;
            if t_is_boundary[start] {
                s += SCORE_WORD_BOUNDARY * 2;
            }
            s += (t_lower.len().saturating_sub(q_chars.len()) as i32) * PENALTY_LENGTH_PER_CHAR;
            if best_substr.is_none_or(|(_, prev)| s > prev) {
                best_substr = Some((start, s));
            }
        }
    }
    if let Some((start, score)) = best_substr {
        let mut indices: Vec<usize> = t_orig_indices[start..start + q_chars.len()].to_vec();
        indices.dedup();
        return Some(FuzzyMatch {
            score,
            matched_indices: indices,
        });
    }

    // Subsequence greedy match preferring word boundaries and consecutive runs.
    let mut matched = Vec::with_capacity(q_chars.len());
    let mut ti = 0;
    let mut score = 0;
    let mut prev_match_idx: Option<usize> = None;

    for &qc in &q_chars {
        let mut found: Option<usize> = None;
        let mut fallback: Option<usize> = None;
        for (i, &tc) in t_lower.iter().enumerate().skip(ti) {
            if tc == qc {
                if fallback.is_none() {
                    fallback = Some(i);
                }
                if prev_match_idx.is_some_and(|p| i == p + 1) || t_is_boundary[i] {
                    found = Some(i);
                    break;
                }
            }
        }
        let idx = found.or(fallback)?;
        score += SCORE_CHAR_MATCH;
        if idx == 0 {
            score += SCORE_FIRST_CHAR;
        }
        if t_is_boundary[idx] {
            score += SCORE_WORD_BOUNDARY;
        }
        if let Some(prev) = prev_match_idx {
            let gap = idx.saturating_sub(prev + 1);
            if gap == 0 {
                score += SCORE_CONSECUTIVE;
            } else {
                score += PENALTY_GAP_START + (gap as i32) * PENALTY_GAP_STEP;
            }
        } else {
            score -= (idx as i32) * 3;
        }
        matched.push(t_orig_indices[idx]);
        prev_match_idx = Some(idx);
        ti = idx + 1;
    }

    matched.dedup();
    score += (t_lower.len() as i32) * PENALTY_LENGTH_PER_CHAR;

    Some(FuzzyMatch {
        score,
        matched_indices: matched,
    })
}

/// Scores a multi-field candidate (title, id, subtitle, keywords) and returns the best score plus
/// highlight indices mapped to `title` (when the match came from the title).
pub fn fuzzy_match_entry(
    query: &str,
    title: &str,
    id: &str,
    subtitle: Option<&str>,
    keywords: &[String],
) -> Option<FuzzyMatch> {
    let q_trimmed = query.trim();
    if q_trimmed.is_empty() {
        return Some(FuzzyMatch {
            score: 0,
            matched_indices: Vec::new(),
        });
    }

    // Multi-token AND query (e.g. "blur color" or "remove pause"): every token must match
    // somewhere across the combined searchable fields.
    let tokens: Vec<&str> = q_trimmed.split_whitespace().collect();
    if tokens.len() > 1 {
        let mut total_score = 0;
        let mut title_indices = Vec::new();
        for tok in tokens {
            let m = fuzzy_match_single_token(tok, title, id, subtitle, keywords)?;
            total_score += m.score;
            title_indices.extend(m.matched_indices);
        }
        title_indices.sort_unstable();
        title_indices.dedup();
        return Some(FuzzyMatch {
            score: total_score / 2,
            matched_indices: title_indices,
        });
    }

    fuzzy_match_single_token(q_trimmed, title, id, subtitle, keywords)
}

fn fuzzy_match_single_token(
    token: &str,
    title: &str,
    id: &str,
    subtitle: Option<&str>,
    keywords: &[String],
) -> Option<FuzzyMatch> {
    let title_match = fuzzy_match(token, title);
    let mut best_score: Option<i32> = title_match.as_ref().map(|m| m.score + 400);
    let best_indices = title_match
        .as_ref()
        .map(|m| m.matched_indices.clone())
        .unwrap_or_default();

    if let Some(m) = fuzzy_match(token, id) {
        let s = m.score + 120;
        best_score = Some(best_score.map_or(s, |prev| prev.max(s)));
    }

    if let Some(sub) = subtitle
        && let Some(m) = fuzzy_match(token, sub)
    {
        let s = m.score - 200;
        best_score = Some(best_score.map_or(s, |prev| prev.max(s)));
    }

    for kw in keywords {
        if let Some(m) = fuzzy_match(token, kw) {
            let s = m.score - 80;
            best_score = Some(best_score.map_or(s, |prev| prev.max(s)));
        }
    }

    best_score.map(|score| FuzzyMatch {
        score,
        matched_indices: best_indices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_query_matches_with_zero_score() {
        let m = fuzzy_match("", "Gaussian Blur").expect("empty matches");
        assert_eq!(m.score, 0);
        assert!(m.matched_indices.is_empty());
    }

    #[test]
    fn exact_beats_prefix_beats_substring_beats_subsequence() {
        let exact = fuzzy_match("blur", "blur").unwrap().score;
        let prefix = fuzzy_match("blur", "Blur Effect").unwrap().score;
        let substr = fuzzy_match("blur", "Gaussian Blur").unwrap().score;
        let subseq = fuzzy_match("blur", "Box Level Ultra Red").unwrap().score;
        assert!(exact > prefix, "exact={exact} prefix={prefix}");
        assert!(prefix > substr, "prefix={prefix} substr={substr}");
        assert!(substr > subseq, "substr={substr} subseq={subseq}");
    }

    #[test]
    fn supports_camel_case_and_cjk() {
        let camel = fuzzy_match("gb", "GaussianBlur").expect("camel case match");
        assert_eq!(camel.matched_indices, vec![0, 8]);

        let cjk = fuzzy_match("高斯", "高斯模糊特效").expect("cjk match");
        assert_eq!(cjk.matched_indices, vec![0, 1]);
    }

    #[test]
    fn non_matching_returns_none() {
        assert!(fuzzy_match("xyz", "Gaussian Blur").is_none());
    }

    #[test]
    fn multi_token_query_matches_across_fields() {
        let kw = vec!["color".to_string(), "grade".to_string()];
        let m = fuzzy_match_entry(
            "lut grade",
            "Apply Color LUT",
            "builtin.apply-color-lut@1",
            None,
            &kw,
        )
        .expect("multi-token matches");
        assert!(m.score > 0);
        assert!(!m.matched_indices.is_empty());
    }
}
