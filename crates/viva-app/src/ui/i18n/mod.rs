//! Runtime localization helpers built on `rust-i18n` (`_version: 2`, `en` default + `zh-CN`).
//!
//! Conventions:
//! - Keep all strings in `crates/viva-app/locales/<area>.yml` with `_version: 2`.
//! - Key format: `<area>.<section>.<key>` (shared strings live in `common.yml`).
//! - Interpolation uses `%{name}` in YAML and `t!("area.section.key", name = value)` in Rust.
//! - Plurals use explicit `.one` / `.other` keys:
//!   `if count == 1 { t!("area.item.one", count = count) } else { t!("area.item.other", count = count) }`.
//! - Always evaluate `t!` during `render` rather than caching translated strings on state structs,
//!   and call `cx.notify()` / `window.refresh()` after [`set_locale`] or [`toggle_locale`].

use std::fmt;

/// Default fallback locale for Viva.
pub const DEFAULT_LOCALE: &str = "en";

/// All locales bundled in `crates/viva-app/locales/*.yml`.
pub const SUPPORTED_LOCALES: &[&str] = &["en", "zh-CN"];

/// Supported application UI locales.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AppLocale {
    /// English (default).
    #[default]
    En,
    /// Simplified Chinese (`zh-CN`).
    ZhCn,
}

impl AppLocale {
    /// Canonical BCP-47 locale tag matching `rust-i18n` YAML keys.
    pub const fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::ZhCn => "zh-CN",
        }
    }

    /// Native human-readable label for locale switchers.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::ZhCn => "中文",
        }
    }

    /// Parse a BCP-47 or POSIX locale tag into a supported [`AppLocale`].
    ///
    /// Returns [`AppLocale::ZhCn`] for Chinese tags (`zh`, `zh-CN`, `zh-Hans`, `zh_CN`, etc.)
    /// and falls back to [`AppLocale::En`] for everything else.
    pub fn from_code(raw: &str) -> Self {
        let normalized = raw.trim().to_ascii_lowercase().replace('_', "-");
        // Strip encoding/modifier suffixes such as `.UTF-8` or `@calendar=...`.
        let tag = normalized
            .split(['.', '@'])
            .next()
            .unwrap_or_default()
            .trim();
        if tag == "zh" || tag.starts_with("zh-") {
            Self::ZhCn
        } else {
            Self::En
        }
    }

    /// Cycle to the other supported locale (useful for UI toggles).
    pub const fn next(self) -> Self {
        match self {
            Self::En => Self::ZhCn,
            Self::ZhCn => Self::En,
        }
    }
}

impl fmt::Display for AppLocale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// Detect the preferred UI locale for this process.
///
/// Precedence:
/// 1. `VIVA_LOCALE` environment variable (explicit override for debugging/snapshots).
/// 2. macOS preferred languages (`CFLocaleCopyPreferredLanguages` via `viva-apple-sys`, first matching tag).
/// 3. POSIX locale env vars (`LC_ALL`, `LC_MESSAGES`, `LANG`).
/// 4. [`AppLocale::En`] fallback.
pub fn detect_system_locale() -> AppLocale {
    if let Ok(explicit) = std::env::var("VIVA_LOCALE")
        && !explicit.trim().is_empty()
    {
        return AppLocale::from_code(&explicit);
    }

    #[cfg(target_os = "macos")]
    if let Some(detected) = detect_macos_preferred_locale() {
        return detected;
    }

    for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(val) = std::env::var(key)
            && !val.trim().is_empty()
        {
            return AppLocale::from_code(&val);
        }
    }

    AppLocale::En
}

#[cfg(target_os = "macos")]
fn detect_macos_preferred_locale() -> Option<AppLocale> {
    let languages = viva_apple_sys::preferred_languages();
    pick_preferred_locale(&languages)
}

/// Pick the first supported [`AppLocale`] from an ordered slice of BCP-47 / POSIX language tags.
pub fn pick_preferred_locale<S: AsRef<str>>(languages: &[S]) -> Option<AppLocale> {
    for raw in languages {
        let tag = raw.as_ref().trim();
        if tag.is_empty() {
            continue;
        }
        let lower = tag.to_ascii_lowercase();
        if lower == "zh" || lower.starts_with("zh-") || lower.starts_with("zh_") {
            return Some(AppLocale::ZhCn);
        }
        if lower == "en" || lower.starts_with("en-") || lower.starts_with("en_") {
            return Some(AppLocale::En);
        }
    }
    None
}

/// Parse the stdout of `defaults read -g AppleLanguages` into the first supported locale.
pub fn parse_apple_languages(raw: &str) -> Option<AppLocale> {
    let tags: Vec<&str> = raw
        .lines()
        .map(|line| {
            line.trim()
                .trim_matches([',', '(', ')'])
                .trim()
                .trim_matches('"')
                .trim()
        })
        .filter(|tag| !tag.is_empty())
        .collect();
    pick_preferred_locale(&tags)
}

/// Detect the system locale and apply it to `rust-i18n`. Call once at app startup.
pub fn init_locale() -> AppLocale {
    let locale = detect_system_locale();
    set_locale(locale);
    locale
}

/// Return the currently active `rust-i18n` locale.
pub fn current_locale() -> AppLocale {
    AppLocale::from_code(&rust_i18n::locale())
}

/// Switch the active `rust-i18n` locale at runtime.
///
/// Callers in GPUI views should follow this with `cx.notify()` / `window.refresh()`
/// so visible elements re-evaluate `t!` on the next frame.
pub fn set_locale(locale: AppLocale) {
    rust_i18n::set_locale(locale.code());
}

/// Parse a locale code string and switch the active `rust-i18n` locale.
pub fn set_locale_code(code: &str) -> AppLocale {
    let locale = AppLocale::from_code(code);
    set_locale(locale);
    locale
}

/// Toggle between English (`en`) and Simplified Chinese (`zh-CN`), returning the new locale.
pub fn toggle_locale() -> AppLocale {
    let next = current_locale().next();
    set_locale(next);
    next
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_i18n::t;

    #[test]
    fn from_code_parses_chinese_and_english_variants() {
        assert_eq!(AppLocale::from_code("en"), AppLocale::En);
        assert_eq!(AppLocale::from_code("en-US"), AppLocale::En);
        assert_eq!(AppLocale::from_code("en_GB.UTF-8"), AppLocale::En);
        assert_eq!(AppLocale::from_code("zh"), AppLocale::ZhCn);
        assert_eq!(AppLocale::from_code("zh-CN"), AppLocale::ZhCn);
        assert_eq!(AppLocale::from_code("zh-Hans-CN"), AppLocale::ZhCn);
        assert_eq!(AppLocale::from_code("zh_CN.UTF-8"), AppLocale::ZhCn);
        assert_eq!(AppLocale::from_code("fr-FR"), AppLocale::En);
        assert_eq!(AppLocale::from_code(""), AppLocale::En);
    }

    #[test]
    fn parse_apple_languages_extracts_first_supported_tag() {
        let zh_first = "(\n    \"zh-Hans-CN\",\n    \"en-US\"\n)\n";
        assert_eq!(parse_apple_languages(zh_first), Some(AppLocale::ZhCn));

        let en_first = "(\n    \"ja-JP\",\n    \"en-US\",\n    \"zh-Hans-CN\"\n)\n";
        assert_eq!(parse_apple_languages(en_first), Some(AppLocale::En));

        let none_supported = "(\n    \"fr-FR\",\n    \"de-DE\"\n)\n";
        assert_eq!(parse_apple_languages(none_supported), None);
    }

    #[test]
    fn pick_preferred_locale_handles_bcp47_lists() {
        assert_eq!(
            pick_preferred_locale(&["ja-JP", "zh-Hans-CN", "en-US"]),
            Some(AppLocale::ZhCn)
        );
        assert_eq!(
            pick_preferred_locale(&["en-GB", "zh-CN"]),
            Some(AppLocale::En)
        );
        assert_eq!(pick_preferred_locale(&["fr-FR", "de-DE"]), None);
        assert_eq!(pick_preferred_locale::<&str>(&[]), None);
    }

    #[test]
    fn toggle_cycles_both_locales() {
        assert_eq!(AppLocale::En.next(), AppLocale::ZhCn);
        assert_eq!(AppLocale::ZhCn.next(), AppLocale::En);
    }

    #[test]
    fn common_yml_keys_resolve_in_en_and_zh_cn() {
        assert_eq!(t!("common.action.ok", locale = "en"), "OK");
        assert_eq!(t!("common.action.ok", locale = "zh-CN"), "确定");
        assert_eq!(t!("common.action.cancel", locale = "en"), "Cancel");
        assert_eq!(t!("common.action.cancel", locale = "zh-CN"), "取消");
        assert_eq!(
            t!("common.action.restore_before", locale = "en"),
            "Restore to before"
        );
        assert_eq!(
            t!("common.action.restore_before", locale = "zh-CN"),
            "还原至此修改前"
        );
        assert_eq!(t!("common.state.loading", locale = "en"), "Loading…");
        assert_eq!(t!("common.state.loading", locale = "zh-CN"), "加载中…");
        assert_eq!(
            t!("common.error.with_detail", locale = "en", detail = "boom"),
            "Something went wrong: boom"
        );
        assert_eq!(
            t!(
                "common.error.with_detail",
                locale = "zh-CN",
                detail = "boom"
            ),
            "出错了：boom"
        );
    }
}
