#!/usr/bin/env bash
# Viva UI static lint guard.
# Checks crates/viva-app/src/ (excluding src/ui/theme/) and crates/viva-app/locales/*.yml for:
#   - raw color literals: rgb(0x..., rgba(0x..., hsla(, Hsla { ..., Rgba { ...
#   - bare px(<digits>...) literals
#   - token-equivalent const *_PX: f32 = 4|8|12|14|16|20|24|32 constants
#   - emoji characters inside string literals
#   - heuristic hardcoded user-visible strings in .child("...") / .label("...")
#   - unscoped inline // ui-lint:allow comments (must specify rule: // ui-lint:allow(<rule>))
#   - 100% en <-> zh-CN key & %{placeholder} parity across crates/viva-app/locales/*.yml
#   - every static t!("...") call in crates/viva-app/src/ resolves to a defined locale key
#
# Usage:
#   scripts/ui-lint.sh                    # report violations (non-failing when UI_LINT_ENFORCE=0)
#   UI_LINT_ENFORCE=1 scripts/ui-lint.sh  # fail (exit 1) if any unallowlisted violation exists
#   scripts/ui-lint.sh --strict           # same as UI_LINT_ENFORCE=1
#   scripts/ui-lint.sh [path...]          # check specific files/directories
#
# Allowlist: scripts/ui-lint.allow (lines: <path>:<rule> or <path>:<line>:<rule> or <path>:<rule>:<substring>)

set -euo pipefail

# Resolve script path compatibly across bash and zsh (set -u safe).
if [[ -n "${BASH_SOURCE[0]:-}" ]]; then
  SCRIPT_PATH="${BASH_SOURCE[0]}"
elif [[ -n "${ZSH_VERSION:-}" ]]; then
  SCRIPT_PATH="${(%):-%x}"
else
  SCRIPT_PATH="$0"
fi
REPO_ROOT="$(cd "$(dirname "$SCRIPT_PATH")/.." && pwd)"
ALLOW_FILE="$REPO_ROOT/scripts/ui-lint.allow"
ENFORCE="${UI_LINT_ENFORCE:-0}"

TARGETS=()
for arg in "$@"; do
  case "$arg" in
    --strict|--enforce)
      ENFORCE=1
      ;;
    --report)
      ENFORCE=0
      ;;
    --help|-h)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      TARGETS+=("$arg")
      ;;
  esac
done

DEFAULT_MODE=0
if [[ ${#TARGETS[@]} -eq 0 ]]; then
  DEFAULT_MODE=1
  TARGETS=("$REPO_ROOT/crates/viva-app/src")
fi

# Resolve Python 3 (pure stdlib — no PyYAML or third-party packages required).
if ! command -v python3 >/dev/null 2>&1; then
  echo "ui-lint: python3 is required" >&2
  exit 2
fi

python3 - "$REPO_ROOT" "$ALLOW_FILE" "$ENFORCE" "$DEFAULT_MODE" "${TARGETS[@]}" <<'PY'
import os
import re
import sys
from collections import defaultdict

repo_root = os.path.abspath(sys.argv[1])
allow_file = sys.argv[2]
enforce = sys.argv[3] == "1"
default_mode = sys.argv[4] == "1"
raw_targets = sys.argv[5:]

# Load allowlist entries: ignore blank lines and # comments.
allow_rules = []
if os.path.exists(allow_file):
    with open(allow_file, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(":", 2)
            allow_rules.append(parts)


def is_allowed(rel_path: str, line_no: int, rule: str, line_text: str) -> bool:
    for parts in allow_rules:
        if len(parts) == 1:
            if rel_path == parts[0]:
                return True
        elif len(parts) == 2:
            p, r = parts
            if rel_path == p and (r == "*" or r == rule):
                return True
        elif len(parts) == 3:
            p, second, third = parts
            if rel_path != p:
                continue
            if second.isdigit() and int(second) == line_no and (third == "*" or third == rule):
                return True
            if (second == "*" or second == rule) and third in line_text:
                return True
    return False


INLINE_ALLOW_RE = re.compile(r'//\s*ui-lint:allow(?:\(([^)]*)\))?')


def inline_allowed_rules(code: str):
    """Returns (set_of_allowed_rules, has_unscoped_allow)."""
    allowed = set()
    unscoped = False
    for m in INLINE_ALLOW_RE.finditer(code):
        raw_arg = m.group(1)
        if raw_arg is None or not raw_arg.strip():
            unscoped = True
        else:
            for item in raw_arg.split(","):
                name = item.strip()
                if name:
                    allowed.add(name)
    return allowed, unscoped


RULES = [
    ("rgb_hex", re.compile(r'\brgb\(\s*0x[0-9a-fA-F_]+')),
    ("rgba_hex", re.compile(r'\brgba\(\s*0x[0-9a-fA-F_]+')),
    ("hsla", re.compile(r'\bhsla\(\s*')),
    ("color_struct", re.compile(r'\b(?:Hsla|Rgba)\s*\{')),
    ("px_num", re.compile(r'\bpx\(\s*-?\d')),
    (
        "token_px_const",
        re.compile(
            r'\bconst\s+[A-Z0-9_]+_(?:HEIGHT|H|PAD|SIZE|GAP|INSET)_PX\s*:\s*f32\s*=\s*(?:4|8|12|14|16|20|24|32)(?:\.0+)?\s*;'
        ),
    ),
    ("child_str", re.compile(r'\.child\(\s*"[^"\n]*"')),
    ("label_str", re.compile(r'\.label\(\s*"[^"\n]*"')),
]

# Emoji / pictograph codepoints typically misused as UI icons.
EMOJI_RE = re.compile(
    r'[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF\u23E9-\u23FA\u2B50\u2B55\u25B6\u23F8\u23F9\u23F3\u231B]'
)
STR_RE = re.compile(r'"(?:\\.|[^"\\])*"')
T_MACRO_STATIC_RE = re.compile(r'\bt!\(\s*"([a-z0-9_]+(?:\.[a-z0-9_]+)+)"')
PLACEHOLDER_RE = re.compile(r'%\{([a-zA-Z0-9_]+)\}')


def is_user_visible_string(lit: str) -> bool:
    inner = lit[1:-1].strip()
    if not inner:
        return False
    if re.fullmatch(r'[\s\d\W·•—–\-+=*/×÷()\[\]{}:;,.!?<>|…⌘⇧⌥⌃⌫↵]+', inner):
        return False
    if re.fullmatch(r'\{[^}]*\}', inner):
        return False
    if len(inner) == 1 and inner.isascii():
        return False
    return True


def is_theme_path(rel_path: str) -> bool:
    norm = rel_path.replace(os.sep, "/")
    return norm.startswith("crates/viva-app/src/ui/theme/") or norm == "crates/viva-app/src/ui/theme.rs"


def iter_rs_files(targets):
    seen = set()
    for t in targets:
        abs_t = os.path.abspath(t)
        if not os.path.exists(abs_t):
            print(f"ui-lint: warning: path not found: {t}", file=sys.stderr)
            continue
        if os.path.isfile(abs_t):
            if abs_t.endswith(".rs") and abs_t not in seen:
                seen.add(abs_t)
                yield abs_t
        else:
            for root, dirs, files in os.walk(abs_t):
                dirs.sort()
                for name in sorted(files):
                    if name.endswith(".rs"):
                        full = os.path.join(root, name)
                        if full not in seen:
                            seen.add(full)
                            yield full


def strip_strings_and_comments_for_braces(line: str) -> str:
    """Removes quoted strings, char literals, and // comments so brace counting is accurate."""
    out = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            break
        if ch == '"':
            i += 1
            while i < n:
                if line[i] == "\\":
                    i += 2
                    continue
                if line[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "'":
            # Distinguish char literal ('{', '\'') from Rust lifetime ('static, 'a)
            if i + 2 < n and line[i + 1] != "\\" and line[i + 2] == "'":
                i += 3
                continue
            if i + 3 < n and line[i + 1] == "\\" and line[i + 3] == "'":
                i += 4
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_locale_yaml_stdlib(path: str):
    """Pure-stdlib parser for rust-i18n `_version: 2` YAML files.

    Returns (version, entries_by_key) where entries_by_key[dotted_key] = {
        locale_tag: (line_no, value_str)
    }.
    """
    version = None
    stack = []  # list of (indent, key_name)
    entries = defaultdict(dict)

    with open(path, encoding="utf-8") as f:
        lines = f.readlines()

    idx = 0
    n = len(lines)
    while idx < n:
        raw = lines[idx]
        line_no = idx + 1
        idx += 1
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(raw) - len(raw.lstrip(" "))
        # Match key: value (supporting quoted keys like "on": or unquoted keys like zh-CN:)
        m = re.match(r'^("[^"]+"|\'[^\']+\'|[A-Za-z0-9_.-]+)\s*:(.*)$', stripped)
        if not m:
            continue
        key = m.group(1).strip().strip('"').strip("'")
        rest = m.group(2).strip()

        if indent == 0 and key == "_version":
            version = rest
            continue

        while stack and stack[-1][0] >= indent:
            stack.pop()

        if rest == "" or rest.startswith("#"):
            stack.append((indent, key))
            continue

        # Handle YAML folded/literal block scalars (> or |) if ever present
        if rest in (">", "|", ">-", "|-"):
            block_parts = []
            while idx < n:
                nxt = lines[idx]
                nxt_stripped = nxt.strip()
                if not nxt_stripped:
                    idx += 1
                    continue
                nxt_indent = len(nxt) - len(nxt.lstrip(" "))
                if nxt_indent <= indent:
                    break
                block_parts.append(nxt_stripped)
                idx += 1
            val = " ".join(block_parts)
        else:
            # Strip trailing inline comment outside quotes
            if rest.startswith('"') or rest.startswith("'"):
                q = rest[0]
                end = 1
                while end < len(rest):
                    if rest[end] == "\\" and q == '"':
                        end += 2
                        continue
                    if rest[end] == q:
                        break
                    end += 1
                val = rest[1:end]
            else:
                val = re.sub(r'\s+#.*$', "", rest).strip()

        if key in ("en", "zh-CN") and stack:
            dotted = ".".join(k for _, k in stack)
            entries[dotted][key] = (line_no, val)
        else:
            stack.append((indent, key))

    return version, entries


test_cfg_re = re.compile(r'^\s*#\[cfg\(test\)\]')
mod_tests_re = re.compile(r'^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+tests\b')

violations_by_file = defaultdict(lambda: defaultdict(int))
details = []
referenced_t_keys = []  # (rel_path, line_no, key)

for path in iter_rs_files(raw_targets):
    rel = os.path.relpath(path, repo_root).replace(os.sep, "/")
    skip_style_rules = is_theme_path(rel)

    with open(path, encoding="utf-8") as f:
        lines = f.readlines()

    pending_test_cfg = False
    in_test_mod = False
    test_brace_depth = 0
    seen_test_open_brace = False

    for idx, raw_line in enumerate(lines, start=1):
        # Brace-depth tracked skipping of #[cfg(test)] mod tests { ... }
        if in_test_mod:
            clean_braces = strip_strings_and_comments_for_braces(raw_line)
            for ch in clean_braces:
                if ch == "{":
                    test_brace_depth += 1
                    seen_test_open_brace = True
                elif ch == "}":
                    test_brace_depth -= 1
            if seen_test_open_brace and test_brace_depth <= 0:
                in_test_mod = False
                seen_test_open_brace = False
                test_brace_depth = 0
            continue

        if test_cfg_re.match(raw_line):
            if mod_tests_re.search(raw_line):
                in_test_mod = True
                test_brace_depth = 0
                seen_test_open_brace = False
                clean_braces = strip_strings_and_comments_for_braces(raw_line)
                for ch in clean_braces:
                    if ch == "{":
                        test_brace_depth += 1
                        seen_test_open_brace = True
                    elif ch == "}":
                        test_brace_depth -= 1
                if seen_test_open_brace and test_brace_depth <= 0:
                    in_test_mod = False
                continue
            pending_test_cfg = True
            continue

        if pending_test_cfg:
            if mod_tests_re.match(raw_line):
                pending_test_cfg = False
                in_test_mod = True
                test_brace_depth = 0
                seen_test_open_brace = False
                clean_braces = strip_strings_and_comments_for_braces(raw_line)
                for ch in clean_braces:
                    if ch == "{":
                        test_brace_depth += 1
                        seen_test_open_brace = True
                    elif ch == "}":
                        test_brace_depth -= 1
                if seen_test_open_brace and test_brace_depth <= 0:
                    in_test_mod = False
                continue
            if raw_line.strip() and not raw_line.lstrip().startswith("#["):
                pending_test_cfg = False

        stripped = raw_line.lstrip()
        if stripped.startswith("//"):
            continue

        code = raw_line.rstrip("\n")

        # Collect static t!("...") references for locale verification
        for tm in T_MACRO_STATIC_RE.finditer(code):
            referenced_t_keys.append((rel, idx, tm.group(1)))

        if skip_style_rules:
            continue

        allowed_inline, unscoped_allow = inline_allowed_rules(code)
        if unscoped_allow and not is_allowed(rel, idx, "unscoped_allow", code):
            violations_by_file[rel]["unscoped_allow"] += 1
            details.append((rel, idx, "unscoped_allow", code.strip()))

        for rule, regex in RULES:
            for m in regex.finditer(code):
                if rule == "color_struct":
                    prefix = code[: m.start()].rstrip()
                    if prefix.endswith("->") or prefix.endswith("-> gpui::"):
                        continue
                if rule in ("child_str", "label_str"):
                    str_m = STR_RE.search(m.group(0))
                    if not str_m or not is_user_visible_string(str_m.group(0)):
                        continue
                if rule in allowed_inline or is_allowed(rel, idx, rule, code):
                    continue
                violations_by_file[rel][rule] += 1
                details.append((rel, idx, rule, code.strip()))

        # Emoji inside string literals
        if "emoji" not in allowed_inline:
            for sm in STR_RE.finditer(code):
                if EMOJI_RE.search(sm.group(0)):
                    if not is_allowed(rel, idx, "emoji", code):
                        violations_by_file[rel]["emoji"] += 1
                        details.append((rel, idx, "emoji", code.strip()))

# Verify crates/viva-app/locales/*.yml en <-> zh-CN parity, placeholder parity & static t!() keys.
locales_dir = os.path.join(repo_root, "crates", "viva-app", "locales")
if os.path.isdir(locales_dir) and (default_mode or any("viva-app" in t for t in raw_targets)):
    all_locale_keys = {}
    for name in sorted(os.listdir(locales_dir)):
        if not name.endswith(".yml"):
            continue
        full = os.path.join(locales_dir, name)
        rel = os.path.relpath(full, repo_root).replace(os.sep, "/")
        version, entries = parse_locale_yaml_stdlib(full)
        if version != "2":
            violations_by_file[rel]["i18n_parity"] += 1
            details.append((rel, 1, "i18n_parity", f"missing or invalid `_version: 2` (got {version!r})"))
        for key, langs in sorted(entries.items()):
            all_locale_keys[key] = rel
            if "en" not in langs:
                ln = langs.get("zh-CN", (1, ""))[0]
                violations_by_file[rel]["i18n_parity"] += 1
                details.append((rel, ln, "i18n_parity", f"{key}: missing `en` translation"))
            if "zh-CN" not in langs:
                ln = langs.get("en", (1, ""))[0]
                violations_by_file[rel]["i18n_parity"] += 1
                details.append((rel, ln, "i18n_parity", f"{key}: missing `zh-CN` translation"))
            if "en" in langs and "zh-CN" in langs:
                en_ln, en_val = langs["en"]
                zh_ln, zh_val = langs["zh-CN"]
                en_ph = set(PLACEHOLDER_RE.findall(en_val))
                zh_ph = set(PLACEHOLDER_RE.findall(zh_val))
                if en_ph != zh_ph:
                    violations_by_file[rel]["i18n_parity"] += 1
                    details.append(
                        (
                            rel,
                            zh_ln,
                            "i18n_parity",
                            f"{key}: placeholder mismatch en={sorted(en_ph)} vs zh-CN={sorted(zh_ph)}",
                        )
                    )

    for rel, ln, key in referenced_t_keys:
        if key not in all_locale_keys:
            violations_by_file[rel]["i18n_missing_key"] += 1
            details.append((rel, ln, "i18n_missing_key", f't!("{key}") has no matching entry in locales/*.yml'))

total = sum(sum(r.values()) for r in violations_by_file.values())

print("=== Viva UI Lint Report ===")
print(f"Mode: {'ENFORCE (fails on violations)' if enforce else 'REPORT (non-blocking; set UI_LINT_ENFORCE=1 to fail)'}")

if not violations_by_file:
    print("0 violations found.")
    sys.exit(0)

rule_order = [
    "rgb_hex",
    "rgba_hex",
    "hsla",
    "color_struct",
    "px_num",
    "token_px_const",
    "emoji",
    "child_str",
    "label_str",
    "unscoped_allow",
    "i18n_parity",
    "i18n_missing_key",
]
totals_by_rule = defaultdict(int)

for rel in sorted(violations_by_file):
    counts = violations_by_file[rel]
    file_total = sum(counts.values())
    parts = [f"{r}={counts[r]}" for r in rule_order if counts.get(r)]
    for r, c in counts.items():
        totals_by_rule[r] += c
    print(f"  {rel}: {file_total} ({', '.join(parts)})")

summary_parts = [f"{r}={totals_by_rule[r]}" for r in rule_order if totals_by_rule.get(r)]
print(f"TOTAL: {total} ({', '.join(summary_parts)})")

if enforce and len(details) <= 80:
    print("\n--- Details ---")
    for rel, idx, rule, text in details:
        print(f"{rel}:{idx}: [{rule}] {text}")
elif enforce:
    print(f"\n--- First 40 of {len(details)} Details ---")
    for rel, idx, rule, text in details[:40]:
        print(f"{rel}:{idx}: [{rule}] {text}")

if enforce:
    sys.exit(1)
sys.exit(0)
PY
