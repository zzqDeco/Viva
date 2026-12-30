#!/usr/bin/env bash
# Viva UI static lint guard.
# Checks crates/viva-app/src/ (excluding src/ui/theme/) for:
#   - raw color literals: rgb(0x..., rgba(0x..., hsla(
#   - bare px(<digits>...) literals
#   - emoji characters inside string literals
#   - heuristic hardcoded user-visible strings in .child("...") / label("...")
#
# Usage:
#   scripts/ui-lint.sh                    # report violations (non-failing when UI_LINT_ENFORCE=0)
#   UI_LINT_ENFORCE=1 scripts/ui-lint.sh  # fail (exit 1) if any unallowlisted violation exists
#   scripts/ui-lint.sh --strict           # same as UI_LINT_ENFORCE=1
#   scripts/ui-lint.sh [path...]          # check specific files/directories
#
# Allowlist: scripts/ui-lint.allow (lines: <path-substring>:<line-or-glob>:<rule-or-*> or literal substring)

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
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      TARGETS+=("$arg")
      ;;
  esac
done

if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=("$REPO_ROOT/crates/viva-app/src")
fi

# Resolve Python 3 for reliable Unicode/emoji scanning & allowlist matching on macOS bash/zsh.
if ! command -v python3 >/dev/null 2>&1; then
  echo "ui-lint: python3 is required" >&2
  exit 2
fi

python3 - "$REPO_ROOT" "$ALLOW_FILE" "$ENFORCE" "${TARGETS[@]}" <<'PY'
import os
import re
import sys
from collections import defaultdict

repo_root = os.path.abspath(sys.argv[1])
allow_file = sys.argv[2]
enforce = sys.argv[3] == "1"
raw_targets = sys.argv[4:]

# Load allowlist entries: ignore blank lines and # comments.
# Supported formats:
#   <rel_path>:<rule>              (allow whole rule in a file, e.g. crates/viva-app/src/foo.rs:px_num)
#   <rel_path>:<rule>:<substring>  (allow matching line substring)
#   <rel_path>:<line_no>:<rule>    (allow specific line)
#   <rel_path>:*                   (allow entire file)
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

RULES = [
    ("rgb_hex", re.compile(r'\brgb\(\s*0x[0-9a-fA-F_]+')),
    ("rgba_hex", re.compile(r'\brgba\(\s*0x[0-9a-fA-F_]+')),
    ("hsla", re.compile(r'\bhsla\(\s*')),
    ("px_num", re.compile(r'\bpx\(\s*-?\d')),
    ("child_str", re.compile(r'\.child\(\s*"[^"\n]*"')),
    ("label_str", re.compile(r'\.label\(\s*"[^"\n]*"')),
]

# Emoji / pictograph codepoints typically misused as UI icons.
EMOJI_RE = re.compile(
    r'[\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF\u23E9-\u23FA\u2B50\u2B55\u25B6\u23F8\u23F9\u23F3\u231B]'
)
STR_RE = re.compile(r'"(?:\\.|[^"\\])*"')

def is_user_visible_string(lit: str) -> bool:
    inner = lit[1:-1].strip()
    if not inner:
        return False
    # Ignore pure punctuation, symbols, keyboard glyphs, format placeholders, or single ASCII char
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

test_cfg_re = re.compile(r'^\s*#\[cfg\(test\)\]')
mod_tests_re = re.compile(r'^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+tests\b')

violations_by_file = defaultdict(lambda: defaultdict(int))
details = []

for path in iter_rs_files(raw_targets):
    rel = os.path.relpath(path, repo_root).replace(os.sep, "/")
    if is_theme_path(rel):
        continue

    with open(path, encoding="utf-8") as f:
        lines = f.readlines()

    in_test_mod = False
    for idx, raw_line in enumerate(lines, start=1):
        # Skip trailing #[cfg(test)] mod tests { ... } blocks in source files
        if test_cfg_re.match(raw_line):
            next_line = lines[idx] if idx < len(lines) else ""
            if mod_tests_re.match(next_line) or "mod tests" in raw_line:
                in_test_mod = True
        if in_test_mod:
            continue

        stripped = raw_line.lstrip()
        # Skip comments
        if stripped.startswith("//"):
            continue
        # Strip inline // comments crudely outside quotes isn't perfect, handle common case
        code = raw_line.rstrip("\n")

        for rule, regex in RULES:
            for m in regex.finditer(code):
                if rule in ("child_str", "label_str"):
                    str_m = STR_RE.search(m.group(0))
                    if not str_m or not is_user_visible_string(str_m.group(0)):
                        continue
                # Ignore inline allow comment: // ui-lint:allow
                if "ui-lint:allow" in code:
                    continue
                if is_allowed(rel, idx, rule, code):
                    continue
                violations_by_file[rel][rule] += 1
                details.append((rel, idx, rule, code.strip()))

        # Emoji inside string literals
        if "ui-lint:allow" not in code:
            for sm in STR_RE.finditer(code):
                if EMOJI_RE.search(sm.group(0)):
                    if not is_allowed(rel, idx, "emoji", code):
                        violations_by_file[rel]["emoji"] += 1
                        details.append((rel, idx, "emoji", code.strip()))

total = sum(sum(r.values()) for r in violations_by_file.values())

print("=== Viva UI Lint Report ===")
print(f"Mode: {'ENFORCE (fails on violations)' if enforce else 'REPORT (non-blocking; set UI_LINT_ENFORCE=1 to fail)'}")

if not violations_by_file:
    print("0 violations found.")
    sys.exit(0)

rule_order = ["rgb_hex", "rgba_hex", "hsla", "px_num", "emoji", "child_str", "label_str"]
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
