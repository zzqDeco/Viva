#!/usr/bin/env bash
# Viva Workspace Code Coverage Gate (`cargo-llvm-cov`).
#
# Runs deterministic LLVM source-based coverage across Viva's 7 pure-Rust/workspace crates
# (`viva-timeline`, `viva-effects`, `viva-coreai`, `viva-render`, `viva-acp`, `viva-cli`,
# `viva-app`), excluding `viva-apple-sys` wall-clock hardware FFI tests from instrumented
# debug runs and excluding slow `e2e_real_workflow` / GUI `gallery_snapshots` harnesses.
#
# Outputs:
#   <output-dir>/lcov.info      LCOV report for CI/IDE/Codecov ingestion
#   <output-dir>/summary.json   LLVM-cov summary JSON used for per-crate regression gating
#
# Usage:
#   scripts/qa-coverage.sh                          # measure & print table (non-blocking)
#   scripts/qa-coverage.sh --enforce                # fail (exit 1) if any crate/total drops below floor
#   scripts/qa-coverage.sh --output-dir target/cov  # customize output directory (default: target/coverage)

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

ENFORCE=0
OUTPUT_DIR="$REPO_ROOT/target/coverage"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --enforce)
      ENFORCE=1
      shift
      ;;
    --output-dir)
      if [[ $# -lt 2 ]]; then
        echo "qa-coverage: --output-dir requires a directory path" >&2
        exit 2
      fi
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --output-dir=*)
      OUTPUT_DIR="${1#*=}"
      shift
      ;;
    --help|-h)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      echo "qa-coverage: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

# Convert relative output dir to absolute path anchored at current working directory.
case "$OUTPUT_DIR" in
  /*) ;;
  *) OUTPUT_DIR="$(pwd)/$OUTPUT_DIR" ;;
esac

if ! cargo llvm-cov --version >/dev/null 2>&1; then
  echo "qa-coverage: cargo-llvm-cov is not installed." >&2
  echo "Install it with: cargo install cargo-llvm-cov" >&2
  echo "Ensure llvm-tools-preview is installed: rustup component add llvm-tools-preview" >&2
  exit 1
fi

if [[ ! -x /usr/bin/python3 ]]; then
  echo "qa-coverage: /usr/bin/python3 is required to parse summary.json" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"
LCOV_PATH="$OUTPUT_DIR/lcov.info"
SUMMARY_PATH="$OUTPUT_DIR/summary.json"

cd "$REPO_ROOT"

echo "=== Viva Code Coverage Collection ($(cargo llvm-cov --version)) ==="
cargo llvm-cov clean --workspace

# Run fast deterministic unit tests for all library crates (excluding viva-apple-sys FFI timing tests)
# and unit + boundary/validate integration tests for viva-cli (which is bin-only).
cargo llvm-cov --no-report \
  -p viva-timeline \
  -p viva-effects \
  -p viva-coreai \
  -p viva-render \
  -p viva-acp \
  -p viva-app \
  --lib

cargo llvm-cov --no-report \
  -p viva-cli \
  --bins \
  --test arch_boundaries \
  --test validate_cli

# Exclude crates/viva-apple-sys/ from the report since its own FFI/timing tests are not run
# under LLVM debug instrumentation here (they run uninstrumented in CI with --test-threads=1).
IGNORE_REGEX='(^|/)crates/viva-apple-sys/'

cargo llvm-cov report \
  --ignore-filename-regex "$IGNORE_REGEX" \
  --lcov \
  --output-path "$LCOV_PATH"

cargo llvm-cov report \
  --ignore-filename-regex "$IGNORE_REGEX" \
  --json \
  --summary-only \
  --output-path "$SUMMARY_PATH"

/usr/bin/python3 - "$SUMMARY_PATH" "$LCOV_PATH" "$ENFORCE" <<'PY'
import json
import sys
from collections import defaultdict

summary_path = sys.argv[1]
lcov_path = sys.argv[2]
enforce = sys.argv[3] == "1"

# Calibrated regression floors: actual measured baseline minus ~4-5% safety margin.
# Measured baseline on Apple Silicon (2026-04 / v0.4.1):
#   viva-timeline  ~82.4%  -> floor 77.0%
#   viva-effects   ~89.4%  -> floor 84.0%
#   viva-coreai    ~80.8%  -> floor 76.0%
#   viva-render    ~86.6%  -> floor 82.0%
#   viva-acp       ~84.3%  -> floor 79.0%
#   viva-cli       ~46.8%  -> floor 42.0%
#   viva-app       ~35.4%  -> floor 30.0%
#   WORKSPACE      ~64.0%  -> floor 59.0%
CRATE_FLOORS = [
    ("viva-timeline", 77.0),
    ("viva-effects", 84.0),
    ("viva-coreai", 76.0),
    ("viva-render", 82.0),
    ("viva-acp", 79.0),
    ("viva-cli", 42.0),
    ("viva-app", 30.0),
]
WORKSPACE_LINE_FLOOR = 59.0

with open(summary_path, encoding="utf-8") as fh:
    payload = json.load(fh)

data_entries = payload.get("data") or []
if not data_entries:
    print("qa-coverage: summary.json contains no coverage data", file=sys.stderr)
    sys.exit(1)

entry = data_entries[0]
files = entry.get("files") or []

crates = defaultdict(
    lambda: {
        "lines_cov": 0,
        "lines_tot": 0,
        "fns_cov": 0,
        "fns_tot": 0,
        "regs_cov": 0,
        "regs_tot": 0,
    }
)

for f in files:
    fn = f.get("filename", "").replace("\\", "/")
    marker = "/crates/"
    if marker not in fn:
        continue
    crate = fn.split(marker, 1)[1].split("/", 1)[0]
    summary = f.get("summary") or {}
    lines = summary.get("lines") or {}
    fns = summary.get("functions") or {}
    regs = summary.get("regions") or {}
    c = crates[crate]
    c["lines_cov"] += int(lines.get("covered", 0))
    c["lines_tot"] += int(lines.get("count", 0))
    c["fns_cov"] += int(fns.get("covered", 0))
    c["fns_tot"] += int(fns.get("count", 0))
    c["regs_cov"] += int(regs.get("covered", 0))
    c["regs_tot"] += int(regs.get("count", 0))


def pct(cov, tot):
    return (100.0 * cov / tot) if tot > 0 else 0.0


print("")
print("=== Viva Code Coverage Report ===")
mode_label = "ENFORCE (fails below floor)" if enforce else "REPORT (non-blocking; pass --enforce to gate)"
print(f"Mode:    {mode_label}")
print(f"LCOV:    {lcov_path}")
print(f"Summary: {summary_path}")
print("")
header = f"{'Crate':<18} | {'Lines %':>8} | {'Functions %':>11} | {'Regions %':>9} | {'Floor':>7} | Status"
sep = "-" * len(header)
print(header)
print(sep)

failures = []
seen = set()

for crate_name, floor in CRATE_FLOORS:
    seen.add(crate_name)
    stats = crates.get(crate_name)
    if not stats or stats["lines_tot"] == 0:
        status = "FAIL (missing)"
        failures.append(f"{crate_name}: missing from coverage report (floor {floor:.1f}%)")
        print(f"{crate_name:<18} | {'N/A':>8} | {'N/A':>11} | {'N/A':>9} | {floor:>6.1f}% | {status}")
        continue
    lp = pct(stats["lines_cov"], stats["lines_tot"])
    fp = pct(stats["fns_cov"], stats["fns_tot"])
    rp = pct(stats["regs_cov"], stats["regs_tot"])
    ok = lp >= floor
    status = "PASS" if ok else f"FAIL (-{floor - lp:.2f}%)"
    if not ok:
        failures.append(f"{crate_name}: line coverage {lp:.2f}% < floor {floor:.1f}%")
    print(f"{crate_name:<18} | {lp:>7.2f}% | {fp:>10.2f}% | {rp:>8.2f}% | {floor:>6.1f}% | {status}")

# Print any additional workspace crates discovered in summary.json without a configured floor.
for extra in sorted(set(crates.keys()) - seen):
    stats = crates[extra]
    lp = pct(stats["lines_cov"], stats["lines_tot"])
    fp = pct(stats["fns_cov"], stats["fns_tot"])
    rp = pct(stats["regs_cov"], stats["regs_tot"])
    print(f"{extra:<18} | {lp:>7.2f}% | {fp:>10.2f}% | {rp:>8.2f}% | {'-':>7} | INFO")

totals = entry.get("totals") or {}
tot_lines = float((totals.get("lines") or {}).get("percent", 0.0))
tot_fns = float((totals.get("functions") or {}).get("percent", 0.0))
tot_regs = float((totals.get("regions") or {}).get("percent", 0.0))
tot_ok = tot_lines >= WORKSPACE_LINE_FLOOR
tot_status = "PASS" if tot_ok else f"FAIL (-{WORKSPACE_LINE_FLOOR - tot_lines:.2f}%)"
if not tot_ok:
    failures.append(f"WORKSPACE TOTAL: line coverage {tot_lines:.2f}% < floor {WORKSPACE_LINE_FLOOR:.1f}%")

print(sep)
print(
    f"{'WORKSPACE TOTAL':<18} | {tot_lines:>7.2f}% | {tot_fns:>10.2f}% | {tot_regs:>8.2f}% | "
    f"{WORKSPACE_LINE_FLOOR:>6.1f}% | {tot_status}"
)
print("")

if failures:
    print("Coverage floor violations:", file=sys.stderr)
    for msg in failures:
        print(f"  - {msg}", file=sys.stderr)
    if enforce:
        sys.exit(1)
else:
    print("All workspace coverage floors satisfied.")
PY
