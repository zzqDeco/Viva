# Viva Design System

> Source of truth: live code in `crates/viva-app/src/ui/theme/` and `crates/viva-app/src/ui/components/`, inspectable interactively via `cargo run -p viva-app -- gallery`.
> Terminology reference: [glossary.md](glossary.md).

## 1. Design Principles

1. **Agent-first editing** — Chat is the primary editing surface; the canvas (preview + timeline/transcript) visualizes and fine-tunes agent revisions.
2. **macOS native feel** — System SF typography, sidebar vibrancy, neutral gray canvas with zero blue tint, single accent synced to macOS system accent color.
3. **Auto-apply with safe rollback** — Every agent turn creates a timeline revision, surfaces a `ChangeCard` with a one-click **Restore to before**, and highlights changed ranges on the timeline.
4. **Progressive disclosure** — Creator-friendly density by default. Secondary browsers live behind the icon rail drawer; the Inspector appears only when a clip is selected; timeline collapses to a slim strip.
5. **Accessible & bilingual from day one** — Light and dark themes both follow system appearance; all text meets WCAG AA contrast; English default + Simplified Chinese (`zh-CN`) via `rust-i18n`.

## 2. Layout Map

```mermaid
flowchart LR
    subgraph Window["Viva Window (1440×900 default)"]
        direction LR
        Rail["Icon Rail (Assets / Effects / AI)"]
        Drawer["Slide-out Drawer (optional)"]
        subgraph Canvas["Canvas (flexible)"]
            direction TB
            Preview["Preview Stage"]
            Bottom["Timeline ⇄ Transcript (collapsible)"]
        end
        Inspector["Contextual Inspector (clip selected, closable)"]
        Chat["Chat Column (~420px, resizable)"]
    end
    Rail --> Drawer --> Canvas --> Inspector --> Chat
```

- **Empty project state**: Centered large composer + drop-media target.
- **Global overlays**: `⌘K` Command Palette, Toast notifications, Modal dialogs.
- **Persistence**: Pane widths and collapsed states persist per user.

## 3. Design Tokens (`crate::ui::theme`)

All colors, typography, spacing, radii, icon sizes, and motion durations come strictly from `crate::ui::theme`. Never write `rgb(0x...)`, `rgba(0x...)`, `hsla(...)`, or bare `px(<number>)` outside `src/ui/theme/`.

Access in views via `use crate::ui::theme::ActiveVivaTheme; let theme = cx.viva_theme();`.

### Color Tokens (semantic, Light & Dark)

| Group | Tokens | Usage |
|---|---|---|
| Surfaces | `colors.bg.{window, sidebar, canvas, panel, elevated, hover, selected}` | Neutral grays (`s = 0`); `bg.sidebar` uses macOS vibrancy where supported |
| Borders | `colors.border.{subtle, strong, focus}` | Hairlines, active dividers, and keyboard focus rings |
| Text | `colors.text.{primary, secondary, tertiary, on_accent, on_fill}` | Verify WCAG AA against paired backgrounds (unit-tested in `ui::theme`); `on_fill` is pure white (`#FFFFFF`) for filled buttons |
| Accent | `colors.{accent, accent_hover, accent_muted, accent_text, accent_fill, accent_fill_hover}` | Synced live to `NSColor.controlAccentColor` via `viva-apple-sys`; use `accent_text` for text/icons on surfaces and `accent_fill` / `accent_fill_hover` with `text.on_fill` for filled primary buttons |
| Status | `colors.{danger, danger_muted, danger_fill, danger_fill_hover, warning, warning_muted, success, success_muted, info, info_muted}` | Validation, QA alerts, confirmations, hints; use `danger_fill` / `danger_fill_hover` with `text.on_fill` for filled danger buttons |
| Timeline domain | `colors.track.{video, audio, text}` | Track & clip semantic color families |
| Revision diff | `colors.diff.{added, removed, changed, added_muted, removed_muted, changed_muted}` | Timeline change highlights and `ChangeCard` counts |

### Typography Scale (`theme.typography`, SF System Font)

| Token | Size | Typical Usage |
|---|---|---|
| `caption` | `11px` | Timecodes, counters, helper hints, `Kbd` badges |
| `label` | `12px` | Form labels, tab titles, clip badges, rail tooltips |
| `body` | `13px` | macOS default UI body, chat messages, buttons, list rows |
| `title` | `15px` | Panel headers, section titles, card titles |
| `headline` | `20px` | Empty-state greeting, modal headers |

### Spacing Scale (`theme.spacing`)

`xs` (`4px`) · `sm` (`8px`) · `md` (`12px`) · `lg` (`16px`) · `xl` (`24px`) · `xxl` (`32px`)

### Radii (`theme.radii`)

- `sm`: `4px` (chips, badges, inline highlights, `Kbd`)
- `md`: `6px` (buttons, inputs, clips, list items)
- `lg`: `10px` (cards, popovers, drawers, command palette, modals)
- `full`: `9999px` (pills, circular icon badges, avatars)

### Icon Sizes (`theme.icons`, Lucide Only)

- `sm`: `14px` — inline labels, badges, compact toolbar buttons
- `md`: `16px` — standard buttons, list rows, panel actions
- `lg`: `20px` — icon rail items, empty-state/modal icons

> **No emoji as icons.** All icons come from Lucide via `gpui-component`.

### Motion (`theme.motion`)

| Token | Duration | Usage |
|---|---|---|
| `fast` | `120ms` (`0ms` if `reduce_motion`) | Hover, press, focus ring, chip add/remove, tooltips |
| `normal` | `240ms` (`0ms` if `reduce_motion`) | Drawer slide, inspector enter/exit, timeline collapse/expand, modal fade |

- Always honor macOS **Reduce Motion** (`theme.motion.reduce_motion`).

## 4. Component Usage Rules

1. **Base primitives first**: Use `gpui-component` widgets restyled by `ui::theme` (resizable panes, inputs, popover, menus, virtual list, drawer, tooltip, tabs, slider, switch, modal, notifications).
2. **Viva shared primitives (`crate::ui::components`)**: Always reuse before creating a new primitive:
   - `Icon`, `Button` (`primary` / `secondary` / `ghost` / `danger` × `sm` / `md`), `IconButton`
   - `PanelHeader`, `Section` (collapsible), `Badge` / `Chip`, `ContextChip`, `SegmentedControl`, `Kbd`
   - `EmptyState`, `ErrorState` (with Retry), `TaskProgress` (stage + determinate/indeterminate + Cancel), Toast helper
3. **Gallery parity**: Every new reusable component must be added to `src/ui/gallery/` with all relevant states in both Light/Dark and `en`/`zh-CN`.
4. **Domain modules**: Keep feature-specific composites in their own module (`ui/shell`, `ui/chat`, `ui/palette`, `ui/timeline`, `ui/inspector`, `ui/drawers`).

## 5. Interaction States

Every interactive control must explicitly handle:

- **Default** — calm neutral surface; high contrast primary text/icon.
- **Hover** — subtle surface shift (`bg.hover`) with `fast` (`120ms`) transition.
- **Pressed / Active** — slightly stronger surface/scale feedback; no layout jitter.
- **Focus** — keyboard focusable with a clearly visible focus ring using `accent`.
- **Selected** — `bg.selected` or `accent.muted` + distinct icon/text weight.
- **Disabled** — muted opacity/contrast, non-interactive cursor, tooltip explaining why when helpful (e.g. locked track).
- **Loading** — inline spinner or `TaskProgress` with disabled duplicate submission.

## 6. Accessibility & Keyboard

- All primary controls are reachable via keyboard (`Tab` / `Shift+Tab`, arrow keys in lists/timelines, `Esc` to close overlays or blur inputs).
- Global command palette (`⌘K`) provides keyboard access to actions, effects, and AI capabilities.
- All text/background pairs must meet **WCAG AA** (`≥ 4.5:1` for normal text, `≥ 3:1` for large text and UI components).
- Never convey meaning by color alone — pair diff/status colors with an icon, badge, or label.
- Respect **Reduce Motion** and **System Appearance** live.

## 7. Feedback Patterns

| Situation | Pattern |
|---|---|
| Background task (Agent thinking, CoreAI inference, Export) | `TaskProgress`: clear stage label + determinate/indeterminate bar + working **Cancel** button |
| Empty view / new project / no search results | `EmptyState`: Lucide icon + concise title + 1-line guidance + primary CTA |
| Recoverable failure | `ErrorState`: concise creator-friendly message + **Retry** action (technical details secondary/collapsible) |
| Non-blocking confirmation / brief status | Toast notification (auto-dismiss, readable duration) |
| Agent timeline edit | `ChangeCard` in chat (human summary + change counts + **Restore to before**) + timeline diff highlight |
| Destructive or irreversible action | Confirmation modal using clear verbs (never bare "Yes/No") |

## 8. Internationalization (`rust-i18n`)

- Locale files live in `crates/viva-app/locales/<area>.yml` using `_version: 2` multi-locale YAML (`en` default + `zh-CN`).
- Key naming: `<area>.<section>.<key>` (shared strings in `common.yml`).
- Interpolation: `%{name}` in YAML, `t!("area.section.key", name = val)` in Rust.
- Plurals: explicit `.one` / `.other` keys.
- Never cache translated strings in structs; evaluate `t!` in `render` so runtime switching updates instantly.
- When passing a translation to a `&str` parameter, borrow `&t!("...")` directly rather than `&t!("...").into_owned()` (avoids span-less `clippy::unnecessary_to_owned` inside the `t!` macro expansion).
- Use creator-friendly terminology from [glossary.md](glossary.md).

## 9. Regression Prevention

1. **Static lint**: `scripts/ui-lint.sh` enforces zero raw color literals, bare `px(<digits>)`, emoji in strings, and hardcoded UI labels outside `src/ui/theme/` (allowlist in `scripts/ui-lint.allow`). CI runs with `UI_LINT_ENFORCE=1`.
2. **Gallery snapshots**: Visual regression in Light/Dark × `en`/`zh-CN`.
3. **Engineering rules**: Enforced via `AGENTS.md` and code review.
