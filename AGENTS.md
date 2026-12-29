# Viva Engineering Instructions

- **Strict 8-Crate Unidirectional Layering**:
  - `viva-timeline` (Protocol v2 HTML IR, anchors, magnet, compiler diagnostics, snapshots) must have zero GPUI, WebKit, or Apple AI dependencies.
  - `viva-apple-sys` is the **sole** crate permitted to link Swift / Objective-C FFI (`CoreAI`, `FoundationModels`, `MediaIntelligence`, `Speech`, `Vision`, `SoundAnalysis`, `AVFoundation`, `VideoToolbox`, `Metal`, `MetalFX`, `CoreImage`, `Accelerate`, `WebKit`).
  - `viva-effects` (all 328 `builtin.*@1` effects & transitions + 18 Camera Log LUTs) and `viva-coreai` (all 46 Apple native `CoreAI` / ANE model encapsulations + Three-Valued Media Map) must remain headless-testable with zero `gpui` window dependency.
  - `viva-render` owns Route-C hybrid compositing (Native Metal/Vector Track 1 + macOS `WKWebView` deterministic offscreen Track 2), `VideoToolbox` hardware encode/decode, `review_output` QA, and `FCPXML` / `OTIO` / `Jianying` interchange.
  - `viva-acp` owns pure ACP v1 JSON-RPC 2.0 agent orchestration and Viva's embedded MCP tool server (`viva mcp`).
  - `viva-app` (`gpui 0.3.0`) and `viva-cli` sit strictly at the top of the DAG.
- **No Stub Fallbacks or Silent Placeholders**:
  - Workspace crates forbid `todo!()`, `unimplemented!()`, and `dbg!()`. Every registered `builtin.*@1` effect and `CoreAI` capability must execute real math, Metal/CoreImage GPU shaders, Accelerate DSP, or Apple native framework inference—never silent no-op stubs.
- **Audio & Render Real-Time Safety**:
  - Audio DSP callbacks must never allocate on the heap or block on mutexes; headless CI/test runs without audio output hardware must degrade gracefully to a deterministic clock without panicking.
- **Trunk-Based GitButler & Parallel Virtual Branches**:
  - `main` is the single trunk branch. Every feature or subsystem lands via focused Conventional Commit branches (`feat/*`, `fix/*`, `perf/*`, `refactor/*`, `test/*`, `docs/*`, `chore/*`).
  - Use GitButler (`but`) for all version-control writes—use parallel applied virtual branches (`gitbutler/workspace`) and stacked branches (`--above`), never raw `git` write commands.
  - When multiple subagents share this checkout, each subagent owns strictly disjoint crate/directory paths and commits **only** its explicitly assigned paths/IDs (`but commit -b feat/<scope> -m "<type>(<scope>): <subject>" <assigned-paths>`), never bare `but commit`, `but absorb`, or `but discard @`.
- **Verification Discipline**:
  - Run `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` before finalizing any branch.
