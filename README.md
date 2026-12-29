# Viva

**Pure Rust + GPUI 0.3 + Apple macOS 27 `CoreAI` Agent-Driven Video Workbench** — zero Electron, zero Node.js, zero Python, zero bundled Chromium.

---

## Architecture (8-Crate Acyclic Workspace)

See [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`AGENTS.md`](AGENTS.md) for strict crate boundaries:

- **`viva-apple-sys`**: Swift 6.4 static FFI bridge (`arm64-apple-macosx27.0`) for `CoreAI`, `FoundationModels`, `MediaIntelligence`, `Speech`, `Vision`, `SoundAnalysis`, `AVFoundation`, `VideoToolbox`, `Metal`, `MetalFX`, `CoreImage`, `Accelerate`, and Route-C `WebKit` (`WKWebView` deterministic offscreen component capture).
- **`viva-timeline`**: Timeline-as-HTML Protocol v2 engine, Main-Track Magnet, Word-Level Anchoring, Text-Based Speech Editing, `FC1xxx`–`FC2xxx` compiler diagnostics, and Git `PACK` revision snapshots.
- **`viva-effects`**: All **328** AE-grade `builtin.*@1` effects & transitions, **18** Camera Log transfer curves + `.cube` 3D tetrahedral LUT evaluator, GPU/SIMD pixel shaders, and 15-node Audio DSP chain.
- **`viva-coreai`**: All **46** media & AI model pipelines natively encapsulated on Apple `CoreAI` & Neural Engine + Three-Valued Logic (`ProvenTrue` / `ProvenFalse` / `Unknown`) Media Map.
- **`viva-render`**: Route-C hybrid compositor, `VideoToolbox` hardware decode/encode, multi-track 48kHz audio mixer & EBU R128 loudness QA, contact-sheet generator, and `FCPXML` / `OTIO` / `Premiere XML` / `Jianying Pro` interchange.
- **`viva-acp`**: Pure **ACP v1 (Agent Client Protocol)** JSON-RPC 2.0 host and embedded Viva MCP stdio server.
- **`viva-cli`**: `viva` CLI (`doctor`, `init`, `validate`, `effects`, `models`, `review`, `export`, `acp`, `mcp`).
- **`viva-app`**: `Viva` **GPUI 0.3.0** 120fps Apple Metal desktop video workbench.

---

## Quick Start (macOS Apple Silicon)

```bash
cargo test --workspace
cargo run --release -p viva-cli -- doctor
cargo run --release -p viva-app -- demo-project
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
