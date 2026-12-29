# Viva Architecture (macOS Apple Silicon Native)

**Viva** is an agent-driven non-linear video editing workbench written in **Rust + GPUI 0.3 + Swift 6.4 / Apple CoreAI**, built exclusively for **macOS (Apple Silicon `arm64-apple-darwin`)** with **zero Electron, zero Node.js, zero Python, and zero bundled Chromium**.

---

## 1. Strictly Acyclic 8-Crate Dependency Graph

```text
                       ┌─────────────────────────┐
                       │        viva-app         │  GPUI 0.3.0 120fps Metal Desktop Workbench
                       └───────────┬─────────────┘
                                   │
            ┌──────────────────────┼──────────────────────┐
            ▼                      ▼                      ▼
   ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
   │    viva-cli     │───▶│    viva-acp     │    │   viva-render   │
   │  CLI & Subcmds  │    │ ACP Host + MCP  │    │ Route-C Hybrid  │
   └─────────────────┘    └────────┬────────┘    │ GPU/WKWebView + │
                                   │             │ AVFoundation QA │
                                   │             │ & NLE Export    │
                                   │             └────────┬────────┘
                                   │                      │
                     ┌─────────────┼──────────────────────┤
                     ▼             ▼                      ▼
            ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
            │   viva-coreai   │ │  viva-effects   │ │  viva-timeline  │
            │  46 CoreAI/ANE  │ │  328 AE-Grade   │ │ Timeline-as-HTML│
            │ Models & 3-Val  │ │  builtin.*@1    │ │ v2, Anchors,    │
            │   Media Map     │ │ GPU + Audio DSP │ │ Lint & Git Pack │
            └────────┬────────┘ └────────┬────────┘ └─────────────────┘
                     │                   │
                     └─────────┬─────────┘
                               ▼
                     ┌───────────────────┐
                     │  viva-apple-sys   │  Swift 6.4 Static FFI Bridge (`arm64-apple-macosx27.0`)
                     │ CoreAI · Vision   │  CoreAI / FoundationModels / MediaIntelligence / Speech
                     │ Speech · MetalFX  │  SoundAnalysis / Metal / MetalFX / CoreImage / WebKit
                     └───────────────────┘
```

---

## 2. Core Architectural Pillars

1. **`viva-apple-sys` (Apple Silicon Hardware & CoreAI Bridge)**
   - Compiles `swift/VivaAppleBridge.swift` via `swiftc` (`-target arm64-apple-macosx27.0`) into a static library linked directly into Viva.
   - Bridges macOS 27 `CoreAI.framework` (`CoreAIRuntime.AIModel`, `AIModelCache`, `AIModelAsset`, `ComputeStream`), `FoundationModels.framework` (`SystemLanguageModel`, `LanguageModelSession`, `PrivateCloudComputeLanguageModel`), `MediaIntelligence.framework` (`VideoAnalyzer`, `FaceGroupAnalyzer`), `Speech.framework` (`SpeechAnalyzer`, `SpeechTranscriber`, `SpeechDetector`), `Vision.framework` (instance masks, person segmentation, OCR, 76-pt face landmarks, feature prints), `SoundAnalysis.framework`, `AVFAudio` (`AVSpeechSynthesizer`), `CoreImage` (`CIColorCubeWithColorSpace`), `Metal` / `MetalFX` (`MTLFXSpatialScaler`), and `WebKit` (`WKWebView` offscreen deterministic snapshot).

2. **`viva-timeline` (Timeline-as-HTML Protocol v2 + Compiler Diagnostics + Snapshots)**
   - Preserves and upgrades the semantic HTML5 timeline representation (`source/flova.html` & `source/timelines/*.html`) so any ACP coding agent can read and edit video timelines using standard DOM/HTML structures while UI edits round-trip cleanly by stable `id`.
   - Implements Main-Track Magnet ripple layout (`data-flova-main-magnet`), paired audio/video linking (`data-flova-link="pair-…"`), word-level speech anchoring (`data-fc-anchor="asset:<id>#w:<word>"`), speed-curve integration (`data-fc-speed`), volume envelopes & voice ducking (`data-fc-duck`), `FC1xxx`–`FC3xxx` static `lint` & `validate` checks, and content-addressed SHA-256 / Git revision snapshots.

3. **`viva-effects` (Complete 328 `builtin.*@1` AE-Grade Effects & Transitions + 18 Camera Log LUTs)**
   - Registers all **328** versioned `builtin.<name>@1` effects and transitions across 16 categories with full typed parameter schemas, default values, min/max bounds, and validation.
   - Executes real pixel, spatial, temporal, transition, OCIO/ACES + 18 camera Log 3D tetrahedral `.cube` LUTs (Apple Log 1/2, Sony S-Log3, Canon C-Log 2/3, DJI D-Log/D-Log M, Fuji F-Log 1/2, Panasonic V-Log), and 15 `Accelerate`/SIMD biquad/dynamics audio DSP nodes.

4. **`viva-coreai` (All 46 Model & Runtime Capabilities on Apple CoreAI + Three-Valued Media Map)**
   - Encapsulates all **46** media/AI runtime capabilities onto native Apple `CoreAI` and macOS 27 Neural Engine frameworks — zero Python, zero ONNX/LiteRT external daemons.
   - Implements the **Three-Valued Logic (`True` / `False` / `Unknown`) Media Map**, tracking exact analyzed time intervals (`[start, end)`), explicitly reporting `gaps`, and verifying visual/screen observation receipts.

5. **`viva-render` (Route-C Hybrid Motion Graphics + Hardware Export + Quality Gate + NLE Interchange)**
   - **Route C Dual-Track Motion Graphics:**
     - *Track 1 (Native Metal/CoreImage/Vector):* Real-time titles, lower-thirds, karaoke word-highlighted captions, safe-zone overlays, transitions, and 328 GPU effects.
     - *Track 2 (System `WKWebView` Offscreen Deterministic Component Backend):* Zero-Electron HTML/CSS/Canvas component rendering (`data-fc-backend="web"` / `"hyperframes"` / `"remotion"` precompiled bundle) with injected deterministic host clock (`t` ms) and `frameKey(t)` frame reuse cache.
   - Automated `review_output` QA (black frames, frozen frames, luminance flashes, silence, clipping, EBU R128 loudness, and 32×18 localized tile regression diff) + `VideoToolbox` hardware MP4/MOV/ProRes export + editable **Final Cut Pro (`fcpxml`)**, **DaVinci Resolve (`otio`)**, **Premiere XML (`xmeml`)**, and **Jianying Pro (`jianying`)** interchange.

6. **`viva-acp` (Pure ACP Agent Host + Embedded MCP Tool Server)**
   - Connects exclusively via **ACP (Agent Client Protocol)** JSON-RPC 2.0 over stdio to any ACP-speaking coding agent on macOS (`fx acp`, `opencode acp`, `cursor-agent acp`, `kimi acp`, `qwen --acp`, `copilot --acp`, `dsh --profile acp`, `agy acp`).
   - Exposes Viva's embedded **MCP Server (`viva mcp`)** so connected ACP agents can inspect assets, run CoreAI models, search/describe all 328 effects, validate timelines, preview frames, run quality review, and export deliverables.

7. **`viva-app` (GPUI 0.3.0 Native Metal Workbench)**
   - 120fps Apple Metal desktop NLE studio interface with Media/CoreAI/328-Effects browser, live composited preview monitor, multi-track magnetic timeline, parameter inspector, and ACP Agent chat & session controller.
