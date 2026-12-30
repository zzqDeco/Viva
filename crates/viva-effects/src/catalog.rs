//! Complete catalog of all **328** AE-grade `builtin.*@1` Effects & Transitions.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::OnceLock;

/// Exact sorted list of all 328 `builtin.*@1` effects and transitions supported by Viva.
pub const ALL_328_EFFECT_IDS: &[&str] = &[
    "builtin.3d-glasses@1",
    "builtin.add-grain@1",
    "builtin.adjustment@1",
    "builtin.advanced-lightning@1",
    "builtin.analysis-depth@1",
    "builtin.analysis-mask@1",
    "builtin.analysis-track@1",
    "builtin.apply-color-lut@1",
    "builtin.arbitrary-map@1",
    "builtin.arithmetic@1",
    "builtin.audio-compressor@1",
    "builtin.audio-deesser@1",
    "builtin.audio-delay@1",
    "builtin.audio-distortion@1",
    "builtin.audio-flanger@1",
    "builtin.audio-gate@1",
    "builtin.audio-modulator@1",
    "builtin.audio-pulse@1",
    "builtin.audio-reverb@1",
    "builtin.audio-reverse@1",
    "builtin.audio-spectrum@1",
    "builtin.audio-tone@1",
    "builtin.audio-waveform@1",
    "builtin.auto-color-temporal@1",
    "builtin.auto-color@1",
    "builtin.auto-contrast-temporal@1",
    "builtin.auto-contrast@1",
    "builtin.auto-levels-temporal@1",
    "builtin.auto-levels@1",
    "builtin.aux-channel-extract@1",
    "builtin.ball-action@1",
    "builtin.basic-3d@1",
    "builtin.basic-text@1",
    "builtin.bass-treble@1",
    "builtin.beam@1",
    "builtin.bevel-alpha@1",
    "builtin.bevel-edges@1",
    "builtin.bezier-warp@1",
    "builtin.bilateral-blur@1",
    "builtin.black-white@1",
    "builtin.blend@1",
    "builtin.block-dissolve-transition@1",
    "builtin.block-dissolve@1",
    "builtin.blur@1",
    "builtin.box-blur@1",
    "builtin.brightness-contrast@1",
    "builtin.brightness@1",
    "builtin.broadcast-colors@1",
    "builtin.brush-strokes@1",
    "builtin.bubbles@1",
    "builtin.bulge@1",
    "builtin.calculations@1",
    "builtin.camera-lens-blur@1",
    "builtin.camera-shake-deblur@1",
    "builtin.camera-tracker@1",
    "builtin.card-dance@1",
    "builtin.card-wipe-transition@1",
    "builtin.cartoon@1",
    "builtin.caustics@1",
    "builtin.cc-bend-it@1",
    "builtin.cc-bender@1",
    "builtin.cc-blobbylize@1",
    "builtin.cc-block-load@1",
    "builtin.cc-burn-film@1",
    "builtin.cc-color-neutralizer@1",
    "builtin.cc-color-offset@1",
    "builtin.cc-composite@1",
    "builtin.cc-cross-blur@1",
    "builtin.cc-cylinder@1",
    "builtin.cc-environment@1",
    "builtin.cc-flo-motion@1",
    "builtin.cc-glass@1",
    "builtin.cc-glue-gun@1",
    "builtin.cc-griddler@1",
    "builtin.cc-hextile@1",
    "builtin.cc-kaleida@1",
    "builtin.cc-kernel@1",
    "builtin.cc-lens@1",
    "builtin.cc-light-burst@1",
    "builtin.cc-light-rays@1",
    "builtin.cc-light-sweep@1",
    "builtin.cc-mr-smoothie@1",
    "builtin.cc-overbrights@1",
    "builtin.cc-page-turn@1",
    "builtin.cc-plastic@1",
    "builtin.cc-power-pin@1",
    "builtin.cc-radial-blur@1",
    "builtin.cc-radial-fast-blur@1",
    "builtin.cc-repetile@1",
    "builtin.cc-ripple-pulse@1",
    "builtin.cc-slant@1",
    "builtin.cc-smear@1",
    "builtin.cc-sphere@1",
    "builtin.cc-split-2@1",
    "builtin.cc-split@1",
    "builtin.cc-spotlight@1",
    "builtin.cc-threads@1",
    "builtin.cc-threshold-rgb@1",
    "builtin.cc-threshold@1",
    "builtin.cc-tiler@1",
    "builtin.cc-toner@1",
    "builtin.cc-vector-blur@1",
    "builtin.cc-vignette@1",
    "builtin.cc-wire-frame-offset@1",
    "builtin.cc-wire-removal@1",
    "builtin.cell-pattern@1",
    "builtin.change-color@1",
    "builtin.change-to-color@1",
    "builtin.channel-blur@1",
    "builtin.channel-combiner@1",
    "builtin.channel-mixer@1",
    "builtin.checkerboard@1",
    "builtin.cineon-converter@1",
    "builtin.circle@1",
    "builtin.color-balance-hls@1",
    "builtin.color-balance@1",
    "builtin.color-difference-key@1",
    "builtin.color-emboss@1",
    "builtin.color-key@1",
    "builtin.color-link@1",
    "builtin.color-range@1",
    "builtin.color-stabilizer@1",
    "builtin.colorama@1",
    "builtin.compound-arithmetic@1",
    "builtin.compound-blur@1",
    "builtin.contour-paint@1",
    "builtin.control-angle@1",
    "builtin.control-checkbox@1",
    "builtin.control-color@1",
    "builtin.control-dropdown@1",
    "builtin.control-layer@1",
    "builtin.control-point-3d@1",
    "builtin.control-point@1",
    "builtin.control-slider@1",
    "builtin.corner-pin@1",
    "builtin.cryptomatte@1",
    "builtin.curl-noise@1",
    "builtin.curves@1",
    "builtin.depth-field@1",
    "builtin.depth-matte@1",
    "builtin.difference-matte@1",
    "builtin.directional-blur@1",
    "builtin.displacement-map@1",
    "builtin.dissolve@1",
    "builtin.drizzle@1",
    "builtin.drop-shadow@1",
    "builtin.dust-scratches@1",
    "builtin.echo@1",
    "builtin.ellipse@1",
    "builtin.emboss@1",
    "builtin.equalize@1",
    "builtin.exposure@1",
    "builtin.extract@1",
    "builtin.extractor@1",
    "builtin.eyedropper-fill@1",
    "builtin.fill@1",
    "builtin.find-edges@1",
    "builtin.foam@1",
    "builtin.fog-3d@1",
    "builtin.force-motion-blur@1",
    "builtin.four-color-gradient@1",
    "builtin.fractal-noise@1",
    "builtin.fractal@1",
    "builtin.gamma-pedestal-gain@1",
    "builtin.gaussian-blur-legacy@1",
    "builtin.gaussian-blur@1",
    "builtin.glass-wipe-transition@1",
    "builtin.glow@1",
    "builtin.gradient-wipe@1",
    "builtin.grid-wipe-transition@1",
    "builtin.grid-wipe@1",
    "builtin.grid@1",
    "builtin.grow-bounds@1",
    "builtin.hair@1",
    "builtin.hdr-compander@1",
    "builtin.hdr-tonemap@1",
    "builtin.high-low-pass@1",
    "builtin.hue-saturation@1",
    "builtin.id-matte@1",
    "builtin.identifier@1",
    "builtin.image-wipe-transition@1",
    "builtin.image-wipe@1",
    "builtin.inner-outer-key@1",
    "builtin.invert@1",
    "builtin.iris-wipe-transition@1",
    "builtin.iris-wipe@1",
    "builtin.jaws-transition@1",
    "builtin.jaws@1",
    "builtin.key-cleaner@1",
    "builtin.leave-color@1",
    "builtin.legacy-spill-suppressor@1",
    "builtin.lens-flare@1",
    "builtin.levels-individual@1",
    "builtin.levels@1",
    "builtin.light-wipe-transition@1",
    "builtin.light-wipe@1",
    "builtin.lightning@1",
    "builtin.line-sweep-transition@1",
    "builtin.line-sweep@1",
    "builtin.linear-color-key@1",
    "builtin.linear-dissolve@1",
    "builtin.linear-hdr@1",
    "builtin.linear-wipe@1",
    "builtin.liquify@1",
    "builtin.luma-key@1",
    "builtin.lumetri-basic@1",
    "builtin.magnify@1",
    "builtin.match-grain@1",
    "builtin.matte-choker@1",
    "builtin.median-legacy@1",
    "builtin.median@1",
    "builtin.mesh-warp@1",
    "builtin.minimax@1",
    "builtin.mirror@1",
    "builtin.mosaic@1",
    "builtin.motion-tile@1",
    "builtin.mr-mercury@1",
    "builtin.noise-alpha@1",
    "builtin.noise-hls-auto@1",
    "builtin.noise-hls@1",
    "builtin.noise@1",
    "builtin.numbers@1",
    "builtin.ocio-cdl@1",
    "builtin.ocio-color-space@1",
    "builtin.ocio-display@1",
    "builtin.ocio-file@1",
    "builtin.ocio-look@1",
    "builtin.offset@1",
    "builtin.optics-compensation@1",
    "builtin.paint-bucket@1",
    "builtin.parametric-eq@1",
    "builtin.particle-playground@1",
    "builtin.particle-systems@1",
    "builtin.particle-world@1",
    "builtin.path-text@1",
    "builtin.photo-filter@1",
    "builtin.pixel-motion-blur@1",
    "builtin.pixel-polly@1",
    "builtin.polar@1",
    "builtin.posterize-time@1",
    "builtin.posterize@1",
    "builtin.profile-convert@1",
    "builtin.push@1",
    "builtin.radial-blur@1",
    "builtin.radial-scale-wipe-transition@1",
    "builtin.radial-scale-wipe@1",
    "builtin.radial-shadow@1",
    "builtin.radial-wipe@1",
    "builtin.radio-waves@1",
    "builtin.rainfall@1",
    "builtin.ramp@1",
    "builtin.reduce-interlace-flicker@1",
    "builtin.refine-hard-matte@1",
    "builtin.refine-soft-matte@1",
    "builtin.remove-color-matting@1",
    "builtin.remove-grain@1",
    "builtin.reshape@1",
    "builtin.ripple@1",
    "builtin.rolling-shutter@1",
    "builtin.roughen-edges@1",
    "builtin.saturate@1",
    "builtin.scale-wipe@1",
    "builtin.scatter@1",
    "builtin.scatterize@1",
    "builtin.screen-key@1",
    "builtin.scribble@1",
    "builtin.selective-color@1",
    "builtin.set-channels@1",
    "builtin.set-matte@1",
    "builtin.shadow-highlight-temporal@1",
    "builtin.shadow-highlight@1",
    "builtin.sharpen@1",
    "builtin.shatter@1",
    "builtin.shift-channels@1",
    "builtin.simple-choker@1",
    "builtin.smart-blur@1",
    "builtin.smear@1",
    "builtin.snowfall@1",
    "builtin.solid-composite@1",
    "builtin.source-offset@1",
    "builtin.spherize@1",
    "builtin.spill-suppressor@1",
    "builtin.star-burst@1",
    "builtin.stereo-mixer@1",
    "builtin.strobe@1",
    "builtin.stroke@1",
    "builtin.texturize@1",
    "builtin.threshold@1",
    "builtin.time-difference@1",
    "builtin.time-displacement@1",
    "builtin.timecode@1",
    "builtin.timewarp@1",
    "builtin.tint@1",
    "builtin.transform@1",
    "builtin.tritone@1",
    "builtin.turbulent-displace@1",
    "builtin.turbulent-noise@1",
    "builtin.twirl@1",
    "builtin.twister-transition@1",
    "builtin.twister@1",
    "builtin.unmult@1",
    "builtin.unsharp-mask@1",
    "builtin.upscale@1",
    "builtin.vegas@1",
    "builtin.venetian-blinds@1",
    "builtin.vibrance@1",
    "builtin.video-limiter@1",
    "builtin.vr-blur@1",
    "builtin.vr-chromatic-aberration@1",
    "builtin.vr-color-gradients@1",
    "builtin.vr-converter@1",
    "builtin.vr-denoise@1",
    "builtin.vr-digital-glitch@1",
    "builtin.vr-fractal-noise@1",
    "builtin.vr-glow@1",
    "builtin.vr-plane-to-sphere@1",
    "builtin.vr-rotate-sphere@1",
    "builtin.vr-sharpen@1",
    "builtin.vr-sphere-to-plane@1",
    "builtin.warp-stabilizer@1",
    "builtin.warp@1",
    "builtin.warpomatic-transition@1",
    "builtin.wave-warp@1",
    "builtin.wave-world@1",
    "builtin.wide-time@1",
    "builtin.wipe@1",
    "builtin.write-on@1",
    "builtin.zoom@1",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EffectCategory {
    ColorCorrection,
    ColorManagementOcio,
    BlurAndSharpen,
    DistortAndTransform,
    KeyingAndMatte,
    ChannelAndComposite,
    PerspectiveAnd3D,
    StylizeAndGrain,
    GenerateAndText,
    SimulationAndParticles,
    TimeAndTracking,
    ImmersiveVr360,
    TransitionTwoInput,
    ClipWipeReveal,
    AudioDsp,
    UtilityAndControls,
}

impl EffectCategory {
    pub fn display_zh(self) -> &'static str {
        match self {
            Self::ColorCorrection => "色彩校正 (Color)",
            Self::ColorManagementOcio => "OCIO / ACES / Log 色彩管理",
            Self::BlurAndSharpen => "模糊与锐化 (Blur & Sharpen)",
            Self::DistortAndTransform => "扭曲与变换 (Distort)",
            Self::KeyingAndMatte => "抠像与遮罩 (Keying & Matte)",
            Self::ChannelAndComposite => "通道与混合 (Channel)",
            Self::PerspectiveAnd3D => "透视与 3D 光影",
            Self::StylizeAndGrain => "风格化与胶片颗粒",
            Self::GenerateAndText => "生成器、光效与文字",
            Self::SimulationAndParticles => "粒子与物理模拟",
            Self::TimeAndTracking => "时间重映射与跟踪稳定",
            Self::ImmersiveVr360 => "VR 360 全景特效",
            Self::TransitionTwoInput => "双片段转场 (Transitions)",
            Self::ClipWipeReveal => "单片段擦除显露 (Wipes)",
            Self::AudioDsp => "音频母带与 DSP (Accelerate)",
            Self::UtilityAndControls => "表达式控制器与边界工具",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EffectStage {
    MetalPixelPass,
    TransitionBlendPass,
    AudioAcceleratePass,
    MetadataControlPass,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum EffectParamKind {
    Float {
        min: f64,
        max: f64,
        default: f64,
    },
    Int {
        min: i64,
        max: i64,
        default: i64,
    },
    Bool {
        default: bool,
    },
    ColorHex {
        default: String,
    },
    Enum {
        options: Vec<String>,
        default: String,
    },
    String {
        default: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EffectParamSpec {
    pub name: String,
    pub label: String,
    pub kind: EffectParamKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EffectManifest {
    pub id: String,
    pub name: String,
    pub category: EffectCategory,
    pub stage: EffectStage,
    pub apple_backend: String,
    pub summary: String,
    pub params: Vec<EffectParamSpec>,
}

pub struct EffectCatalog {
    by_id: HashMap<String, EffectManifest>,
    ordered: Vec<EffectManifest>,
}

static CATALOG: OnceLock<EffectCatalog> = OnceLock::new();

pub fn global_catalog() -> &'static EffectCatalog {
    CATALOG.get_or_init(EffectCatalog::build)
}

impl EffectCatalog {
    pub fn build() -> Self {
        let mut ordered = Vec::with_capacity(ALL_328_EFFECT_IDS.len());
        let mut by_id = HashMap::with_capacity(ALL_328_EFFECT_IDS.len());
        for &id in ALL_328_EFFECT_IDS {
            let manifest = build_manifest_for_id(id);
            by_id.insert(id.to_string(), manifest.clone());
            ordered.push(manifest);
        }
        Self { by_id, ordered }
    }

    pub fn len(&self) -> usize {
        self.ordered.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ordered.is_empty()
    }

    pub fn contains(&self, id: &str) -> bool {
        self.by_id.contains_key(id)
    }

    pub fn get(&self, id: &str) -> Option<&EffectManifest> {
        self.by_id.get(id)
    }

    pub fn all(&self) -> &[EffectManifest] {
        &self.ordered
    }

    pub fn search(&self, query: &str) -> Vec<&EffectManifest> {
        let q = query.trim().to_lowercase();
        if q.is_empty() {
            return self.ordered.iter().collect();
        }
        let tokens: Vec<&str> = q.split_whitespace().collect();
        self.ordered
            .iter()
            .filter(|m| {
                let hay = format!(
                    "{} {} {} {}",
                    m.id,
                    m.name,
                    m.category.display_zh(),
                    m.summary
                )
                .to_lowercase();
                tokens.iter().all(|t| hay.contains(t))
            })
            .collect()
    }
}

fn float_param(name: &str, label: &str, min: f64, max: f64, default: f64) -> EffectParamSpec {
    EffectParamSpec {
        name: name.to_string(),
        label: label.to_string(),
        kind: EffectParamKind::Float { min, max, default },
    }
}

fn bool_param(name: &str, label: &str, default: bool) -> EffectParamSpec {
    EffectParamSpec {
        name: name.to_string(),
        label: label.to_string(),
        kind: EffectParamKind::Bool { default },
    }
}

fn color_param(name: &str, label: &str, default: &str) -> EffectParamSpec {
    EffectParamSpec {
        name: name.to_string(),
        label: label.to_string(),
        kind: EffectParamKind::ColorHex {
            default: default.to_string(),
        },
    }
}

fn enum_param(name: &str, label: &str, options: &[&str], default: &str) -> EffectParamSpec {
    EffectParamSpec {
        name: name.to_string(),
        label: label.to_string(),
        kind: EffectParamKind::Enum {
            options: options.iter().map(|s| (*s).to_string()).collect(),
            default: default.to_string(),
        },
    }
}

fn humanize_slug(slug: &str) -> String {
    slug.split('-')
        .map(|w| match w {
            "cc" => "CC".to_string(),
            "vr" => "VR".to_string(),
            "ocio" => "OCIO".to_string(),
            "hdr" => "HDR".to_string(),
            "hls" => "HLS".to_string(),
            "rgb" => "RGB".to_string(),
            "eq" => "EQ".to_string(),
            "lut" => "LUT".to_string(),
            "3d" => "3D".to_string(),
            "id" => "ID".to_string(),
            other => {
                let mut ch = other.chars();
                match ch.next() {
                    Some(first) => first.to_uppercase().collect::<String>() + ch.as_str(),
                    None => String::new(),
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn build_manifest_for_id(id: &str) -> EffectManifest {
    let slug = id
        .strip_prefix("builtin.")
        .and_then(|s| s.strip_suffix("@1"))
        .unwrap_or(id);
    let name = humanize_slug(slug);

    // 1. Audio DSP family (15 nodes)
    if matches!(
        slug,
        "audio-compressor"
            | "audio-deesser"
            | "audio-delay"
            | "audio-distortion"
            | "audio-flanger"
            | "audio-gate"
            | "audio-modulator"
            | "audio-pulse"
            | "audio-reverb"
            | "audio-reverse"
            | "audio-tone"
            | "bass-treble"
            | "high-low-pass"
            | "parametric-eq"
            | "stereo-mixer"
    ) {
        let params = match slug {
            "audio-compressor" => vec![
                float_param("threshold_db", "Threshold (dB)", -60.0, 0.0, -18.0),
                float_param("ratio", "Ratio", 1.0, 20.0, 4.0),
                float_param("attack_ms", "Attack (ms)", 0.1, 200.0, 10.0),
                float_param("release_ms", "Release (ms)", 10.0, 2000.0, 120.0),
                float_param("makeup_db", "Makeup Gain (dB)", -12.0, 24.0, 3.0),
            ],
            "parametric-eq" => vec![
                float_param("low_gain_db", "Low Shelf (dB)", -18.0, 18.0, 0.0),
                float_param(
                    "presence_freq_hz",
                    "Presence Freq (Hz)",
                    200.0,
                    12000.0,
                    3200.0,
                ),
                float_param("presence_cut_db", "Presence Gain (dB)", -18.0, 18.0, 0.0),
                float_param("high_gain_db", "High Shelf (dB)", -18.0, 18.0, 0.0),
            ],
            "audio-reverb" => vec![
                float_param("room_size", "Room Size", 0.0, 1.0, 0.45),
                float_param("damping", "Damping", 0.0, 1.0, 0.5),
                float_param("mix", "Wet Mix", 0.0, 1.0, 0.22),
            ],
            _ => vec![
                float_param("amount", "Amount", -24.0, 24.0, 0.0),
                float_param("frequency_hz", "Frequency (Hz)", 20.0, 20000.0, 1000.0),
                float_param("mix", "Dry/Wet Mix", 0.0, 1.0, 1.0),
            ],
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::AudioDsp,
            stage: EffectStage::AudioAcceleratePass,
            apple_backend: "Accelerate.framework (vDSP Biquad & Dynamics)".to_string(),
            summary: format!("Apple Silicon Accelerate vDSP real-time audio processor ({slug})"),
            params,
        };
    }

    // 2. Two-input Transitions (16 nodes)
    if slug.ends_with("-transition")
        || matches!(slug, "dissolve" | "linear-dissolve" | "push" | "wipe")
    {
        let params = vec![
            enum_param(
                "easing",
                "Easing",
                &["linear", "smooth", "ease-in", "ease-out"],
                "smooth",
            ),
            enum_param(
                "direction",
                "Direction",
                &["left", "right", "up", "down"],
                "left",
            ),
            float_param("softness", "Edge Softness", 0.0, 100.0, 10.0),
            float_param("displacement", "Displacement", 0.0, 100.0, 25.0),
        ];
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::TransitionTwoInput,
            stage: EffectStage::TransitionBlendPass,
            apple_backend: "Metal Dual-Texture Transition Shader".to_string(),
            summary: format!("Two-clip Metal GPU cut/overlap pixel transition ({slug})"),
            params,
        };
    }

    // 3. Expression Controls & Bounds Utilities
    if slug.starts_with("control-") || matches!(slug, "adjustment" | "grow-bounds") {
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::UtilityAndControls,
            stage: EffectStage::MetadataControlPass,
            apple_backend: "Viva Parameter Rig & Canvas Bounds Controller".to_string(),
            summary: format!(
                "AE-compatible expression control / working-space bounds node ({slug})"
            ),
            params: vec![float_param(
                "value",
                "Control Value",
                -10000.0,
                10000.0,
                0.0,
            )],
        };
    }

    // 4. OCIO / ACES / Camera Log / HDR Color Management
    if slug.starts_with("ocio-")
        || matches!(
            slug,
            "apply-color-lut"
                | "cineon-converter"
                | "linear-hdr"
                | "hdr-compander"
                | "hdr-tonemap"
                | "profile-convert"
        )
    {
        let params = if slug == "apply-color-lut" {
            vec![
                enum_param(
                    "preset",
                    "Camera Log LUT",
                    &[
                        "sdr-apple",
                        "sdr-apple2",
                        "sdr-sony",
                        "sdr-sony-cine",
                        "sdr-clog2",
                        "sdr-clog3",
                        "sdr-dlog",
                        "sdr-dlog2",
                        "sdr-dlog-pocket4",
                        "sdr-dlogm-pocket3",
                        "sdr-dlogm-avata2",
                        "sdr-flog",
                        "sdr-flog2",
                        "sdr-vlog",
                        "sdr-ilog-luna",
                        "display-linear",
                        "graphics-linear",
                        "linear-display",
                    ],
                    "sdr-apple2",
                ),
                float_param("intensity", "Intensity", 0.0, 1.0, 1.0),
                enum_param(
                    "interpolation",
                    "3D Interpolation",
                    &["tetrahedral", "trilinear"],
                    "tetrahedral",
                ),
            ]
        } else {
            vec![
                float_param("exposure", "Exposure (Stops)", -8.0, 8.0, 0.0),
                float_param("saturation", "Saturation", 0.0, 4.0, 1.0),
                bool_param("inverse", "Inverse Transform", false),
            ]
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::ColorManagementOcio,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "CoreImage CIColorCube + Metal Tetrahedral 3D LUT / ACES".to_string(),
            summary: format!(
                "Scene-linear OCIO / ACES 1.3 / Camera Log color pipeline node ({slug})"
            ),
            params,
        };
    }

    // 5. VR 360 Immersive
    if slug.starts_with("vr-") {
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::ImmersiveVr360,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal Equirectangular Spherical Compute Kernel".to_string(),
            summary: format!("360° seam-aware equirectangular VR video effect ({slug})"),
            params: vec![
                float_param("yaw", "Yaw (deg)", -360.0, 360.0, 0.0),
                float_param("pitch", "Pitch (deg)", -180.0, 180.0, 0.0),
                float_param("roll", "Roll (deg)", -180.0, 180.0, 0.0),
                float_param("amount", "Amount", 0.0, 100.0, 25.0),
                enum_param(
                    "layout",
                    "Stereo Layout",
                    &["mono", "over-under", "side-by-side"],
                    "mono",
                ),
            ],
        };
    }

    // 6. Keying & Matte cleanup
    if matches!(
        slug,
        "screen-key"
            | "color-key"
            | "linear-color-key"
            | "color-difference-key"
            | "color-range"
            | "luma-key"
            | "extract"
            | "inner-outer-key"
            | "difference-matte"
            | "depth-matte"
            | "id-matte"
            | "cryptomatte"
            | "set-matte"
            | "simple-choker"
            | "matte-choker"
            | "refine-hard-matte"
            | "refine-soft-matte"
            | "key-cleaner"
            | "spill-suppressor"
            | "legacy-spill-suppressor"
            | "remove-color-matting"
            | "unmult"
    ) {
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::KeyingAndMatte,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal Chroma/Alpha Matte & Despill Kernel".to_string(),
            summary: format!("Broadcast keying, alpha refinement, and spill suppression ({slug})"),
            params: vec![
                color_param("screen", "Key Color", "#23B856"),
                float_param("tolerance", "Tolerance", 0.0, 1.0, 0.22),
                float_param("softness", "Edge Feather (px)", 0.0, 48.0, 2.5),
                float_param("choke", "Matte Choke (px)", -100.0, 100.0, 0.0),
                float_param("suppression", "Spill Suppression (%)", 0.0, 100.0, 45.0),
            ],
        };
    }

    // 7. Single-clip Wipes
    if slug.ends_with("-wipe")
        || matches!(
            slug,
            "block-dissolve" | "jaws" | "line-sweep" | "twister" | "venetian-blinds"
        )
    {
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::ClipWipeReveal,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal Procedural Alpha Reveal Shader".to_string(),
            summary: format!("Single-clip procedural alpha wipe reveal ({slug})"),
            params: vec![
                float_param("completion", "Completion (%)", 0.0, 100.0, 0.0),
                float_param("angle", "Wipe Angle (deg)", -360.0, 360.0, 90.0),
                float_param("feather", "Feather (px)", 0.0, 200.0, 8.0),
            ],
        };
    }

    // 8. Blur & Sharpen
    if slug.contains("blur")
        || matches!(
            slug,
            "sharpen" | "unsharp-mask" | "reduce-interlace-flicker"
        )
    {
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::BlurAndSharpen,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "MetalPerformanceShaders MPSImageGaussianBlur / Convolution".to_string(),
            summary: format!("Hardware-accelerated spatial/directional convolution ({slug})"),
            params: vec![
                float_param("radius", "Radius (px)", 0.0, 250.0, 8.0),
                float_param("angle", "Direction (deg)", -180.0, 180.0, 0.0),
                float_param("amount", "Strength", 0.0, 5.0, 1.0),
            ],
        };
    }

    // 9. Simulation & Particles
    if matches!(
        slug,
        "card-dance"
            | "caustics"
            | "wave-world"
            | "particle-world"
            | "particle-playground"
            | "particle-systems"
            | "shatter"
            | "pixel-polly"
            | "ball-action"
            | "bubbles"
            | "foam"
            | "mr-mercury"
            | "drizzle"
            | "rainfall"
            | "snowfall"
            | "hair"
            | "cc-blobbylize"
            | "star-burst"
    ) {
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::SimulationAndParticles,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal Deterministic Particle & Wave Solver".to_string(),
            summary: format!("Time-deterministic GPU physical/particle simulation ({slug})"),
            params: vec![
                float_param("birth_rate", "Birth Rate / Density", 0.0, 500.0, 40.0),
                float_param("velocity", "Velocity", 0.0, 20.0, 1.2),
                float_param("gravity", "Gravity", -10.0, 10.0, 0.98),
                float_param("seed", "Deterministic Seed", 0.0, 99999.0, 42.0),
            ],
        };
    }

    // 10. Time, Motion & Analysis Tracking
    if slug.starts_with("analysis-")
        || slug.starts_with("time")
        || matches!(
            slug,
            "echo"
                | "wide-time"
                | "force-motion-blur"
                | "pixel-motion-blur"
                | "source-offset"
                | "camera-tracker"
                | "warp-stabilizer"
                | "cc-wire-removal"
                | "cc-wire-frame-offset"
                | "posterize-time"
        )
    {
        let params = match slug {
            "cc-wire-removal" => vec![
                float_param("from_x", "From X (%)", 0.0, 100.0, 15.0),
                float_param("from_y", "From Y (%)", 0.0, 100.0, 40.0),
                float_param("to_x", "To X (%)", 0.0, 100.0, 85.0),
                float_param("to_y", "To Y (%)", 0.0, 100.0, 58.0),
                float_param("thickness", "Wire Thickness (px)", 1.0, 200.0, 8.0),
                float_param(
                    "smoothness",
                    "Smoothness / Fallback Width",
                    0.0,
                    1000.0,
                    8.0,
                ),
            ],
            "cc-wire-frame-offset" => vec![
                float_param("from_x", "From X (%)", 0.0, 100.0, 15.0),
                float_param("from_y", "From Y (%)", 0.0, 100.0, 40.0),
                float_param("to_x", "To X (%)", 0.0, 100.0, 85.0),
                float_param("to_y", "To Y (%)", 0.0, 100.0, 58.0),
                float_param("thickness", "Wire Thickness (px)", 1.0, 200.0, 8.0),
                float_param(
                    "time_offset",
                    "Clean Plate Time Offset (s)",
                    -5.0,
                    5.0,
                    0.066,
                ),
                float_param(
                    "smoothness",
                    "Smoothness / Fallback Width",
                    0.0,
                    1000.0,
                    8.0,
                ),
            ],
            _ => vec![
                float_param("smoothness", "Smoothness / Amount", 0.0, 1000.0, 50.0),
                float_param("samples", "Temporal Samples", 1.0, 64.0, 8.0),
            ],
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::TimeAndTracking,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Vision Optical Flow + Metal Temporal Accumulator".to_string(),
            summary: format!(
                "Temporal frame blending, motion stabilization, or 3D camera solve ({slug})"
            ),
            params,
        };
    }

    // 11. Perspective & 3D Lighting
    if matches!(
        slug,
        "basic-3d"
            | "bevel-alpha"
            | "bevel-edges"
            | "drop-shadow"
            | "radial-shadow"
            | "cc-cylinder"
            | "cc-sphere"
            | "cc-environment"
            | "cc-spotlight"
            | "3d-glasses"
            | "depth-field"
            | "fog-3d"
            | "aux-channel-extract"
            | "extractor"
            | "identifier"
    ) {
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::PerspectiveAnd3D,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal 3D Surface Projection & Phong Lighting Shader".to_string(),
            summary: format!(
                "3D projection, shadow, bevel, and depth-channel compositing ({slug})"
            ),
            params: vec![
                float_param("rx", "Tilt X (deg)", -360.0, 360.0, 0.0),
                float_param("ry", "Swivel Y (deg)", -360.0, 360.0, 0.0),
                float_param("distance", "Distance / Radius", 0.0, 2000.0, 150.0),
                float_param("opacity", "Shadow / Light Intensity", 0.0, 2.0, 0.75),
            ],
        };
    }

    // 12. Distort & Transform
    if matches!(
        slug,
        "transform"
            | "zoom"
            | "mirror"
            | "offset"
            | "motion-tile"
            | "corner-pin"
            | "cc-power-pin"
            | "bezier-warp"
            | "mesh-warp"
            | "reshape"
            | "liquify"
            | "bulge"
            | "twirl"
            | "ripple"
            | "wave-warp"
            | "turbulent-displace"
            | "displacement-map"
            | "spherize"
            | "polar"
            | "magnify"
            | "optics-compensation"
            | "rolling-shutter"
            | "warp"
            | "cc-bend-it"
            | "cc-bender"
            | "cc-flo-motion"
            | "cc-griddler"
            | "cc-hextile"
            | "cc-kaleida"
            | "cc-lens"
            | "cc-page-turn"
            | "cc-repetile"
            | "cc-ripple-pulse"
            | "cc-slant"
            | "cc-smear"
            | "cc-split"
            | "cc-split-2"
            | "cc-tiler"
            | "smear"
            | "upscale"
    ) {
        let backend = if slug == "upscale" {
            "MetalFX MTLFXSpatialScaler Hardware Super-Resolution"
        } else {
            "Metal UV Displacement & Bicubic Warp Shader"
        };
        let params = if slug == "zoom" {
            vec![
                float_param("from", "From Scale", 0.1, 8.0, 1.0),
                float_param("to", "To Scale", 0.1, 8.0, 1.15),
                float_param("x", "Center X (%)", 0.0, 100.0, 50.0),
                float_param("y", "Center Y (%)", 0.0, 100.0, 50.0),
            ]
        } else {
            vec![
                float_param("amount", "Distortion Amount", -500.0, 500.0, 25.0),
                float_param("scale", "Scale", 0.01, 10.0, 1.0),
                float_param("angle", "Angle (deg)", -360.0, 360.0, 0.0),
            ]
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::DistortAndTransform,
            stage: EffectStage::MetalPixelPass,
            apple_backend: backend.to_string(),
            summary: format!("Geometric UV warp, spatial transform, or MetalFX upscale ({slug})"),
            params,
        };
    }

    // 13. Channel & Composite
    if matches!(
        slug,
        "arithmetic"
            | "compound-arithmetic"
            | "calculations"
            | "blend"
            | "channel-combiner"
            | "channel-mixer"
            | "set-channels"
            | "shift-channels"
            | "solid-composite"
            | "cc-composite"
            | "leave-color"
            | "change-color"
            | "change-to-color"
    ) {
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::ChannelAndComposite,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal RGBA Channel Matrix & Blend Kernel".to_string(),
            summary: format!(
                "Channel swizzling, selective color isolation, and composite math ({slug})"
            ),
            params: vec![
                color_param("color", "Target / Solid Color", "#38BDF8"),
                float_param("blend", "Blend / Tolerance", 0.0, 1.0, 0.5),
            ],
        };
    }

    // 14. Generate, Light & Procedural Text
    if matches!(
        slug,
        "ramp"
            | "four-color-gradient"
            | "fill"
            | "eyedropper-fill"
            | "paint-bucket"
            | "checkerboard"
            | "grid"
            | "circle"
            | "ellipse"
            | "beam"
            | "lens-flare"
            | "advanced-lightning"
            | "lightning"
            | "cell-pattern"
            | "fractal"
            | "fractal-noise"
            | "turbulent-noise"
            | "curl-noise"
            | "radio-waves"
            | "vegas"
            | "stroke"
            | "scribble"
            | "write-on"
            | "basic-text"
            | "path-text"
            | "numbers"
            | "timecode"
            | "cc-light-burst"
            | "cc-light-rays"
            | "cc-light-sweep"
            | "audio-spectrum"
            | "audio-waveform"
    ) {
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::GenerateAndText,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal Procedural Generator & CoreText Vectorizer".to_string(),
            summary: format!(
                "Procedural noise, lighting, gradient, or HUD overlay generator ({slug})"
            ),
            params: vec![
                color_param("primary_color", "Primary Color", "#38BDF8"),
                color_param("secondary_color", "Secondary Color", "#0F172A"),
                float_param("intensity", "Intensity / Opacity", 0.0, 4.0, 1.0),
                float_param("evolution", "Evolution (deg)", 0.0, 3600.0, 0.0),
            ],
        };
    }

    // 15. Color Correction
    if matches!(
        slug,
        "lumetri-basic"
            | "curves"
            | "levels"
            | "levels-individual"
            | "exposure"
            | "vibrance"
            | "hue-saturation"
            | "color-balance"
            | "color-balance-hls"
            | "selective-color"
            | "photo-filter"
            | "tint"
            | "tritone"
            | "colorama"
            | "black-white"
            | "brightness"
            | "brightness-contrast"
            | "saturate"
            | "invert"
            | "posterize"
            | "threshold"
            | "cc-threshold"
            | "cc-threshold-rgb"
            | "cc-toner"
            | "cc-color-offset"
            | "cc-color-neutralizer"
            | "cc-overbrights"
            | "gamma-pedestal-gain"
            | "auto-color"
            | "auto-color-temporal"
            | "auto-contrast"
            | "auto-contrast-temporal"
            | "auto-levels"
            | "auto-levels-temporal"
            | "equalize"
            | "shadow-highlight"
            | "shadow-highlight-temporal"
            | "color-link"
            | "color-stabilizer"
            | "broadcast-colors"
            | "video-limiter"
            | "arbitrary-map"
    ) {
        let params = if slug == "lumetri-basic" {
            vec![
                float_param("exposure", "Exposure (Stops)", -5.0, 5.0, 0.0),
                float_param("contrast", "Contrast", -100.0, 100.0, 0.0),
                float_param("highlights", "Highlights", -100.0, 100.0, 0.0),
                float_param("shadows", "Shadows", -100.0, 100.0, 0.0),
                float_param("vibrance", "Vibrance", -100.0, 100.0, 0.0),
                float_param("saturation", "Saturation (%)", 0.0, 200.0, 100.0),
                float_param("vignette", "Vignette", -5.0, 5.0, 0.0),
            ]
        } else {
            vec![
                float_param("amount", "Amount", -2.0, 4.0, 1.0),
                float_param("contrast", "Contrast", -100.0, 100.0, 0.0),
                float_param("saturation", "Saturation", 0.0, 4.0, 1.0),
            ]
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::ColorCorrection,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "CoreImage + Metal Color Grading Kernel".to_string(),
            summary: format!("Precision SDR/linear color grading and tonal control ({slug})"),
            params,
        };
    }

    // 16. Stylize & Grain (remaining 34 nodes such as glow, add-grain, mosaic, cartoon, vignette, etc.)
    EffectManifest {
        id: id.to_string(),
        name,
        category: EffectCategory::StylizeAndGrain,
        stage: EffectStage::MetalPixelPass,
        apple_backend: "Metal Stylize & Film Emulation Kernel".to_string(),
        summary: format!("AE-grade stylize, glow, film grain, and texture effect ({slug})"),
        params: vec![
            float_param("intensity", "Intensity", 0.0, 4.0, 1.0),
            float_param("radius", "Radius / Size", 0.0, 120.0, 12.0),
            float_param("threshold", "Threshold", 0.0, 1.0, 0.6),
        ],
    }
}
