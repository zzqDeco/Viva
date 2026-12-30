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

fn int_param(name: &str, label: &str, min: i64, max: i64, default: i64) -> EffectParamSpec {
    EffectParamSpec {
        name: name.to_string(),
        label: label.to_string(),
        kind: EffectParamKind::Int { min, max, default },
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

fn string_param(name: &str, label: &str, default: &str) -> EffectParamSpec {
    EffectParamSpec {
        name: name.to_string(),
        label: label.to_string(),
        kind: EffectParamKind::String {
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
                float_param("knee_db", "Soft Knee (dB)", 0.0, 24.0, 4.0),
                float_param("mix", "Dry/Wet Mix", 0.0, 1.0, 1.0),
            ],
            "audio-deesser" => vec![
                float_param("threshold_db", "Threshold (dB)", -60.0, 0.0, -20.0),
                float_param(
                    "frequency_hz",
                    "Sibilance Freq (Hz)",
                    2000.0,
                    16000.0,
                    6500.0,
                ),
                float_param("amount", "Max Cut (dB)", 0.5, 24.0, 6.0),
                float_param("mix", "Dry/Wet Mix", 0.0, 1.0, 1.0),
            ],
            "audio-delay" => vec![
                float_param("delay_ms", "Delay Time (ms)", 1.0, 2000.0, 240.0),
                float_param("feedback", "Feedback", 0.0, 0.92, 0.38),
                float_param("mix", "Wet Mix", 0.0, 1.0, 0.35),
                float_param("frequency_hz", "Damping Freq (Hz)", 200.0, 18000.0, 5500.0),
            ],
            "audio-distortion" => vec![
                float_param("drive", "Drive", 1.0, 30.0, 4.9),
                float_param("frequency_hz", "Tone Lowpass (Hz)", 400.0, 18000.0, 6500.0),
                float_param("mix", "Dry/Wet Mix", 0.0, 1.0, 0.75),
            ],
            "audio-flanger" => vec![
                float_param("rate_hz", "LFO Rate (Hz)", 0.05, 12.0, 0.45),
                float_param("depth_ms", "Sweep Depth (ms)", 0.2, 12.0, 3.5),
                float_param("feedback", "Feedback", -0.85, 0.85, 0.45),
                float_param("mix", "Wet Mix", 0.0, 1.0, 0.5),
            ],
            "audio-gate" => vec![
                float_param("threshold_db", "Threshold (dB)", -72.0, 0.0, -38.0),
                float_param("attack_ms", "Attack (ms)", 0.1, 100.0, 3.0),
                float_param("release_ms", "Release (ms)", 5.0, 2000.0, 90.0),
                float_param("floor_db", "Floor (dB)", -96.0, 0.0, -60.0),
            ],
            "audio-modulator" => vec![
                float_param("frequency_hz", "Carrier Freq (Hz)", 0.5, 4000.0, 120.0),
                float_param("depth", "Depth", 0.0, 1.0, 0.85),
                float_param("mix", "Dry/Wet Mix", 0.0, 1.0, 0.8),
                enum_param("mode", "Modulation Mode", &["ring", "am"], "ring"),
            ],
            "audio-pulse" => vec![
                float_param("rate_hz", "Pulse Rate (Hz)", 0.25, 40.0, 6.0),
                float_param("duty", "Duty Cycle", 0.05, 0.95, 0.5),
                float_param("mix", "Dry/Wet Mix", 0.0, 1.0, 1.0),
            ],
            "audio-reverb" => vec![
                float_param("room_size", "Room Size", 0.0, 1.0, 0.65),
                float_param("damping", "Damping", 0.0, 1.0, 0.45),
                float_param("mix", "Wet Mix", 0.0, 1.0, 0.28),
            ],
            "audio-reverse" => vec![float_param("mix", "Reverse Mix", 0.0, 1.0, 1.0)],
            "audio-tone" => vec![
                float_param("frequency_hz", "Tone Freq (Hz)", 20.0, 16000.0, 440.0),
                float_param("level_db", "Level (dB)", -60.0, 0.0, -12.0),
                float_param("mix", "Tone Mix", 0.0, 1.0, 0.5),
                enum_param(
                    "waveform",
                    "Waveform",
                    &["sine", "square", "sawtooth", "triangle"],
                    "sine",
                ),
            ],
            "bass-treble" => vec![
                float_param("bass_db", "Bass Shelf (dB)", -24.0, 24.0, 0.0),
                float_param("treble_db", "Treble Shelf (dB)", -24.0, 24.0, 0.0),
                float_param("mix", "Dry/Wet Mix", 0.0, 1.0, 1.0),
            ],
            "high-low-pass" => vec![
                float_param("frequency_hz", "Cutoff Freq (Hz)", 20.0, 18000.0, 1200.0),
                enum_param(
                    "mode",
                    "Filter Mode",
                    &["lowpass", "highpass", "bandpass"],
                    "lowpass",
                ),
                float_param("q", "Resonance (Q)", 0.3, 10.0, 0.707),
                float_param("mix", "Dry/Wet Mix", 0.0, 1.0, 1.0),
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
                float_param("q", "Presence Q", 0.3, 12.0, 1.1),
                float_param("high_gain_db", "High Shelf (dB)", -18.0, 18.0, 0.0),
            ],
            "stereo-mixer" => vec![
                float_param("gain_db", "Gain (dB)", -36.0, 24.0, 0.0),
                float_param("pan", "Stereo Pan", -1.0, 1.0, 0.0),
                float_param("width", "Stereo Width", 0.0, 2.5, 1.0),
            ],
            _ => vec![float_param("mix", "Dry/Wet Mix", 0.0, 1.0, 1.0)],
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
        let mut params = vec![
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
        match slug {
            "card-wipe-transition" => {
                params.push(float_param("columns", "Columns", 2.0, 16.0, 6.0));
                params.push(float_param("rows", "Rows", 2.0, 12.0, 4.0));
            }
            "block-dissolve-transition" => {
                params.push(float_param(
                    "block_size",
                    "Block Size (px)",
                    2.0,
                    64.0,
                    10.0,
                ));
            }
            "grid-wipe-transition" => {
                params.push(float_param("tiles", "Grid Tiles", 2.0, 24.0, 8.0));
            }
            _ => {}
        }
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
        let params = match slug {
            "control-checkbox" => vec![bool_param("checked", "Checkbox", false)],
            "control-color" => vec![color_param("color", "Color", "#38BDF8")],
            "control-angle" => vec![float_param("angle", "Angle (deg)", -3600.0, 3600.0, 0.0)],
            "control-point" => vec![
                float_param("x", "Point X", -10000.0, 10000.0, 0.0),
                float_param("y", "Point Y", -10000.0, 10000.0, 0.0),
            ],
            "control-point-3d" | "control-3d-point" => vec![
                float_param("x", "Point X", -10000.0, 10000.0, 0.0),
                float_param("y", "Point Y", -10000.0, 10000.0, 0.0),
                float_param("z", "Point Z", -10000.0, 10000.0, 0.0),
            ],
            "control-dropdown" => vec![int_param("index", "Menu Index", 1, 64, 1)],
            "control-layer" => vec![int_param("layer_index", "Layer Index", 1, 64, 1)],
            "control-slider" => vec![float_param("value", "Slider", -10000.0, 10000.0, 0.0)],
            _ => vec![float_param(
                "value",
                "Control Value",
                -10000.0,
                10000.0,
                0.0,
            )],
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::UtilityAndControls,
            stage: EffectStage::MetadataControlPass,
            apple_backend: "Viva Parameter Rig & Canvas Bounds Controller".to_string(),
            summary: format!(
                "AE-compatible expression control / working-space bounds node ({slug})"
            ),
            params,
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
        let log_presets = &[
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
            "sdr-legal",
            "sdr-srgb",
        ];
        let params = match slug {
            "apply-color-lut" => vec![
                enum_param("preset", "Camera Log LUT", log_presets, "sdr-apple2"),
                float_param("intensity", "Intensity", 0.0, 2.0, 1.0),
                enum_param(
                    "interpolation",
                    "3D Interpolation",
                    &["tetrahedral", "trilinear"],
                    "tetrahedral",
                ),
            ],
            "ocio-file" => vec![
                enum_param("preset", "LUT Preset", log_presets, "sdr-apple2"),
                float_param("intensity", "Intensity", 0.0, 2.0, 1.0),
            ],
            "ocio-color-space" => vec![
                float_param("exposure", "Exposure (Stops)", -8.0, 8.0, 0.0),
                float_param("saturation", "Saturation", 0.0, 4.0, 1.0),
                enum_param(
                    "source_space",
                    "Source Space",
                    &["rec709", "srgb", "acescg", "aces-ap0", "p3-d65", "rec2020"],
                    "rec709",
                ),
                enum_param(
                    "target_space",
                    "Target Space",
                    &["acescg", "aces-ap0", "rec709", "p3-d65", "rec2020"],
                    "acescg",
                ),
                bool_param("inverse", "Inverse Transform", false),
            ],
            "ocio-display" => vec![
                float_param("exposure", "Exposure (Stops)", -8.0, 8.0, 0.0),
                float_param("saturation", "Saturation", 0.0, 4.0, 1.0),
                enum_param("display", "Display", &["srgb", "p3-d65", "rec2020"], "srgb"),
                bool_param("inverse", "Inverse Transform", false),
            ],
            "ocio-look" => vec![
                float_param("exposure", "Exposure (Stops)", -8.0, 8.0, 0.0),
                float_param("saturation", "Saturation", 0.0, 4.0, 1.1),
                bool_param("inverse", "Inverse Transform", false),
            ],
            "ocio-cdl" => vec![
                float_param("exposure", "Exposure (Stops)", -8.0, 8.0, 0.0),
                float_param("slope", "Slope", 0.1, 4.0, 1.0),
                float_param("offset", "Offset", -1.0, 1.0, 0.0),
                float_param("power", "Power", 0.1, 4.0, 1.0),
                float_param("saturation", "Saturation", 0.0, 4.0, 1.0),
                bool_param("inverse", "Inverse Transform", false),
            ],
            "cineon-converter" => vec![
                float_param("exposure", "Exposure (Stops)", -8.0, 8.0, 0.0),
                float_param("ref_black", "Reference Black", 0.0, 400.0, 95.0),
                float_param("ref_white", "Reference White", 400.0, 1023.0, 685.0),
                float_param("gamma", "Film Gamma", 0.2, 2.0, 0.6),
                bool_param("inverse", "Inverse Transform", false),
            ],
            "hdr-compander" => vec![
                float_param("exposure", "Exposure (Stops)", -8.0, 8.0, 0.0),
                float_param("gain", "Headroom Gain", 0.5, 16.0, 2.0),
                float_param("gamma", "Gamma", 0.2, 4.0, 1.0),
                bool_param("inverse", "Inverse Transform", false),
            ],
            "hdr-tonemap" => vec![
                float_param("exposure", "Exposure (Stops)", -8.0, 8.0, 0.0),
                float_param("saturation", "Saturation", 0.0, 4.0, 1.0),
                enum_param(
                    "operator",
                    "Operator",
                    &["aces", "reinhard", "hable"],
                    "aces",
                ),
            ],
            "profile-convert" => vec![
                enum_param(
                    "output_profile",
                    "Output Profile",
                    &["p3-d65", "rec2020", "acescg", "aces-ap0", "srgb"],
                    "p3-d65",
                ),
                enum_param(
                    "input_profile",
                    "Input Profile",
                    &["srgb", "p3-d65", "rec2020", "acescg", "aces-ap0"],
                    "srgb",
                ),
                bool_param("inverse", "Inverse Transform", false),
            ],
            _ => vec![
                float_param("exposure", "Exposure (Stops)", -8.0, 8.0, 0.0),
                float_param("saturation", "Saturation", 0.0, 4.0, 1.0),
                bool_param("inverse", "Inverse Transform", false),
            ],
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
        let params = match slug {
            "vr-rotate-sphere" => vec![
                float_param("yaw", "Yaw (deg)", -360.0, 360.0, 0.0),
                float_param("pitch", "Pitch (deg)", -180.0, 180.0, 0.0),
                float_param("roll", "Roll (deg)", -180.0, 180.0, 0.0),
            ],
            "vr-plane-to-sphere" | "vr-sphere-to-plane" => vec![
                float_param("yaw", "Yaw (deg)", -360.0, 360.0, 0.0),
                float_param("pitch", "Pitch (deg)", -180.0, 180.0, 0.0),
                float_param("roll", "Roll (deg)", -180.0, 180.0, 0.0),
                float_param("amount", "Field of View (deg)", 30.0, 145.0, 90.0),
            ],
            "vr-color-gradients" => vec![
                float_param("amount", "Blend (%)", 0.0, 100.0, 55.0),
                float_param("yaw", "Yaw (deg)", -360.0, 360.0, 0.0),
                float_param("pitch", "Pitch (deg)", -180.0, 180.0, 0.0),
                float_param("roll", "Roll (deg)", -180.0, 180.0, 0.0),
            ],
            "vr-glow" => vec![
                float_param("amount", "Glow Intensity", 0.0, 100.0, 35.0),
                float_param("threshold", "Luma Threshold", 0.0, 0.99, 0.55),
            ],
            "vr-fractal-noise" => vec![float_param("amount", "Blend (%)", 0.0, 100.0, 60.0)],
            "vr-converter" => vec![enum_param(
                "output_layout",
                "Output Projection",
                &["cubemap", "fisheye"],
                "cubemap",
            )],
            _ => vec![float_param("amount", "Amount", 0.0, 100.0, 25.0)],
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::ImmersiveVr360,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal Equirectangular Spherical Compute Kernel".to_string(),
            summary: format!("360° seam-aware equirectangular VR video effect ({slug})"),
            params,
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
        let params = match slug {
            "screen-key" => vec![
                color_param("screen", "Key Color", "#23B856"),
                float_param("tolerance", "Tolerance", 0.01, 1.0, 0.22),
                float_param("softness", "Edge Feather (px)", 0.0, 48.0, 2.5),
                float_param("choke", "Matte Choke (px)", -100.0, 100.0, 0.0),
                float_param("suppression", "Spill Suppression (%)", 0.0, 100.0, 45.0),
            ],
            "color-key" => vec![
                color_param("screen", "Key Color", "#23B856"),
                float_param("tolerance", "Tolerance", 0.01, 1.5, 0.22),
                float_param("softness", "Edge Feather (px)", 0.0, 48.0, 2.5),
            ],
            "linear-color-key" => vec![
                color_param("screen", "Key Color", "#23B856"),
                float_param("tolerance", "Tolerance", 0.01, 1.0, 0.22),
                float_param("softness", "Edge Feather (px)", 0.0, 48.0, 4.0),
                bool_param("keep", "Keep Key Color", false),
            ],
            "color-difference-key" => vec![
                float_param("tolerance", "Black Clip", 0.0, 0.7, 0.12),
                color_param("screen", "Key Color", "#23B856"),
                float_param("softness", "White Clip Softness", 0.0, 48.0, 2.5),
                float_param("suppression", "Spill Suppression (%)", 0.0, 100.0, 45.0),
            ],
            "color-range" => vec![
                color_param("screen", "Key Color", "#23B856"),
                float_param("tolerance", "Fuzziness", 0.02, 1.0, 0.25),
                float_param("softness", "Softness", 0.0, 48.0, 3.0),
                enum_param("color_space", "Color Space", &["lab", "yuv", "rgb"], "lab"),
            ],
            "luma-key" => vec![
                float_param("tolerance", "Luma Threshold", 0.0, 1.0, 0.22),
                float_param("softness", "Feather", 0.0, 48.0, 2.5),
                enum_param("mode", "Key Out", &["darker", "brighter"], "darker"),
            ],
            "extract" => vec![
                float_param("black_point", "Black Point", 0.0, 0.9, 0.15),
                float_param("white_point", "White Point", 0.1, 1.0, 0.92),
                float_param("softness", "Softness", 0.0, 48.0, 4.0),
            ],
            "inner-outer-key" => vec![float_param(
                "tolerance",
                "Affinity Tolerance",
                0.02,
                1.0,
                0.25,
            )],
            "difference-matte" => vec![
                float_param("tolerance", "Tolerance", 0.01, 1.0, 0.15),
                float_param("softness", "Softness", 0.0, 48.0, 3.0),
            ],
            "depth-matte" => vec![
                float_param("tolerance", "Depth Slice", 0.0, 1.0, 0.45),
                float_param("softness", "Feather", 0.0, 48.0, 4.0),
            ],
            "id-matte" => vec![
                color_param("screen", "ID Color", "#23B856"),
                float_param("tolerance", "Tolerance", 0.02, 1.0, 0.25),
            ],
            "cryptomatte" => vec![
                color_param("screen", "Object ID Color", "#23B856"),
                float_param("tolerance", "Tolerance", 0.02, 1.0, 0.30),
            ],
            "set-matte" => vec![
                enum_param(
                    "source",
                    "Matte Channel",
                    &["luma", "red", "green", "blue", "alpha", "invert-luma"],
                    "luma",
                ),
                bool_param("invert", "Invert Matte", false),
            ],
            "simple-choker" => vec![float_param("choke", "Matte Choke (px)", -60.0, 60.0, 10.0)],
            "matte-choker" => vec![
                float_param("choke", "Matte Choke (px)", -60.0, 60.0, 10.0),
                float_param("softness", "Gray-Level Softness", 0.5, 16.0, 2.5),
            ],
            "refine-hard-matte" => vec![
                float_param("choke", "Edge Shift (px)", -60.0, 60.0, 10.0),
                float_param("softness", "Feather", 0.5, 10.0, 1.5),
            ],
            "refine-soft-matte" => {
                vec![float_param("softness", "Edge Radius (px)", 1.0, 16.0, 4.0)]
            }
            "key-cleaner" => vec![float_param(
                "softness",
                "Additional Edge Radius",
                0.5,
                16.0,
                3.0,
            )],
            "spill-suppressor" | "legacy-spill-suppressor" => vec![
                float_param("suppression", "Spill Suppression (%)", 0.0, 100.0, 65.0),
                color_param("screen", "Key Color", "#23B856"),
            ],
            "remove-color-matting" => vec![color_param("screen", "Background Color", "#000000")],
            "unmult" => vec![float_param("amount", "Unmult Amount", 0.0, 1.0, 1.0)],
            _ => vec![float_param("tolerance", "Tolerance", 0.0, 1.0, 0.22)],
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::KeyingAndMatte,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal Chroma/Alpha Matte & Despill Kernel".to_string(),
            summary: format!("Broadcast keying, alpha refinement, and spill suppression ({slug})"),
            params,
        };
    }

    // 7. Single-clip Wipes
    if slug.ends_with("-wipe")
        || matches!(
            slug,
            "block-dissolve" | "jaws" | "line-sweep" | "twister" | "venetian-blinds"
        )
    {
        let mut params = vec![
            float_param("completion", "Completion (%)", 0.0, 100.0, 0.0),
            float_param("angle", "Wipe Angle (deg)", -360.0, 360.0, 90.0),
            float_param("feather", "Feather (px)", 0.0, 200.0, 8.0),
        ];
        match slug {
            "venetian-blinds" => params.push(float_param("width", "Slat Count", 2.0, 64.0, 12.0)),
            "block-dissolve" => {
                params.push(float_param("block_size", "Block Size (px)", 2.0, 64.0, 8.0))
            }
            "grid-wipe" => params.push(float_param("tiles", "Grid Tiles", 2.0, 32.0, 8.0)),
            "iris-wipe" => params.push(float_param("points", "Iris Sides", 3.0, 16.0, 6.0)),
            "jaws" => {
                params.push(float_param("teeth", "Teeth Count", 2.0, 40.0, 10.0));
                params.push(float_param("height", "Tooth Height", 0.02, 0.35, 0.12));
            }
            "scale-wipe" => params.push(float_param("stretch", "Stretch", 1.0, 24.0, 6.0)),
            "radial-scale-wipe" => params.push(float_param("stretch", "Stretch", 1.0, 20.0, 5.0)),
            _ => {}
        }
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::ClipWipeReveal,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal Procedural Alpha Reveal Shader".to_string(),
            summary: format!("Single-clip procedural alpha wipe reveal ({slug})"),
            params,
        };
    }

    // 8. Blur & Sharpen
    if slug.contains("blur")
        || matches!(
            slug,
            "sharpen" | "unsharp-mask" | "reduce-interlace-flicker"
        )
    {
        let params = match slug {
            "gaussian-blur" | "blur" => vec![
                float_param("radius", "Radius (px)", 0.5, 48.0, 6.0),
                float_param("amount", "Blend", 0.0, 1.0, 1.0),
            ],
            "gaussian-blur-legacy" | "cc-cross-blur" | "cc-vector-blur" | "compound-blur" => {
                vec![float_param("radius", "Radius (px)", 1.0, 28.0, 8.0)]
            }
            "box-blur" => vec![
                float_param("radius", "Radius (px)", 1.0, 24.0, 5.0),
                float_param("iterations", "Iterations", 1.0, 3.0, 1.0),
            ],
            "bilateral-blur" => vec![
                float_param("radius", "Radius (px)", 1.0, 8.0, 4.0),
                float_param("threshold", "Color Threshold", 0.02, 0.8, 0.16),
            ],
            "directional-blur" => vec![
                float_param("radius", "Blur Length (px)", 1.0, 64.0, 12.0),
                float_param("angle", "Direction (deg)", -180.0, 180.0, 0.0),
                float_param("amount", "Blend", 0.0, 1.0, 1.0),
            ],
            "radial-blur" => vec![
                float_param("radius", "Amount", 1.0, 60.0, 10.0),
                enum_param("mode", "Type", &["spin", "zoom"], "spin"),
                float_param("center_x", "Center X (%)", 0.0, 100.0, 50.0),
                float_param("center_y", "Center Y (%)", 0.0, 100.0, 50.0),
            ],
            "cc-radial-blur" => vec![
                float_param("radius", "Amount", 1.0, 60.0, 10.0),
                enum_param("mode", "Type", &["zoom", "spin"], "zoom"),
                float_param("center_x", "Center X (%)", 0.0, 100.0, 50.0),
                float_param("center_y", "Center Y (%)", 0.0, 100.0, 50.0),
            ],
            "cc-radial-fast-blur" => vec![
                float_param("radius", "Amount", 2.0, 85.0, 18.0),
                enum_param("mode", "Zoom Mode", &["standard", "brightest"], "standard"),
                float_param("center_x", "Center X (%)", 0.0, 100.0, 50.0),
                float_param("center_y", "Center Y (%)", 0.0, 100.0, 50.0),
            ],
            "channel-blur" => vec![
                float_param("r_radius", "Red Blurriness", 0.5, 24.0, 6.0),
                float_param("g_radius", "Green Blurriness", 0.5, 24.0, 3.0),
                float_param("b_radius", "Blue Blurriness", 0.5, 24.0, 1.5),
            ],
            "smart-blur" => vec![
                float_param("radius", "Radius (px)", 1.0, 7.0, 3.0),
                float_param("threshold", "Threshold", 0.02, 0.8, 0.14),
            ],
            "camera-lens-blur" => vec![
                float_param("radius", "Blur Radius (px)", 1.0, 10.0, 6.0),
                float_param("amount", "Highlight Gain", 0.2, 4.0, 1.2),
                float_param("blades", "Iris Blades", 5.0, 9.0, 6.0),
            ],
            "camera-shake-deblur" => vec![
                float_param("radius", "Shake Length (px)", 1.0, 14.0, 5.0),
                float_param("angle", "Shake Angle (deg)", -180.0, 180.0, 0.0),
                float_param("amount", "Strength", 0.1, 3.0, 1.2),
            ],
            "sharpen" => vec![float_param("amount", "Sharpen Amount", 0.0, 5.0, 1.0)],
            "unsharp-mask" => vec![
                float_param("amount", "Amount", 0.0, 5.0, 1.2),
                float_param("radius", "Radius (px)", 0.5, 24.0, 3.0),
                float_param("threshold", "Threshold", 0.0, 0.5, 0.02),
            ],
            "reduce-interlace-flicker" => {
                vec![float_param("amount", "Softness", 0.0, 2.0, 1.0)]
            }
            _ => vec![
                float_param("radius", "Radius (px)", 0.5, 64.0, 8.0),
                float_param("amount", "Strength", 0.0, 5.0, 1.0),
            ],
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::BlurAndSharpen,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "MetalPerformanceShaders MPSImageGaussianBlur / Convolution".to_string(),
            summary: format!("Hardware-accelerated spatial/directional convolution ({slug})"),
            params,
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
        let params = match slug {
            "shatter" | "pixel-polly" => vec![
                float_param("velocity", "Force Velocity", 0.05, 5.0, 1.2),
                float_param("gravity", "Gravity", -10.0, 10.0, 0.98),
                float_param("seed", "Deterministic Seed", 0.0, 99999.0, 42.0),
            ],
            "card-dance" => vec![float_param("velocity", "Wave Velocity", 0.1, 5.0, 1.2)],
            "mr-mercury" => vec![float_param("gravity", "Gravity Drip", -10.0, 10.0, 0.98)],
            "hair" | "star-burst" => vec![
                float_param("velocity", "Velocity / Length", 0.1, 4.0, 1.2),
                float_param("seed", "Deterministic Seed", 0.0, 99999.0, 42.0),
            ],
            "wave-world" | "caustics" => vec![
                float_param("birth_rate", "Wave Frequency", 10.0, 120.0, 40.0),
                float_param("velocity", "Wave Speed", 0.1, 5.0, 1.2),
            ],
            "bubbles" => vec![
                float_param("birth_rate", "Bubble Count", 6.0, 60.0, 28.0),
                float_param("velocity", "Rise Speed", 0.1, 5.0, 1.2),
                float_param("seed", "Deterministic Seed", 0.0, 99999.0, 42.0),
            ],
            "drizzle" => vec![
                float_param("birth_rate", "Drop Count", 4.0, 32.0, 20.0),
                float_param("seed", "Deterministic Seed", 0.0, 99999.0, 42.0),
            ],
            "foam" | "cc-blobbylize" => vec![
                float_param("birth_rate", "Density / Scale", 10.0, 100.0, 40.0),
                float_param("seed", "Deterministic Seed", 0.0, 99999.0, 42.0),
            ],
            _ => vec![
                float_param("birth_rate", "Birth Rate / Density", 8.0, 120.0, 40.0),
                float_param("velocity", "Velocity", 0.1, 8.0, 1.2),
                float_param("gravity", "Gravity", -10.0, 10.0, 0.98),
                float_param("seed", "Deterministic Seed", 0.0, 99999.0, 42.0),
            ],
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::SimulationAndParticles,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal Deterministic Particle & Wave Solver".to_string(),
            summary: format!("Time-deterministic GPU physical/particle simulation ({slug})"),
            params,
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
            "echo" => vec![
                float_param("echo_time", "Echo Time (s)", 0.016, 0.5, 0.066),
                float_param("samples", "Number of Echoes", 2.0, 16.0, 6.0),
                float_param("decay", "Decay", 0.05, 0.99, 0.68),
                enum_param(
                    "operator",
                    "Echo Operator",
                    &["screen", "add", "average", "maximum"],
                    "screen",
                ),
            ],
            "posterize-time" => vec![float_param("fps", "Frame Rate (fps)", 1.0, 60.0, 12.0)],
            "wide-time" | "timewarp" => vec![
                float_param("samples", "Temporal Samples", 3.0, 15.0, 7.0),
                float_param("frame_step", "Frame Step (s)", 0.008, 0.25, 0.033),
                float_param("smoothness", "Smoothness", 0.0, 200.0, 50.0),
            ],
            "time-difference" => vec![
                float_param("frame_step", "Frame Step (s)", 0.008, 1.0, 0.033),
                float_param("smoothness", "Contrast / Gain Scale", 10.0, 200.0, 50.0),
            ],
            "time-displacement" => vec![
                float_param("max_shift_sec", "Max Time Shift (s)", 0.02, 4.0, 0.5),
                float_param("samples", "Temporal Slices", 5.0, 33.0, 17.0),
            ],
            "warp-stabilizer" => vec![
                float_param("smoothness", "Smoothness (%)", 0.0, 200.0, 50.0),
                float_param("fps", "Analysis FPS", 1.0, 120.0, 30.0),
            ],
            "cc-wire-removal" => vec![
                float_param("from_x", "From X (%)", 0.0, 100.0, 15.0),
                float_param("from_y", "From Y (%)", 0.0, 100.0, 40.0),
                float_param("to_x", "To X (%)", 0.0, 100.0, 85.0),
                float_param("to_y", "To Y (%)", 0.0, 100.0, 58.0),
                float_param("thickness", "Wire Thickness (px)", 1.0, 200.0, 8.0),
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
            ],
            "force-motion-blur" => vec![
                float_param("radius", "Shutter Amount", 1.0, 120.0, 50.0),
                float_param("angle", "Motion Angle (deg)", -180.0, 180.0, 0.0),
                float_param("samples", "Shutter Samples", 3.0, 17.0, 8.0),
            ],
            "pixel-motion-blur" => vec![float_param("radius", "Vector Length", 1.0, 120.0, 40.0)],
            "source-offset" => vec![float_param(
                "smoothness",
                "Horizontal Offset",
                -200.0,
                200.0,
                10.0,
            )],
            "camera-tracker" | "analysis-track" => {
                vec![float_param("markers", "Track Markers", 0.0, 32.0, 12.0)]
            }
            "analysis-depth" => vec![float_param("amount", "Depth Gain", 0.1, 4.0, 1.0)],
            "analysis-mask" => vec![float_param(
                "threshold",
                "Saliency Threshold",
                0.05,
                0.85,
                0.35,
            )],
            "timecode" => vec![
                color_param("primary_color", "Text Color", "#F8FAFC"),
                float_param("fps", "Timebase (fps)", 1.0, 120.0, 30.0),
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
        let params = match slug {
            "basic-3d" => vec![
                float_param("rx", "Tilt X (deg)", -360.0, 360.0, 18.0),
                float_param("ry", "Swivel Y (deg)", -360.0, 360.0, -22.0),
                float_param("distance", "Distance to Image", 45.0, 600.0, 150.0),
                float_param("opacity", "Specular Highlight", 0.0, 2.0, 0.75),
            ],
            "bevel-alpha" => vec![
                float_param("opacity", "Light Intensity", 0.0, 2.0, 0.75),
                float_param("ry", "Light Angle (deg)", -360.0, 360.0, -45.0),
            ],
            "bevel-edges" => vec![
                float_param("distance", "Edge Thickness", 10.0, 200.0, 35.0),
                float_param("opacity", "Light Intensity", 0.0, 2.0, 0.75),
            ],
            "drop-shadow" => vec![
                float_param("distance", "Distance", 12.0, 600.0, 125.0),
                float_param("ry", "Direction (deg)", -360.0, 360.0, 135.0),
                float_param("opacity", "Shadow Opacity", 0.0, 1.0, 0.65),
            ],
            "radial-shadow" => vec![float_param("opacity", "Shadow Opacity", 0.0, 1.0, 0.65)],
            "cc-sphere" => vec![
                float_param("rx", "Rotation X (deg)", -360.0, 360.0, 0.0),
                float_param("ry", "Rotation Y (deg)", -360.0, 360.0, 0.0),
                float_param("distance", "Sphere Radius", 36.0, 175.0, 150.0),
                float_param("opacity", "Light Intensity", 0.0, 2.0, 0.85),
            ],
            "cc-cylinder" => vec![
                float_param("ry", "Rotation Y (deg)", -360.0, 360.0, 0.0),
                float_param("distance", "Cylinder Radius", 38.0, 185.0, 150.0),
                float_param("opacity", "Light Intensity", 0.0, 2.0, 0.85),
            ],
            "cc-environment" => vec![
                float_param("opacity", "Reflection Strength", 0.0, 2.0, 0.55),
                float_param("ry", "Environment Yaw (deg)", -360.0, 360.0, 0.0),
            ],
            "cc-spotlight" => vec![
                float_param("opacity", "Light Intensity", 0.0, 3.0, 1.1),
                float_param("distance", "Cone Angle", 30.0, 360.0, 150.0),
            ],
            "3d-glasses" => vec![float_param(
                "distance",
                "Convergence Shift",
                30.0,
                600.0,
                150.0,
            )],
            "depth-field" => vec![
                float_param("rx", "Focal Plane Tilt", -70.0, 70.0, 0.0),
                float_param("opacity", "Blur Strength", 0.1, 2.0, 0.75),
            ],
            "fog-3d" => vec![
                float_param("opacity", "Fog Density", 0.05, 3.0, 0.75),
                color_param("fog_color", "Fog Color", "#CBD5E1"),
            ],
            "aux-channel-extract" | "extractor" => {
                vec![float_param("opacity", "Channel Gain", 0.1, 4.0, 1.0)]
            }
            "identifier" => vec![float_param(
                "distance",
                "ID Palette Seed",
                1.0,
                1000.0,
                17.0,
            )],
            _ => vec![
                float_param("rx", "Tilt X (deg)", -360.0, 360.0, 0.0),
                float_param("ry", "Swivel Y (deg)", -360.0, 360.0, 0.0),
                float_param("distance", "Distance / Radius", 0.0, 2000.0, 150.0),
                float_param("opacity", "Shadow / Light Intensity", 0.0, 2.0, 0.75),
            ],
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::PerspectiveAnd3D,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal 3D Surface Projection & Phong Lighting Shader".to_string(),
            summary: format!(
                "3D projection, shadow, bevel, and depth-channel compositing ({slug})"
            ),
            params,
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
        let params = match slug {
            "transform" => vec![
                float_param("scale", "Scale", 0.05, 8.0, 1.0),
                float_param("angle", "Rotation (deg)", -360.0, 360.0, 0.0),
                float_param("translate_x", "Translate X (px)", -500.0, 500.0, 0.0),
                float_param("translate_y", "Translate Y (px)", -500.0, 500.0, 0.0),
                float_param("skew", "Skew (deg)", -60.0, 60.0, 0.0),
                float_param("x", "Anchor X (%)", 0.0, 100.0, 50.0),
                float_param("y", "Anchor Y (%)", 0.0, 100.0, 50.0),
            ],
            "zoom" => vec![
                float_param("from", "From Scale", 0.1, 8.0, 1.0),
                float_param("to", "To Scale", 0.1, 8.0, 1.15),
                float_param("x", "Center X (%)", 0.0, 100.0, 50.0),
                float_param("y", "Center Y (%)", 0.0, 100.0, 50.0),
            ],
            "mirror" => vec![
                float_param("angle", "Reflection Angle (deg)", -360.0, 360.0, 0.0),
                float_param("x", "Reflection Center X (%)", 0.0, 100.0, 50.0),
                float_param("y", "Reflection Center Y (%)", 0.0, 100.0, 50.0),
            ],
            "offset" => vec![
                float_param("shift_x", "Shift X (px)", -500.0, 500.0, 25.0),
                float_param("shift_y", "Shift Y (px)", -500.0, 500.0, 0.0),
            ],
            "motion-tile" => vec![
                float_param("scale", "Tile Scale", 0.15, 8.0, 1.0),
                float_param("amount", "Phase Shift (%)", -500.0, 500.0, 0.0),
                bool_param("mirror_edges", "Mirror Edges", true),
            ],
            "twirl" => vec![
                float_param("angle", "Twirl Angle (deg)", -720.0, 720.0, 60.0),
                float_param("scale", "Twirl Radius", 0.1, 2.0, 1.0),
            ],
            "wave-warp" => vec![
                float_param("amount", "Wave Height", -150.0, 150.0, 20.0),
                float_param("scale", "Wave Frequency", 0.2, 5.0, 1.0),
                float_param("angle", "Direction (deg)", -360.0, 360.0, 0.0),
                enum_param(
                    "wave_type",
                    "Wave Type",
                    &["sine", "square", "triangle", "sawtooth"],
                    "sine",
                ),
            ],
            "polar" => vec![
                float_param("amount", "Interpolation (%)", 0.0, 100.0, 100.0),
                enum_param(
                    "mode",
                    "Conversion Type",
                    &["rect-to-polar", "polar-to-rect"],
                    "rect-to-polar",
                ),
            ],
            "magnify" => vec![
                float_param("scale", "Magnification", 0.25, 8.0, 1.8),
                float_param("amount", "Lens Size", 8.0, 72.0, 30.0),
                float_param("center_x", "Center X (%)", 0.0, 100.0, 50.0),
                float_param("center_y", "Center Y (%)", 0.0, 100.0, 50.0),
            ],
            "warp" => vec![
                float_param("amount", "Bend", -180.0, 180.0, 30.0),
                enum_param("style", "Warp Style", &["arc", "flag", "fisheye"], "arc"),
            ],
            "cc-hextile" => vec![
                float_param("scale", "Hex Frequency", 0.3, 4.8, 1.0),
                float_param("angle", "Rotation (deg)", -360.0, 360.0, 0.0),
            ],
            "cc-repetile" => vec![
                float_param("scale", "Expand", 1.0, 6.0, 1.5),
                enum_param("tiling", "Tiling", &["unfold", "repeat"], "unfold"),
            ],
            "cc-tiler" => vec![float_param("scale", "Tile Scale", 0.5, 16.0, 2.0)],
            "upscale" => vec![
                float_param("scale", "Upscale Factor", 1.0, 4.0, 1.25),
                float_param("amount", "Detail Sharpening (%)", 0.0, 150.0, 25.0),
            ],
            _ => vec![
                float_param("amount", "Distortion Amount", -150.0, 150.0, 25.0),
                float_param("scale", "Scale", 0.1, 4.0, 1.0),
                float_param("angle", "Angle (deg)", -360.0, 360.0, 0.0),
            ],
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
        let blend_ops = &[
            "screen",
            "multiply",
            "overlay",
            "soft-light",
            "difference",
            "add",
            "subtract",
            "darken",
            "lighten",
        ];
        let channel_opts = &["red", "green", "blue", "alpha", "luma", "full", "off"];
        let params = match slug {
            "arithmetic" => vec![
                color_param("color", "Operand Color", "#38BDF8"),
                float_param("blend", "Blend", 0.0, 1.0, 0.35),
                enum_param(
                    "operator",
                    "Operator",
                    &["add", "subtract", "multiply", "max", "min", "difference"],
                    "add",
                ),
            ],
            "compound-arithmetic" => vec![
                float_param("blend", "Blend", 0.0, 1.0, 0.5),
                enum_param("operator", "Operator", blend_ops, "screen"),
            ],
            "calculations" => vec![
                color_param("color", "Tint Color", "#38BDF8"),
                float_param("blend", "Opacity", 0.0, 1.0, 0.5),
                enum_param("operator", "Blending Mode", blend_ops, "overlay"),
            ],
            "blend" => vec![
                color_param("color", "Blend Color", "#38BDF8"),
                float_param("blend", "Blend With Original", 0.0, 1.0, 0.4),
                enum_param("mode", "Mode", blend_ops, "overlay"),
            ],
            "channel-combiner" => vec![
                float_param("blend", "Blend", 0.0, 1.0, 1.0),
                enum_param(
                    "mode",
                    "Transform",
                    &["rgb-to-hls", "rgb-to-yuv", "max-rgb"],
                    "rgb-to-hls",
                ),
            ],
            "channel-mixer" => vec![
                float_param("r_r", "Red-Red", -2.0, 2.0, 1.0),
                float_param("g_g", "Green-Green", -2.0, 2.0, 1.0),
                float_param("b_b", "Blue-Blue", -2.0, 2.0, 1.0),
                bool_param("monochrome", "Monochrome", false),
            ],
            "set-channels" => vec![
                enum_param("r", "Set Red To", channel_opts, "red"),
                enum_param("g", "Set Green To", channel_opts, "green"),
                enum_param("b", "Set Blue To", channel_opts, "blue"),
                enum_param("a", "Set Alpha To", channel_opts, "alpha"),
            ],
            "shift-channels" => vec![
                float_param("blend", "Blend", 0.0, 1.0, 1.0),
                enum_param("take_red", "Take Red From", channel_opts, "green"),
                enum_param("take_green", "Take Green From", channel_opts, "blue"),
                enum_param("take_blue", "Take Blue From", channel_opts, "red"),
                enum_param("take_alpha", "Take Alpha From", channel_opts, "alpha"),
            ],
            "solid-composite" => vec![
                color_param("color", "Solid Color", "#0F172A"),
                float_param("blend", "Source Opacity", 0.0, 1.0, 1.0),
            ],
            "cc-composite" => vec![
                float_param("blend", "Opacity", 0.0, 1.0, 0.5),
                enum_param("mode", "Composite Original", blend_ops, "screen"),
                bool_param("rgb_only", "RGB Only", true),
            ],
            "leave-color" => vec![
                color_param("color", "Color To Leave", "#38BDF8"),
                float_param("blend", "Tolerance", 0.02, 1.0, 0.35),
                float_param("softness", "Edge Softness", 0.02, 0.5, 0.15),
                float_param("amount", "Amount To Decolor", 0.0, 1.0, 1.0),
            ],
            "change-color" => vec![
                color_param("color", "Color To Change", "#38BDF8"),
                float_param("blend", "Matching Tolerance", 0.02, 1.0, 0.3),
                float_param("hue_shift", "Hue Transform (deg)", -180.0, 180.0, 90.0),
                float_param("sat_shift", "Saturation Transform", -1.0, 1.0, 0.0),
                float_param("light_shift", "Lightness Transform", -1.0, 1.0, 0.0),
            ],
            "change-to-color" => vec![
                color_param("color", "From Color", "#38BDF8"),
                color_param("to_color", "To Color", "#F97316"),
                float_param("blend", "Tolerance", 0.02, 1.0, 0.35),
            ],
            _ => vec![
                color_param("color", "Target / Solid Color", "#38BDF8"),
                float_param("blend", "Blend / Tolerance", 0.0, 1.0, 0.5),
            ],
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::ChannelAndComposite,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal RGBA Channel Matrix & Blend Kernel".to_string(),
            summary: format!(
                "Channel swizzling, selective color isolation, and composite math ({slug})"
            ),
            params,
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
        let params = match slug {
            "eyedropper-fill" => vec![
                float_param("intensity", "Blend Opacity", 0.0, 1.0, 1.0),
                float_param("x", "Sample X (%)", 0.0, 100.0, 50.0),
                float_param("y", "Sample Y (%)", 0.0, 100.0, 50.0),
            ],
            "ramp" => vec![
                color_param("primary_color", "Start Color", "#38BDF8"),
                color_param("secondary_color", "End Color", "#0F172A"),
                enum_param("shape", "Ramp Shape", &["linear", "radial"], "linear"),
                float_param("intensity", "Opacity", 0.0, 1.0, 1.0),
            ],
            "four-color-gradient" => vec![
                color_param("primary_color", "Top-Left Color", "#38BDF8"),
                color_param("color_2", "Top-Right Color", "#A855F7"),
                color_param("secondary_color", "Bottom-Left Color", "#0F172A"),
                color_param("color_4", "Bottom-Right Color", "#F43F5E"),
                float_param("intensity", "Opacity", 0.0, 1.0, 1.0),
            ],
            "fill" => vec![
                color_param("primary_color", "Fill Color", "#38BDF8"),
                float_param("intensity", "Opacity", 0.0, 1.0, 1.0),
            ],
            "paint-bucket" => vec![
                color_param("primary_color", "Fill Color", "#38BDF8"),
                float_param("tolerance", "Tolerance", 0.02, 0.9, 0.18),
                float_param("intensity", "Opacity", 0.0, 1.0, 1.0),
                float_param("x", "Fill Point X (%)", 0.0, 100.0, 50.0),
                float_param("y", "Fill Point Y (%)", 0.0, 100.0, 50.0),
            ],
            "checkerboard" => vec![
                color_param("primary_color", "Color 1", "#E2E8F0"),
                color_param("secondary_color", "Color 2", "#1E293B"),
                float_param("size", "Square Size (px)", 2.0, 128.0, 16.0),
                float_param("intensity", "Opacity", 0.0, 1.0, 1.0),
            ],
            "grid" => vec![
                color_param("primary_color", "Line Color", "#38BDF8"),
                float_param("spacing", "Spacing (px)", 4.0, 128.0, 24.0),
                float_param("border", "Line Width (px)", 0.5, 8.0, 1.5),
                float_param("intensity", "Opacity", 0.0, 1.0, 0.85),
            ],
            "circle" => vec![
                color_param("primary_color", "Color", "#38BDF8"),
                float_param("radius_x", "Radius", 0.03, 0.95, 0.32),
                float_param("intensity", "Opacity", 0.0, 1.0, 0.9),
            ],
            "ellipse" => vec![
                color_param("primary_color", "Color", "#38BDF8"),
                float_param("radius_x", "Width Radius", 0.03, 0.95, 0.32),
                float_param("radius_y", "Height Radius", 0.03, 0.95, 0.20),
                float_param("intensity", "Opacity", 0.0, 1.0, 0.9),
            ],
            "lens-flare" => vec![
                color_param("primary_color", "Flare Tint", "#FDE68A"),
                float_param("intensity", "Flare Brightness", 0.0, 4.0, 1.0),
                float_param("x", "Flare Center X (%)", 5.0, 95.0, 32.0),
                float_param("y", "Flare Center Y (%)", 5.0, 95.0, 30.0),
            ],
            "cell-pattern" => vec![
                color_param("primary_color", "Primary Color", "#38BDF8"),
                color_param("secondary_color", "Secondary Color", "#0F172A"),
                enum_param(
                    "pattern",
                    "Cell Pattern",
                    &["bubbles", "crystal"],
                    "bubbles",
                ),
                float_param("intensity", "Opacity", 0.0, 1.0, 1.0),
                float_param("evolution", "Evolution (deg)", 0.0, 3600.0, 0.0),
            ],
            "basic-text" | "path-text" => vec![
                color_param("primary_color", "Text Color", "#F8FAFC"),
                float_param("intensity", "Opacity", 0.0, 1.0, 1.0),
                string_param("text", "Text Content", "VIVA STUDIO"),
            ],
            "numbers" => vec![
                color_param("primary_color", "Text Color", "#F8FAFC"),
                float_param("intensity", "Opacity", 0.0, 1.0, 1.0),
                float_param("value", "Value", -10000.0, 10000.0, 125.0),
            ],
            "timecode" => vec![
                color_param("primary_color", "Text Color", "#F8FAFC"),
                float_param("fps", "Timebase (fps)", 1.0, 120.0, 30.0),
            ],
            _ => vec![
                color_param("primary_color", "Primary Color", "#38BDF8"),
                color_param("secondary_color", "Secondary Color", "#0F172A"),
                float_param("intensity", "Intensity / Opacity", 0.0, 4.0, 1.0),
                float_param("evolution", "Evolution (deg)", 0.0, 3600.0, 0.0),
            ],
        };
        return EffectManifest {
            id: id.to_string(),
            name,
            category: EffectCategory::GenerateAndText,
            stage: EffectStage::MetalPixelPass,
            apple_backend: "Metal Procedural Generator & CoreText Vectorizer".to_string(),
            summary: format!(
                "Procedural noise, lighting, gradient, or HUD overlay generator ({slug})"
            ),
            params,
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
        let params = match slug {
            "lumetri-basic" => vec![
                float_param("exposure", "Exposure (Stops)", -5.0, 5.0, 0.0),
                float_param("contrast", "Contrast", -100.0, 100.0, 0.0),
                float_param("highlights", "Highlights", -100.0, 100.0, 0.0),
                float_param("shadows", "Shadows", -100.0, 100.0, 0.0),
                float_param("temperature", "Temperature", -100.0, 100.0, 0.0),
                float_param("tint", "Tint", -100.0, 100.0, 0.0),
                float_param("vibrance", "Vibrance", -100.0, 100.0, 0.0),
                float_param("saturation", "Saturation (%)", 0.0, 200.0, 100.0),
                float_param("vignette", "Vignette", -5.0, 5.0, 0.0),
            ],
            "levels" => vec![
                float_param("in_black", "Input Black", 0.0, 0.95, 0.0),
                float_param("in_white", "Input White", 0.05, 1.0, 1.0),
                float_param("gamma", "Gamma", 0.1, 10.0, 1.0),
                float_param("out_black", "Output Black", 0.0, 1.0, 0.0),
                float_param("out_white", "Output White", 0.0, 1.0, 1.0),
            ],
            "levels-individual" => vec![
                float_param("r_gamma", "Red Gamma", 0.1, 10.0, 1.0),
                float_param("g_gamma", "Green Gamma", 0.1, 10.0, 1.0),
                float_param("b_gamma", "Blue Gamma", 0.1, 10.0, 1.0),
                float_param("r_in_black", "Red Input Black", 0.0, 0.95, 0.0),
                float_param("r_in_white", "Red Input White", 0.05, 1.0, 1.0),
            ],
            "curves" => vec![
                float_param("lift", "Lift", -0.5, 0.5, 0.0),
                float_param("gamma", "Gamma", 0.2, 4.0, 1.0),
                float_param("gain", "Gain", 0.2, 4.0, 1.0),
                float_param("s_contrast", "S-Curve Contrast", -1.0, 1.0, 0.0),
            ],
            "exposure" => vec![
                float_param("exposure", "Exposure (Stops)", -8.0, 8.0, 0.0),
                float_param("offset", "Offset", -0.5, 0.5, 0.0),
                float_param("gamma", "Gamma Correction", 0.1, 6.0, 1.0),
            ],
            "brightness" => vec![float_param(
                "amount",
                "Brightness Multiplier",
                0.0,
                4.0,
                1.0,
            )],
            "brightness-contrast" => vec![
                float_param("brightness", "Brightness", -100.0, 100.0, 0.0),
                float_param("contrast", "Contrast", -100.0, 100.0, 0.0),
            ],
            "saturate" => vec![float_param("saturation", "Saturation", 0.0, 4.0, 1.0)],
            "vibrance" => vec![
                float_param("vibrance", "Vibrance", -2.0, 2.0, 0.0),
                float_param("saturation", "Saturation", 0.0, 4.0, 1.0),
            ],
            "hue-saturation" => vec![
                float_param("hue_deg", "Master Hue (deg)", -180.0, 180.0, 0.0),
                float_param("saturation", "Saturation", 0.0, 4.0, 1.0),
                float_param("lightness", "Lightness", -1.0, 1.0, 0.0),
                bool_param("colorize", "Colorize", false),
            ],
            "color-balance" => vec![
                float_param("shadows_r", "Shadow Red Balance", -100.0, 100.0, 0.0),
                float_param("midtones_g", "Midtone Green Balance", -100.0, 100.0, 0.0),
                float_param("highlights_b", "Highlight Blue Balance", -100.0, 100.0, 0.0),
                bool_param("preserve_luminosity", "Preserve Luminosity", true),
            ],
            "color-balance-hls" => vec![
                float_param("hue", "Hue (deg)", -180.0, 180.0, 0.0),
                float_param("lightness", "Lightness", -100.0, 100.0, 0.0),
                float_param("saturation", "Saturation", 0.0, 4.0, 1.0),
            ],
            "selective-color" => vec![
                float_param("cyan", "Cyan", -100.0, 100.0, 0.0),
                float_param("magenta", "Magenta", -100.0, 100.0, 0.0),
                float_param("yellow", "Yellow", -100.0, 100.0, 0.0),
                float_param("black", "Black", -100.0, 100.0, 0.0),
                enum_param(
                    "target",
                    "Target Colors",
                    &[
                        "reds", "yellows", "greens", "cyans", "blues", "magentas", "whites",
                        "neutrals", "blacks",
                    ],
                    "reds",
                ),
            ],
            "photo-filter" => vec![
                float_param("density", "Density", 0.0, 1.0, 0.25),
                enum_param(
                    "filter",
                    "Filter Preset",
                    &[
                        "warming-85",
                        "warming-81",
                        "cooling-80",
                        "cooling-82",
                        "sepia",
                        "emerald",
                    ],
                    "warming-85",
                ),
                bool_param("preserve_luminosity", "Preserve Luminosity", true),
            ],
            "tint" => vec![
                float_param("amount", "Amount to Tint", 0.0, 1.0, 1.0),
                color_param("map_white", "Map White To", "#F5E6D3"),
                color_param("map_black", "Map Black To", "#0A0F1E"),
            ],
            "tritone" => vec![
                color_param("highlights", "Highlights", "#FEF3C7"),
                color_param("midtones", "Midtones", "#B45309"),
                color_param("shadows", "Shadows", "#0F172A"),
                float_param("blend", "Blend", 0.0, 1.0, 1.0),
            ],
            "colorama" => vec![
                float_param("amount", "Blend", 0.0, 1.0, 1.0),
                float_param("phase_shift", "Phase Shift (deg)", 0.0, 360.0, 0.0),
                float_param("cycles", "Cycle Repetitions", 0.25, 8.0, 1.0),
                enum_param(
                    "palette",
                    "Output Cycle",
                    &["rainbow", "fire", "ocean", "solarize"],
                    "rainbow",
                ),
            ],
            "black-white" => vec![
                float_param("reds", "Reds", -1.0, 2.0, 0.40),
                float_param("yellows", "Yellows", -1.0, 2.0, 0.60),
                float_param("greens", "Greens", -1.0, 2.0, 0.40),
                float_param("cyans", "Cyans", -1.0, 2.0, 0.60),
                float_param("blues", "Blues", -1.0, 2.0, 0.20),
                float_param("magentas", "Magentas", -1.0, 2.0, 0.80),
            ],
            "invert" => vec![
                float_param("amount", "Blend", 0.0, 1.0, 1.0),
                enum_param(
                    "channel",
                    "Channel",
                    &["rgb", "r", "g", "b", "alpha", "hls"],
                    "rgb",
                ),
            ],
            "posterize" => vec![float_param("levels", "Levels", 2.0, 64.0, 6.0)],
            "threshold" => vec![float_param("threshold", "Level", 0.0, 1.0, 0.5)],
            "cc-threshold" => vec![
                float_param("threshold", "Threshold", 0.0, 1.0, 0.5),
                float_param("softness", "Softness", 0.001, 0.5, 0.04),
            ],
            "cc-threshold-rgb" => vec![
                float_param("r_threshold", "Red Threshold", 0.0, 1.0, 0.5),
                float_param("g_threshold", "Green Threshold", 0.0, 1.0, 0.5),
                float_param("b_threshold", "Blue Threshold", 0.0, 1.0, 0.5),
            ],
            "cc-toner" => vec![
                float_param("amount", "Blend", 0.0, 1.0, 1.0),
                color_param("shadows", "Shadows", "#081226"),
                color_param("darktones", "Darktones", "#1E3A5F"),
                color_param("midtones", "Midtones", "#64748B"),
                color_param("brights", "Brights", "#E2B887"),
                color_param("highlights", "Highlights", "#FFFBEB"),
            ],
            "cc-color-offset" => vec![
                float_param("r_offset", "Red Offset", -1.0, 1.0, 0.0),
                float_param("g_offset", "Green Offset", -1.0, 1.0, 0.0),
                float_param("b_offset", "Blue Offset", -1.0, 1.0, 0.0),
                bool_param("wrap", "Wrap Channels", false),
            ],
            "cc-color-neutralizer" => vec![float_param("amount", "Strength", 0.0, 1.0, 0.85)],
            "cc-overbrights" => vec![
                float_param("ceiling", "Ceiling", 0.3, 0.99, 0.88),
                float_param("knee", "Soft Knee", 0.01, 0.4, 0.12),
            ],
            "gamma-pedestal-gain" => vec![
                float_param("gamma", "Gamma", 0.1, 5.0, 1.0),
                float_param("pedestal", "Pedestal", -0.5, 0.5, 0.0),
                float_param("gain", "Gain", 0.1, 4.0, 1.0),
            ],
            "auto-levels" | "auto-contrast" | "auto-color" => vec![
                float_param("amount", "Blend", 0.0, 1.0, 1.0),
                float_param("clip", "Black/White Clip", 0.0, 0.1, 0.005),
            ],
            "auto-levels-temporal" | "auto-contrast-temporal" | "auto-color-temporal" => vec![
                float_param("amount", "Blend", 0.0, 1.0, 1.0),
                float_param("clip", "Black/White Clip", 0.0, 0.1, 0.005),
                float_param("frame_step", "Temporal Step (s)", 0.008, 0.5, 0.033),
            ],
            "equalize" => vec![float_param("amount", "Amount", 0.0, 1.0, 1.0)],
            "shadow-highlight" => vec![
                float_param("shadow_amount", "Shadow Amount (%)", 0.0, 100.0, 35.0),
                float_param("highlight_amount", "Highlight Amount (%)", 0.0, 100.0, 25.0),
            ],
            "shadow-highlight-temporal" => vec![
                float_param("shadow_amount", "Shadow Amount (%)", 0.0, 100.0, 35.0),
                float_param("highlight_amount", "Highlight Amount (%)", 0.0, 100.0, 25.0),
                float_param("frame_step", "Temporal Step (s)", 0.008, 0.5, 0.033),
            ],
            "color-link" => vec![float_param("opacity", "Blend Opacity", 0.0, 1.0, 0.5)],
            "color-stabilizer" => vec![
                float_param("target_mid", "Target Midtone", 0.1, 0.9, 0.5),
                float_param("amount", "Strength", 0.0, 1.0, 0.75),
            ],
            "broadcast-colors" => vec![float_param(
                "max_signal",
                "Max Signal (IRE)",
                95.0,
                130.0,
                110.0,
            )],
            "video-limiter" => vec![bool_param("compress", "Compress To Broadcast Legal", true)],
            "arbitrary-map" => vec![
                float_param("amount", "Blend", 0.0, 1.0, 1.0),
                float_param("frequency", "Wave Frequency", 0.25, 8.0, 1.0),
                float_param("phase", "Phase (rad)", 0.0, std::f64::consts::TAU, 0.0),
            ],
            _ => vec![
                float_param("amount", "Amount", -2.0, 4.0, 1.0),
                float_param("contrast", "Contrast", -100.0, 100.0, 0.0),
                float_param("saturation", "Saturation", 0.0, 4.0, 1.0),
            ],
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

    // 16. Stylize & Grain (remaining 33 nodes such as glow, add-grain, mosaic, cartoon, cc-vignette, etc.)
    let params = match slug {
        "glow" => vec![
            float_param("intensity", "Glow Intensity", 0.0, 4.0, 1.0),
            float_param("radius", "Glow Radius (px)", 1.0, 32.0, 10.0),
            float_param("threshold", "Glow Threshold", 0.0, 0.99, 0.55),
        ],
        "find-edges" => vec![
            float_param("intensity", "Edge Intensity", 0.1, 5.0, 1.4),
            bool_param("invert", "Invert", false),
        ],
        "emboss" | "color-emboss" => vec![
            float_param("intensity", "Relief", 0.1, 6.0, 1.5),
            float_param("angle", "Direction (deg)", -180.0, 180.0, 135.0),
        ],
        "mosaic" => vec![float_param("radius", "Block Size (px)", 2.0, 64.0, 8.0)],
        "cartoon" => vec![float_param("intensity", "Edge Strength", 0.0, 3.0, 1.2)],
        "add-grain" | "match-grain" => vec![
            float_param("intensity", "Grain Intensity", 0.0, 3.0, 0.65),
            float_param("radius", "Grain Size", 4.0, 32.0, 12.0),
        ],
        "remove-grain" => vec![float_param("threshold", "Noise Threshold", 0.03, 0.6, 0.16)],
        "dust-scratches" => vec![float_param("threshold", "Threshold", 0.02, 0.8, 0.12)],
        "noise" | "noise-alpha" | "noise-hls" | "noise-hls-auto" => {
            vec![float_param("intensity", "Noise Amount", 0.0, 3.0, 0.35)]
        }
        "median" | "median-legacy" => vec![float_param("radius", "Radius", 4.0, 12.0, 4.0)],
        "minimax" => vec![
            float_param("radius", "Radius", 4.0, 16.0, 4.0),
            enum_param("operation", "Operation", &["maximum", "minimum"], "maximum"),
        ],
        "cc-vignette" => vec![
            float_param("amount", "Amount", -1.5, 2.0, 0.65),
            float_param("midpoint", "Midpoint", 0.05, 2.0, 0.5),
            float_param("roundness", "Roundness", 0.1, 2.0, 1.0),
            float_param("feather", "Feather", 0.02, 1.5, 0.5),
        ],
        "cc-glass" => vec![
            float_param("intensity", "Specular Intensity", 0.0, 3.0, 1.0),
            float_param("radius", "Displacement", 2.0, 30.0, 12.0),
        ],
        "cc-burn-film" => vec![
            float_param("threshold", "Burn Progress", 0.0, 1.0, 0.42),
            float_param("intensity", "Flame Intensity", 0.2, 3.0, 1.2),
        ],
        "cc-kernel" => vec![
            float_param("k11", "Center Weight", 1.0, 12.0, 5.0),
            float_param("k01", "Top Weight", -4.0, 4.0, -1.0),
            float_param("k10", "Left Weight", -4.0, 4.0, -1.0),
            float_param("k12", "Right Weight", -4.0, 4.0, -1.0),
            float_param("k21", "Bottom Weight", -4.0, 4.0, -1.0),
        ],
        "cc-plastic" | "cc-glue-gun" => vec![float_param(
            "intensity",
            "Highlight Intensity",
            0.0,
            3.0,
            1.0,
        )],
        "cc-threads" | "texturize" => vec![
            float_param("intensity", "Texture Depth", 0.0, 2.0, 0.8),
            float_param("radius", "Pattern Scale", 4.0, 32.0, 12.0),
        ],
        "cc-block-load" => vec![
            float_param("threshold", "Completion", 0.05, 0.99, 0.55),
            float_param("radius", "Max Block Size (px)", 4.0, 64.0, 16.0),
        ],
        "cc-mr-smoothie" => vec![float_param("radius", "Smoothness Radius", 2.0, 25.0, 6.0)],
        "brush-strokes" => vec![float_param("radius", "Stroke Length", 2.0, 26.0, 8.0)],
        "contour-paint" => vec![float_param("radius", "Contour Bands", 4.0, 24.0, 10.0)],
        "roughen-edges" => vec![float_param("radius", "Border Roughness", 2.0, 42.0, 12.0)],
        "scatter" | "scatterize" => vec![float_param("radius", "Scatter Amount", 1.0, 40.0, 8.0)],
        "strobe" => vec![
            float_param("intensity", "Strobe Blend", 0.0, 1.0, 0.75),
            float_param("radius", "Strobe Period", 1.5, 96.0, 12.0),
            float_param("threshold", "Duty Cycle", 0.05, 0.95, 0.6),
            color_param("color", "Strobe Color", "#FFFFFF"),
        ],
        _ => vec![
            float_param("intensity", "Intensity", 0.0, 4.0, 1.0),
            float_param("radius", "Radius / Size", 0.0, 120.0, 12.0),
            float_param("threshold", "Threshold", 0.0, 1.0, 0.6),
        ],
    };
    EffectManifest {
        id: id.to_string(),
        name,
        category: EffectCategory::StylizeAndGrain,
        stage: EffectStage::MetalPixelPass,
        apple_backend: "Metal Stylize & Film Emulation Kernel".to_string(),
        summary: format!("AE-grade stylize, glow, film grain, and texture effect ({slug})"),
        params,
    }
}
