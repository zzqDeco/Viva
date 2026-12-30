//! GPUI 0.3.0 Four-Pane Native Metal NLE Studio Workbench for Viva.

use anyhow::{Result, bail};
use gpui::{
    App, Bounds, Context, FocusHandle, Focusable, KeyDownEvent, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, ObjectFit, Pixels, Render, RenderImage, SharedString, Window,
    div, img, prelude::*, px, rgb,
};
use image::{Frame, RgbaImage};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use smallvec::smallvec;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use viva_acp::{AcpAgentDescriptor, AcpCancelHandle, discover_acp_agents, load_media_map};
use viva_apple_sys::{
    CoreAiHardwareStatus, audio_player_play_wav, audio_player_status, audio_player_stop,
    query_coreai_hardware_status,
};
use viva_coreai::{
    ALL_46_MODEL_IDS, CoreAiExecutionRequest, CoreAiRuntime, MediaMap, global_model_catalog,
};
use viva_effects::{ALL_328_EFFECT_IDS, EffectCategory, global_catalog};
use viva_render::{
    CompositorOptions, ExportFormat, QaReport, RouteCCompositor, export_sequence,
    render_timeline_audio_wav, review_timeline_output_with_root,
};
use viva_timeline::{
    ClipKind, DiagnosticSeverity, EffectInstance, ProjectWorkspace, TimelineDocument,
};

use crate::chat_composer::{ChatComposerState, PersistentAcpBridge};
use crate::inspector_view::default_param_value;
use crate::timeline_view::{TrimDragState, format_smpte};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftTab {
    Assets,
    Effects328,
    CoreAi46,
    Transcript,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectFilter {
    All,
    ColorAndOcio,
    KeyingAndMatte,
    DistortAndBlur,
    Sim3DVr,
    Transitions,
    AudioDsp,
}

impl EffectFilter {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::All => "全部 (328)",
            Self::ColorAndOcio => "调色/Log",
            Self::KeyingAndMatte => "抠像/遮罩",
            Self::DistortAndBlur => "扭曲/模糊",
            Self::Sim3DVr => "粒子/3D/VR",
            Self::Transitions => "转场/擦除",
            Self::AudioDsp => "音频DSP",
        }
    }

    pub(crate) fn matches(self, cat: EffectCategory) -> bool {
        match self {
            Self::All => true,
            Self::ColorAndOcio => matches!(
                cat,
                EffectCategory::ColorCorrection | EffectCategory::ColorManagementOcio
            ),
            Self::KeyingAndMatte => matches!(
                cat,
                EffectCategory::KeyingAndMatte | EffectCategory::ChannelAndComposite
            ),
            Self::DistortAndBlur => matches!(
                cat,
                EffectCategory::DistortAndTransform
                    | EffectCategory::BlurAndSharpen
                    | EffectCategory::StylizeAndGrain
            ),
            Self::Sim3DVr => matches!(
                cat,
                EffectCategory::SimulationAndParticles
                    | EffectCategory::PerspectiveAnd3D
                    | EffectCategory::ImmersiveVr360
                    | EffectCategory::GenerateAndText
                    | EffectCategory::TimeAndTracking
            ),
            Self::Transitions => matches!(
                cat,
                EffectCategory::TransitionTwoInput | EffectCategory::ClipWipeReveal
            ),
            Self::AudioDsp => matches!(
                cat,
                EffectCategory::AudioDsp | EffectCategory::UtilityAndControls
            ),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SmokeTestReport {
    pub status: String,
    pub app: String,
    pub version: String,
    pub timeline_errors: usize,
    pub timeline_warnings: usize,
    pub effects_catalog_count: usize,
    pub coreai_models_count: usize,
    pub frame_width: u32,
    pub frame_height: u32,
    pub bgra_bytes: usize,
    pub render_image_frames: usize,
    pub bgra_channel_swap_verified: bool,
    pub hardware_metal_device: String,
    pub bundle_hash: String,
}

/// Headless verification pipeline for `viva-app --smoke-test` (requires zero GUI display server).
pub fn run_smoke_test() -> Result<SmokeTestReport> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_root =
        std::env::temp_dir().join(format!("viva-app-smoke-{}-{nanos}", std::process::id()));

    let result = (|| -> Result<SmokeTestReport> {
        let workspace = ProjectWorkspace::init_or_open(&tmp_root, "Viva Headless Smoke Test")?;
        let doc = workspace.load_active_timeline()?;

        let effects_cat = global_catalog();
        if effects_cat.len() != 328 || ALL_328_EFFECT_IDS.len() != 328 {
            bail!(
                "Expected 328 effects in catalog, got {} / {}",
                effects_cat.len(),
                ALL_328_EFFECT_IDS.len()
            );
        }
        for &fx_id in ALL_328_EFFECT_IDS {
            if !effects_cat.contains(fx_id) {
                bail!("Missing builtin effect '{fx_id}' in global catalog");
            }
        }

        let models_cat = global_model_catalog();
        if models_cat.len() != 46 || ALL_46_MODEL_IDS.len() != 46 {
            bail!(
                "Expected 46 CoreAI models in catalog, got {} / {}",
                models_cat.len(),
                ALL_46_MODEL_IDS.len()
            );
        }
        for &model_id in ALL_46_MODEL_IDS {
            if models_cat.get(model_id).is_none() {
                bail!("Missing CoreAI model '{model_id}' in global model catalog");
            }
        }

        let diags = doc.validate(|id| effects_cat.contains(id));
        let timeline_errors = diags
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .count();
        let timeline_warnings = diags
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Warning)
            .count();
        if timeline_errors > 0 {
            bail!("Timeline validation failed with {timeline_errors} error(s): {diags:?}");
        }

        let compositor = RouteCCompositor::new();
        let frame = compositor.render_frame(
            &doc,
            1.2,
            &CompositorOptions {
                width: 640,
                height: 360,
                show_safe_zones: true,
                project_root: Some(workspace.root.clone()),
            },
        );
        let expected_bytes = (frame.width as usize) * (frame.height as usize) * 4;
        if frame.data.len() != expected_bytes {
            bail!(
                "Unexpected RGBA frame buffer size: got {}, expected {}",
                frame.data.len(),
                expected_bytes
            );
        }

        let render_img = rgba_frame_to_gpui_image(&frame);
        let render_image_frames = render_img.frame_count();
        if render_image_frames != 1 {
            bail!("Expected 1 frame in GPUI RenderImage, got {render_image_frames}");
        }
        let bgra_slice = render_img
            .as_bytes(0)
            .ok_or_else(|| anyhow::anyhow!("GPUI RenderImage missing frame 0 bytes"))?;
        if bgra_slice.len() != expected_bytes {
            bail!(
                "Unexpected BGRA RenderImage byte count: got {}, expected {}",
                bgra_slice.len(),
                expected_bytes
            );
        }

        // Verify R <-> B swap across sampled pixels
        let mut bgra_channel_swap_verified = true;
        for px_idx in [0_usize, 127, (frame.width * frame.height / 2) as usize] {
            let off = px_idx * 4;
            if off + 3 < frame.data.len() {
                let r = frame.data[off];
                let g = frame.data[off + 1];
                let b = frame.data[off + 2];
                let a = frame.data[off + 3];
                if bgra_slice[off] != b
                    || bgra_slice[off + 1] != g
                    || bgra_slice[off + 2] != r
                    || bgra_slice[off + 3] != a
                {
                    bgra_channel_swap_verified = false;
                    break;
                }
            }
        }
        if !bgra_channel_swap_verified {
            bail!("BGRA RenderImage channel swap verification failed");
        }

        let hardware_metal_device = query_coreai_hardware_status()
            .map(|h| h.metal_device)
            .unwrap_or_else(|_| "Headless / Software Fallback".to_string());

        Ok(SmokeTestReport {
            status: "ok".to_string(),
            app: "viva-app".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            timeline_errors,
            timeline_warnings,
            effects_catalog_count: effects_cat.len(),
            coreai_models_count: models_cat.len(),
            frame_width: frame.width,
            frame_height: frame.height,
            bgra_bytes: bgra_slice.len(),
            render_image_frames,
            bgra_channel_swap_verified,
            hardware_metal_device,
            bundle_hash: doc.seal_bundle_hash(),
        })
    })();

    let _ = std::fs::remove_dir_all(&tmp_root);
    result
}

pub struct VivaWorkbench {
    pub(crate) workspace: ProjectWorkspace,
    pub(crate) doc: TimelineDocument,
    pub(crate) media_map: MediaMap,
    pub(crate) compositor: Arc<RouteCCompositor>,
    pub(crate) hardware: Option<CoreAiHardwareStatus>,

    pub(crate) focus_handle: FocusHandle,
    pub(crate) chat_focus_handle: FocusHandle,

    pub(crate) left_tab: LeftTab,
    pub(crate) effect_filter: EffectFilter,
    pub(crate) playhead_sec: f64,
    pub(crate) is_playing: bool,
    pub(crate) playback_generation: u64,
    pub(crate) show_safe_zones: bool,
    pub(crate) timeline_px_per_sec: f32,
    pub(crate) selected_clip_id: Option<String>,

    pub(crate) ruler_bounds: Arc<Mutex<Option<Bounds<Pixels>>>>,
    pub(crate) is_scrubbing: bool,
    pub(crate) trim_drag: Option<TrimDragState>,

    pub(crate) preview_image: Arc<RenderImage>,
    pub(crate) pending_old_image: Option<Arc<RenderImage>>,

    pub(crate) last_qa: Option<QaReport>,
    pub(crate) status_banner: String,

    pub(crate) acp_agents: Vec<AcpAgentDescriptor>,
    pub(crate) selected_acp_idx: usize,
    pub(crate) acp_busy: bool,
    pub(crate) acp_bridge: PersistentAcpBridge,
    pub(crate) active_cancel_handle: Option<AcpCancelHandle>,
    pub(crate) active_acp_session_id: Option<String>,
    pub(crate) transcribing_asset_id: Option<String>,
    pub(crate) chat: ChatComposerState,
}

impl Drop for VivaWorkbench {
    fn drop(&mut self) {
        let _ = audio_player_stop();
    }
}

/// Returns `true` when `doc` contains at least one enabled audible `<audio>` or unmuted `<video>`
/// clip on a non-muted track.
pub fn timeline_has_audible_clips(doc: &TimelineDocument) -> bool {
    doc.tracks.iter().any(|track| {
        !track.muted
            && track.clips.iter().any(|clip| {
                if clip.disabled || clip.duration <= 0.0 || clip.volume.unwrap_or(1.0) <= 1e-4 {
                    return false;
                }
                matches!(
                    clip.kind,
                    ClipKind::Audio { .. } | ClipKind::Video { muted: false, .. }
                )
            })
    })
}

impl Focusable for VivaWorkbench {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl VivaWorkbench {
    pub fn new(project_root: PathBuf, cx: &mut Context<Self>) -> Self {
        let workspace = ProjectWorkspace::init_or_open(&project_root, "Viva 原生剪辑演示工程")
            .expect("Failed to initialize Viva project workspace");
        let doc = workspace
            .load_active_timeline()
            .unwrap_or_else(|_| TimelineDocument::default_demo("Viva 原生剪辑演示工程"));
        let compositor = Arc::new(RouteCCompositor::new());
        let hardware = query_coreai_hardware_status().ok();
        let acp_agents = discover_acp_agents();

        let first_frame = compositor.render_frame(
            &doc,
            1.2,
            &CompositorOptions {
                width: 640,
                height: 360,
                show_safe_zones: true,
                project_root: Some(workspace.root.clone()),
            },
        );
        let preview_image = rgba_frame_to_gpui_image(&first_frame);

        let mut initial_notes = vec![
            format!(
                "就绪：已加载 328 个 AE 级特效 + 46 个 Apple 原生 CoreAI 模型（{}）",
                hardware
                    .as_ref()
                    .map(|h| h.metal_device.as_str())
                    .unwrap_or("Apple Silicon")
            ),
            format!("时间线源码：{}", workspace.active_timeline_path().display()),
        ];
        if acp_agents.is_empty() {
            initial_notes.push("未在本机 PATH 检测到外部 ACP Agent".to_string());
        } else {
            initial_notes.push(format!(
                "已发现 {} 个标准 ACP Agent（当前选中：{}）",
                acp_agents.len(),
                acp_agents[0].display_name
            ));
        }

        let media_map = load_media_map(&workspace.root);

        Self {
            workspace,
            doc,
            media_map,
            compositor,
            hardware,
            focus_handle: cx.focus_handle(),
            chat_focus_handle: cx.focus_handle(),
            left_tab: LeftTab::Effects328,
            effect_filter: EffectFilter::All,
            playhead_sec: 1.2,
            is_playing: false,
            playback_generation: 0,
            show_safe_zones: true,
            timeline_px_per_sec: 56.0,
            selected_clip_id: Some("shot-a".to_string()),
            ruler_bounds: Arc::new(Mutex::new(None)),
            is_scrubbing: false,
            trim_drag: None,
            preview_image,
            pending_old_image: None,
            last_qa: None,
            status_banner:
                "0 Errors · Space 播放 · ←/→ 逐帧 · Shift+←/→ ±1s · S 分割 · ⌫ 删除 · ⌘Z 撤销"
                    .to_string(),
            acp_agents,
            selected_acp_idx: 0,
            acp_busy: false,
            acp_bridge: PersistentAcpBridge::new(),
            active_cancel_handle: None,
            active_acp_session_id: None,
            transcribing_asset_id: None,
            chat: ChatComposerState::new(initial_notes),
        }
    }

    pub(crate) fn refresh_preview(&mut self) {
        let frame = self.compositor.render_frame(
            &self.doc,
            self.playhead_sec,
            &CompositorOptions {
                width: 640,
                height: 360,
                show_safe_zones: self.show_safe_zones,
                project_root: Some(self.workspace.root.clone()),
            },
        );
        let new_img = rgba_frame_to_gpui_image(&frame);
        let old = std::mem::replace(&mut self.preview_image, new_img);
        self.pending_old_image = Some(old);
    }

    pub(crate) fn commit_doc(&mut self, msg: &str) {
        let cat = global_catalog();
        let diags = self.doc.validate(|id| cat.contains(id));
        let err_count = diags
            .iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .count();
        match self.workspace.write_active_timeline(&self.doc, msg) {
            Ok(rev) => {
                self.status_banner = format!(
                    "{err_count} Errors · 已保存快照 {} · {}",
                    rev.revision_id, msg
                );
            }
            Err(e) => {
                self.status_banner = format!("保存失败: {e}");
            }
        }
        self.refresh_preview();
    }

    pub(crate) fn stop_playback(&mut self) {
        self.is_playing = false;
        self.playback_generation = self.playback_generation.wrapping_add(1);
        let _ = audio_player_stop();
    }

    pub(crate) fn step_playhead(&mut self, delta_sec: f64, cx: &mut Context<Self>) {
        self.stop_playback();
        self.playhead_sec = (self.playhead_sec + delta_sec).clamp(0.0, self.doc.duration);
        self.refresh_preview();
        cx.notify();
    }

    pub(crate) fn handle_stage_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // Never intercept typing when the ACP Chat Input Box holds keyboard focus
        if self.chat_focus_handle.is_focused(window) {
            return;
        }

        let ks = &event.keystroke;
        let mods = ks.modifiers;
        let key = ks.key.as_str();

        // Cmd+Z restores previous revision snapshot
        if mods.platform && !mods.control && !mods.alt && key == "z" {
            self.undo_last_revision(cx);
            cx.stop_propagation();
            return;
        }

        if mods.platform || mods.control || mods.alt {
            return;
        }

        match key {
            "space" => {
                self.toggle_playback(cx);
                cx.stop_propagation();
            }
            "left" => {
                let delta = if mods.shift {
                    -1.0
                } else {
                    -1.0 / self.doc.fps.max(1) as f64
                };
                self.step_playhead(delta, cx);
                cx.stop_propagation();
            }
            "right" => {
                let delta = if mods.shift {
                    1.0
                } else {
                    1.0 / self.doc.fps.max(1) as f64
                };
                self.step_playhead(delta, cx);
                cx.stop_propagation();
            }
            "s" if !mods.shift => {
                self.split_selected_at_playhead(cx);
                cx.stop_propagation();
            }
            "backspace" | "delete" => {
                self.delete_selected_clip(cx);
                cx.stop_propagation();
            }
            _ => {}
        }
    }

    pub(crate) fn toggle_playback(&mut self, cx: &mut Context<Self>) {
        if self.is_playing {
            self.stop_playback();
            cx.notify();
            return;
        }

        self.is_playing = true;
        self.playback_generation = self.playback_generation.wrapping_add(1);
        let generation = self.playback_generation;
        let doc_snapshot = self.doc.clone();
        let workspace_root = self.workspace.root.clone();
        let mix_wav = workspace_root.join(".viva").join("preview-mix.wav");
        let start_playhead = self.playhead_sec.clamp(0.0, self.doc.duration);
        let has_audible = timeline_has_audible_clips(&doc_snapshot);

        cx.spawn(async move |this, cx| {
            let mut audio_mix_ready = false;
            let mut audio_clock_active = false;

            if has_audible {
                let mix_path_bg = mix_wav.clone();
                let root_bg = workspace_root.clone();
                let rendered = cx
                    .background_executor()
                    .spawn(async move {
                        render_timeline_audio_wav(&doc_snapshot, &mix_path_bg, Some(&root_bg))
                    })
                    .await;

                if rendered.is_ok() {
                    let still_active = this
                        .update(cx, |view, _| {
                            view.is_playing && view.playback_generation == generation
                        })
                        .unwrap_or(false);
                    if !still_active {
                        let _ = audio_player_stop();
                        return;
                    }
                    audio_mix_ready = true;
                    audio_clock_active = audio_player_play_wav(&mix_wav, start_playhead)
                        .map(|st| st.is_playing)
                        .unwrap_or(false);
                }
            }

            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(42))
                    .await;
                let keep_going = this
                    .update(cx, |view, cx| {
                        if !view.is_playing || view.playback_generation != generation {
                            return false;
                        }

                        let mut wrapped = false;
                        if let Ok(status) = audio_player_status()
                            && status.is_playing
                        {
                            audio_clock_active = true;
                            view.playhead_sec = status.current_time_sec;
                            if view.playhead_sec >= view.doc.duration - 0.02 {
                                wrapped = true;
                            }
                        } else if audio_clock_active
                            && view.playhead_sec >= (view.doc.duration - 0.15).max(0.0)
                        {
                            // Audio player naturally reached end of mixed timeline -> loop wrap
                            wrapped = true;
                        } else {
                            // Headless host / silent timeline fallback clock
                            view.playhead_sec += 0.042;
                            if view.playhead_sec >= view.doc.duration {
                                wrapped = true;
                            }
                        }

                        if wrapped {
                            let _ = audio_player_stop();
                            view.playhead_sec = 0.0;
                            audio_clock_active = if audio_mix_ready {
                                audio_player_play_wav(&mix_wav, 0.0)
                                    .map(|st| st.is_playing)
                                    .unwrap_or(false)
                            } else {
                                false
                            };
                        }

                        view.refresh_preview();
                        cx.notify();
                        true
                    })
                    .unwrap_or(false);
                if !keep_going {
                    break;
                }
            }
        })
        .detach();

        cx.notify();
    }

    pub(crate) fn split_selected_at_playhead(&mut self, cx: &mut Context<Self>) {
        self.stop_playback();
        let Some(ref target_id) = self.selected_clip_id.clone() else {
            self.status_banner = "请先在时间线上点击选择一个片段".into();
            cx.notify();
            return;
        };
        let t = self.playhead_sec;
        let mut did_split = false;

        let mut used_ids: std::collections::HashSet<String> = self
            .doc
            .tracks
            .iter()
            .flat_map(|tr| tr.clips.iter().map(|c| c.id.clone()))
            .collect();

        for track in &mut self.doc.tracks {
            if let Some(pos) = track.clips.iter().position(|c| &c.id == target_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法分割片段", track.name);
                    cx.notify();
                    return;
                }
                let c = &track.clips[pos];
                if t > c.start + 0.12 && t < c.end() - 0.12 {
                    let first_dur = t - c.start;
                    let second_dur = c.end() - t;
                    let mut right = c.clone();
                    let mut idx = 2_usize;
                    let mut new_id = format!("{}-part{idx}", c.id);
                    while !used_ids.insert(new_id.clone()) {
                        idx += 1;
                        new_id = format!("{}-part{idx}", c.id);
                    }
                    right.id = new_id;
                    right.start = t;
                    right.duration = second_dur;
                    match &mut right.kind {
                        ClipKind::Video { media_start, .. }
                        | ClipKind::Audio { media_start, .. } => {
                            let rate = right.playback_rate.unwrap_or(1.0);
                            *media_start += first_dur * rate;
                        }
                        ClipKind::Component { playback_start, .. } => {
                            *playback_start += first_dur;
                        }
                        ClipKind::Image { .. } => {}
                    }
                    track.clips[pos].duration = first_dur;
                    track.clips.insert(pos + 1, right);
                    did_split = true;
                }
                break;
            }
        }

        if did_split {
            self.commit_doc(&format!("在 {:.2}s 分割片段 {}", t, target_id));
        } else {
            self.status_banner = format!(
                "播放头 ({:.2}s) 不在选中片段 '{}' 内部可分割区间",
                t, target_id
            );
        }
        cx.notify();
    }

    pub(crate) fn delete_selected_clip(&mut self, cx: &mut Context<Self>) {
        self.stop_playback();
        let Some(ref target_id) = self.selected_clip_id.clone() else {
            return;
        };
        let mut removed = false;
        for track in &mut self.doc.tracks {
            if track.clips.iter().any(|c| &c.id == target_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法删除片段", track.name);
                    cx.notify();
                    return;
                }
                let before = track.clips.len();
                track.clips.retain(|c| &c.id != target_id);
                if track.clips.len() < before {
                    removed = true;
                }
            }
        }
        if removed {
            self.doc
                .transitions
                .retain(|tr| &tr.from != target_id && &tr.to != target_id);
            self.doc.apply_main_track_magnet();
            self.selected_clip_id = None;
            self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
            self.commit_doc(&format!("波纹删除片段 {target_id}"));
            cx.notify();
        }
    }

    pub(crate) fn apply_effect_to_selected(&mut self, effect_id: &str, cx: &mut Context<Self>) {
        let Some(ref clip_id) = self.selected_clip_id.clone() else {
            self.status_banner = "请先在下方时间线点击选择一个片段后再添加特效".into();
            cx.notify();
            return;
        };
        let Some(manifest) = global_catalog().get(effect_id) else {
            return;
        };
        let mut default_params = BTreeMap::new();
        for p in &manifest.params {
            default_params.insert(p.name.clone(), default_param_value(&p.kind));
        }

        let mut attached = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| &c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法添加特效", track.name);
                    cx.notify();
                    return;
                }
                clip.effects.push(EffectInstance {
                    id: format!("fx-{}", clip.effects.len() + 1),
                    effect_type: effect_id.to_string(),
                    enabled: true,
                    params: default_params.clone(),
                });
                attached = true;
                break;
            }
        }
        if attached {
            self.commit_doc(&format!("为 {clip_id} 添加特效 {effect_id}"));
            cx.notify();
        }
    }

    pub(crate) fn set_selected_lut_preset(&mut self, preset: &str, cx: &mut Context<Self>) {
        let Some(ref clip_id) = self.selected_clip_id.clone() else {
            return;
        };
        let mut applied = false;
        for track in &mut self.doc.tracks {
            if let Some(clip) = track.clips.iter_mut().find(|c| &c.id == clip_id) {
                if track.locked {
                    self.status_banner = format!("轨道 '{}' 已锁定，无法切换 LUT", track.name);
                    cx.notify();
                    return;
                }
                if let Some(lut_fx) = clip
                    .effects
                    .iter_mut()
                    .find(|e| e.effect_type == "builtin.apply-color-lut@1")
                {
                    lut_fx
                        .params
                        .insert("preset".into(), serde_json::json!(preset));
                } else {
                    clip.effects.push(EffectInstance {
                        id: format!("fx-lut-{}", clip.effects.len() + 1),
                        effect_type: "builtin.apply-color-lut@1".into(),
                        enabled: true,
                        params: BTreeMap::from([("preset".into(), serde_json::json!(preset))]),
                    });
                }
                applied = true;
                break;
            }
        }
        if applied {
            self.commit_doc(&format!("切换相机 Log LUT 为 {preset}"));
            cx.notify();
        }
    }

    pub(crate) fn undo_last_revision(&mut self, cx: &mut Context<Self>) {
        self.stop_playback();
        if let Ok(revs) = self.workspace.list_revisions()
            && revs.len() >= 2
        {
            let prev = &revs[revs.len() - 2];
            if let Ok(restored) = self.workspace.restore_revision(&prev.revision_id) {
                self.doc = restored;
                self.playhead_sec = self.playhead_sec.clamp(0.0, self.doc.duration);
                self.status_banner =
                    format!("已回滚至快照 {} ({})", prev.revision_id, prev.message);
                self.refresh_preview();
                cx.notify();
                return;
            }
        }
        self.status_banner = "当前已是初始版本快照".into();
        cx.notify();
    }

    pub(crate) fn run_export(&mut self, fmt: ExportFormat, rel_out: &str, cx: &mut Context<Self>) {
        let dest = self.workspace.root.join("outputs").join(rel_out);
        match export_sequence(
            &self.compositor,
            &self.doc,
            fmt,
            &dest,
            Some(&self.workspace.root),
        ) {
            Ok(out) => {
                self.status_banner = format!("导出成功: {}", out.output_path.display());
                self.chat.push_system(format!(
                    "导出 {:?} -> {}",
                    out.format,
                    out.output_path.display()
                ));
            }
            Err(e) => {
                self.status_banner = format!("导出失败: {e}");
            }
        }
        cx.notify();
    }

    pub(crate) fn run_coreai_demo(&mut self, model_id: String, cx: &mut Context<Self>) {
        let wav_out = self
            .workspace
            .root
            .join("outputs")
            .join(format!("{model_id}.wav"));
        let req = CoreAiExecutionRequest {
            model_id: model_id.clone(),
            input_path: None,
            output_path: Some(wav_out),
            text_prompt: Some("Viva 原生 Apple CoreAI 神经引擎推理测试".into()),
            language: Some("zh-CN".into()),
            custom_coreai_bundle: None,
        };
        match CoreAiRuntime::execute(&req) {
            Ok(res) => {
                let summary = serde_json::to_string(&res).unwrap_or_default();
                let clipped: String = summary.chars().take(120).collect();
                self.status_banner = format!("CoreAI [{model_id}] 执行完成");
                self.chat
                    .push_system(format!("CoreAI {model_id}: {clipped}"));
            }
            Err(e) => {
                self.chat
                    .push_system(format!("CoreAI {model_id} 提示: {e}"));
            }
        }
        cx.notify();
    }
}

impl Render for VivaWorkbench {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(old_img) = self.pending_old_image.take() {
            let _ = window.drop_image(old_img);
        }

        div()
            .id("viva-workbench-root")
            .track_focus(&self.focus_handle)
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0x090B10))
            .text_color(rgb(0xE2E8F0))
            .text_sm()
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                this.handle_stage_key_down(event, window, cx);
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _: &MouseDownEvent, window, cx| {
                    window.focus(&this.focus_handle, cx);
                    cx.notify();
                }),
            )
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                this.handle_global_mouse_move(event, cx);
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, _, cx| {
                    this.handle_global_mouse_up(event, cx);
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, _, cx| {
                    this.handle_global_mouse_up(event, cx);
                }),
            )
            .child(self.render_header(cx))
            .child(
                div()
                    .flex_1()
                    .flex()
                    .overflow_hidden()
                    .child(self.render_left_browser(cx))
                    .child(self.render_center_stage(cx))
                    .child(self.render_right_panel(window, cx)),
            )
            .child(self.render_status_footer())
    }
}

impl VivaWorkbench {
    fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let gpu_badge = self
            .hardware
            .as_ref()
            .map(|h| format!("{} · CoreAI Ready", h.metal_device))
            .unwrap_or_else(|| "Apple Silicon · CoreAI".to_string());

        div()
            .h(px(48.0))
            .px_4()
            .flex()
            .items_center()
            .justify_between()
            .bg(rgb(0x0F131D))
            .border_b_1()
            .border_color(rgb(0x1E293B))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .child(
                        div()
                            .px_2p5()
                            .py_1()
                            .rounded_md()
                            .bg(rgb(0x0284C7))
                            .text_color(rgb(0xFFFFFF))
                            .text_xs()
                            .child("VIVA STUDIO"),
                    )
                    .child(
                        div()
                            .text_color(rgb(0xF8FAFC))
                            .child(SharedString::from(self.doc.title.clone())),
                    )
                    .child(
                        div()
                            .px_2()
                            .py_0p5()
                            .rounded_sm()
                            .bg(rgb(0x172554))
                            .text_color(rgb(0x7DD3FC))
                            .text_xs()
                            .child(SharedString::from(gpu_badge)),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(action_btn(
                        "btn-magnet",
                        "主轨磁吸",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.doc.apply_main_track_magnet();
                            this.commit_doc("执行主轨磁吸紧凑对齐");
                            cx.notify();
                        }),
                    ))
                    .child(action_btn(
                        "btn-qa",
                        "成片质检",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            let qa = review_timeline_output_with_root(
                                &this.compositor,
                                &this.doc,
                                2.0,
                                Some(&this.workspace.root),
                            );
                            this.status_banner = format!(
                                "QA Review: {} (抽样 {} 帧, 平均亮度 {:.1}, 告警 {} 项)",
                                if qa.passed { "通过" } else { "存在错误" },
                                qa.frames_sampled,
                                qa.mean_luma,
                                qa.issues.len()
                            );
                            this.last_qa = Some(qa);
                            cx.notify();
                        }),
                    ))
                    .child(action_btn(
                        "btn-undo",
                        "回退快照 (⌘Z)",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.undo_last_revision(cx);
                        }),
                    ))
                    .child(action_btn(
                        "btn-fcpxml",
                        "导出 FCPXML",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_export(ExportFormat::Fcpxml, "viva-sequence.fcpxml", cx);
                        }),
                    ))
                    .child(action_btn(
                        "btn-otio",
                        "导出达芬奇 OTIO",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_export(ExportFormat::Otio, "viva-sequence.otio", cx);
                        }),
                    ))
                    .child(action_btn(
                        "btn-jy",
                        "导出剪映草稿",
                        0x1E293B,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_export(ExportFormat::Jianying, "viva-jianying-draft", cx);
                        }),
                    ))
                    .child(action_btn(
                        "btn-mp4",
                        "导出 MP4 (硬件加速)",
                        0x0369A1,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.run_export(ExportFormat::Mp4, "viva-master.mp4", cx);
                        }),
                    )),
            )
    }

    fn render_center_stage(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let tc = format_smpte(self.playhead_sec, self.doc.fps);
        let total_tc = format_smpte(self.doc.duration, self.doc.fps);

        div()
            .flex_1()
            .h_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            // Top: Route-C Metal Preview Monitor
            .child(
                div()
                    .flex_1()
                    .p_3()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .bg(rgb(0x07090E))
                    .child(
                        div()
                            .w(px(640.0))
                            .h(px(360.0))
                            .rounded_lg()
                            .overflow_hidden()
                            .border_1()
                            .border_color(rgb(0x1E293B))
                            .bg(rgb(0x000000))
                            .child(
                                img(Arc::clone(&self.preview_image))
                                    .size_full()
                                    .object_fit(ObjectFit::Contain),
                            ),
                    )
                    // Transport Controls
                    .child(
                        div()
                            .mt_3()
                            .px_4()
                            .py_1p5()
                            .rounded_md()
                            .bg(rgb(0x111622))
                            .border_1()
                            .border_color(rgb(0x1E293B))
                            .flex()
                            .items_center()
                            .gap_2()
                            .child(action_btn(
                                "tr-zero",
                                "⏮ 开头",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.stop_playback();
                                    this.playhead_sec = 0.0;
                                    this.refresh_preview();
                                    cx.notify();
                                }),
                            ))
                            .child(action_btn(
                                "tr-frame-b",
                                "-1帧",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    let step = -1.0 / this.doc.fps.max(1) as f64;
                                    this.step_playhead(step, cx);
                                }),
                            ))
                            .child(action_btn(
                                "tr-play",
                                if self.is_playing {
                                    "⏸ 暂停 (Space)"
                                } else {
                                    "▶ 播放 (Space)"
                                },
                                0x0284C7,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.toggle_playback(cx);
                                }),
                            ))
                            .child(action_btn(
                                "tr-frame-f",
                                "+1帧",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    let step = 1.0 / this.doc.fps.max(1) as f64;
                                    this.step_playhead(step, cx);
                                }),
                            ))
                            .child(action_btn(
                                "tr-split",
                                "✂ 分割 (S)",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.split_selected_at_playhead(cx);
                                }),
                            ))
                            .child(action_btn(
                                "tr-del",
                                "🗑 删除 (⌫)",
                                0x7F1D1D,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.delete_selected_clip(cx);
                                }),
                            ))
                            .child(action_btn(
                                "tr-safe",
                                if self.show_safe_zones {
                                    "安全区: 开"
                                } else {
                                    "安全区: 关"
                                },
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.show_safe_zones = !this.show_safe_zones;
                                    this.refresh_preview();
                                    cx.notify();
                                }),
                            ))
                            .child(
                                div()
                                    .ml_2()
                                    .text_xs()
                                    .text_color(rgb(0x38BDF8))
                                    .child(format!("{tc} / {total_tc}")),
                            ),
                    ),
            )
            // Bottom: Interactive Multi-Track Magnetic Timeline
            .child(self.render_timeline_panel(cx))
    }

    fn render_right_panel(&self, window: &Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .w(px(368.0))
            .h_full()
            .flex()
            .flex_col()
            .bg(rgb(0x0D111A))
            .border_l_1()
            .border_color(rgb(0x1E293B))
            .child(self.render_clip_inspector(cx))
            .child(self.render_acp_chat_panel(window, cx))
    }

    fn render_status_footer(&self) -> impl IntoElement {
        div()
            .h(px(28.0))
            .px_4()
            .flex()
            .items_center()
            .justify_between()
            .bg(rgb(0x0B0E17))
            .border_t_1()
            .border_color(rgb(0x1E293B))
            .text_xs()
            .text_color(rgb(0x94A3B8))
            .child(SharedString::from(self.status_banner.clone()))
            .child(SharedString::from(format!(
                "Bundle: {}",
                &self.doc.seal_bundle_hash()[..20]
            )))
    }
}

pub fn rgba_frame_to_gpui_image(frame: &viva_effects::RgbaFrame) -> Arc<RenderImage> {
    let bgra = frame.to_bgra_bytes();
    let buf = RgbaImage::from_raw(frame.width, frame.height, bgra)
        .expect("Valid BGRA dimensions for GPUI RenderImage");
    Arc::new(RenderImage::new(smallvec![Frame::new(buf)]))
}

pub(crate) fn action_btn<F>(
    id: &'static str,
    label: &'static str,
    bg_hex: u32,
    handler: F,
) -> impl IntoElement
where
    F: Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
{
    div()
        .id(id)
        .px_2p5()
        .py_1()
        .rounded_md()
        .cursor_pointer()
        .bg(rgb(bg_hex))
        .hover(|s| s.opacity(0.85))
        .text_xs()
        .text_color(rgb(0xF8FAFC))
        .on_mouse_down(MouseButton::Left, handler)
        .child(label)
}

pub(crate) fn tab_btn<F>(
    id: &'static str,
    label: &'static str,
    active: bool,
    handler: F,
) -> impl IntoElement
where
    F: Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
{
    div()
        .id(id)
        .px_2()
        .py_1()
        .rounded_md()
        .cursor_pointer()
        .bg(rgb(if active { 0x1E293B } else { 0x0D111A }))
        .text_xs()
        .text_color(rgb(if active { 0x38BDF8 } else { 0x94A3B8 }))
        .on_mouse_down(MouseButton::Left, handler)
        .child(label)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_composer::{ChatComposerState, ChatMessageRole, PersistentAcpBridge};
    use crate::inspector_view::{
        clamp_and_step_param, excise_speech_words, excise_time_span_on_main_track,
        excise_transcript_observation, import_local_media_file, parse_hex_color_rgb,
        transcribe_asset_audio_to_media_map,
    };
    use crate::timeline_view::{
        MIN_CLIP_DURATION_SEC, TrimEdge, compute_trimmed_clip_bounds, format_smpte, scrub_x_to_time,
    };
    use std::collections::HashSet;
    use viva_acp::{AcpPromptResult, AcpStreamEvent, PermissionMode, save_media_map};
    use viva_coreai::{MediaAssetEntry, MediaObservation, WordTimestamp};
    use viva_effects::EffectParamKind;
    use viva_timeline::{Clip, ComponentBackend, Track};

    #[test]
    fn smoke_test_pipeline_passes_and_serializes_json() {
        let report = run_smoke_test().expect("headless smoke test must pass");
        assert_eq!(report.status, "ok");
        assert_eq!(report.timeline_errors, 0);
        assert_eq!(report.effects_catalog_count, 328);
        assert_eq!(report.coreai_models_count, 46);
        assert_eq!(report.frame_width, 640);
        assert_eq!(report.frame_height, 360);
        assert_eq!(report.bgra_bytes, 640 * 360 * 4);
        assert_eq!(report.render_image_frames, 1);
        assert!(report.bgra_channel_swap_verified);

        let serialized = serde_json::to_string(&report).expect("report serializes to JSON");
        let parsed: SmokeTestReport =
            serde_json::from_str(&serialized).expect("report round-trips");
        assert_eq!(parsed, report);
    }

    #[test]
    fn smpte_timecode_formatting_handles_fps_rollover_and_clamping() {
        assert_eq!(format_smpte(0.0, 30), "00:00:00:00");
        assert_eq!(format_smpte(-5.0, 30), "00:00:00:00");
        assert_eq!(format_smpte(f64::NAN, 30), "00:00:00:00");
        assert_eq!(format_smpte(1.5, 30), "00:00:01:15");
        assert_eq!(format_smpte(1.5, 24), "00:00:01:12");
        assert_eq!(format_smpte(65.25, 60), "00:01:05:15");
        assert_eq!(format_smpte(3661.0, 30), "01:01:01:00");
    }

    #[test]
    fn timeline_scrub_and_edge_trim_math() {
        assert!((scrub_x_to_time(550.0, 500.0, 50.0, 15.0) - 1.0).abs() < 1e-6);
        assert!((scrub_x_to_time(400.0, 500.0, 50.0, 15.0) - 0.0).abs() < 1e-6);
        assert!((scrub_x_to_time(2500.0, 500.0, 50.0, 15.0) - 15.0).abs() < 1e-6);

        // Left trim inward by +1.0s advances start, reduces duration, advances media_start
        let (s, d, m) = compute_trimmed_clip_bounds(TrimEdge::Left, 2.0, 5.0, 1.0);
        assert!((s - 3.0).abs() < 1e-6);
        assert!((d - 4.0).abs() < 1e-6);
        assert!((m - 1.0).abs() < 1e-6);

        // Left trim beyond end clamps duration to MIN_CLIP_DURATION_SEC
        let (s2, d2, _) = compute_trimmed_clip_bounds(TrimEdge::Left, 2.0, 5.0, 10.0);
        assert!((d2 - MIN_CLIP_DURATION_SEC).abs() < 1e-6);
        assert!((s2 + d2 - 7.0).abs() < 1e-6);

        // Right trim cannot shrink below MIN_CLIP_DURATION_SEC
        let (s3, d3, m3) = compute_trimmed_clip_bounds(TrimEdge::Right, 2.0, 1.0, -5.0);
        assert!((s3 - 2.0).abs() < 1e-6);
        assert!((d3 - MIN_CLIP_DURATION_SEC).abs() < 1e-6);
        assert!((m3 - 0.0).abs() < 1e-6);
    }

    #[test]
    fn transcript_sentence_excision_splits_trims_and_compacts_magnet() {
        let mut doc = TimelineDocument::default_demo("Speech Cut Test");
        // Demo V1 clips: shot-a [0.0..5.0], shot-b [5.0..11.5], shot-c [11.5..15.0]
        // Excise [0.5, 4.5] inside shot-a -> leaves [0.0..0.5] and [4.5..5.0], compacted to [0.0..0.5] & [0.5..1.0],
        // followed immediately by shot-b at 1.0..7.5 and shot-c at 7.5..11.0!
        let outcome = excise_time_span_on_main_track(&mut doc, 0.5, 4.5);
        assert!(outcome.changed);
        assert_eq!(outcome.split_clips, 1);

        let v1 = doc.tracks.iter().find(|t| t.id == "video-1").unwrap();
        assert_eq!(v1.clips.len(), 4);
        assert!((v1.clips[0].start - 0.0).abs() < 1e-6);
        assert!((v1.clips[0].duration - 0.5).abs() < 1e-6);
        assert!((v1.clips[1].start - 0.5).abs() < 1e-6);
        assert!((v1.clips[1].duration - 0.5).abs() < 1e-6);
        assert!((v1.clips[2].start - 1.0).abs() < 1e-6);
        assert!((v1.clips[3].end() - 11.0).abs() < 1e-6);

        // Verify media_start on the split right half advanced by 4.5s (1.2 + 4.5 = 5.7)
        if let ClipKind::Video { media_start, .. } = &v1.clips[1].kind {
            assert!((*media_start - 5.7).abs() < 1e-6);
        } else {
            panic!("expected video clip");
        }

        // Validate document has 0 compiler errors after excision
        let cat = global_catalog();
        let errs: Vec<_> = doc
            .validate(|id| cat.contains(id))
            .into_iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .collect();
        assert!(errs.is_empty(), "unexpected diagnostics: {errs:?}");
    }

    #[test]
    fn transcript_observation_excision_shifts_subsequent_sentences() {
        let mut doc = TimelineDocument::default_demo("Observation Cut");
        let mut map = MediaMap::demo_populated();
        assert_eq!(map.observations.len(), 2);

        let res =
            excise_transcript_observation(&mut doc, &mut map, "obs_01").expect("obs_01 exists");
        assert!(res.changed);
        assert_eq!(map.observations.len(), 1);
        // obs_02 was [5.2, 11.0]; after removing 4.0s from [0.5, 4.5], it shifts to [1.2, 7.0]
        assert_eq!(map.observations[0].id, "obs_02");
        assert!((map.observations[0].start_sec - 1.2).abs() < 1e-6);
        assert!((map.observations[0].end_sec - 7.0).abs() < 1e-6);

        // Locked V1 prevents excision cleanly
        if let Some(v1) = doc.tracks.iter_mut().find(|t| t.id == "video-1") {
            v1.locked = true;
        }
        let locked_res =
            excise_transcript_observation(&mut doc, &mut map, "obs_02").expect("obs_02 exists");
        assert!(!locked_res.changed);
        assert_eq!(map.observations.len(), 1);
    }

    #[test]
    fn effect_parameter_clamping_and_stepping_all_kinds() {
        // Float clamping at upper and lower bounds
        let float_kind = EffectParamKind::Float {
            min: -1.0,
            max: 1.0,
            default: 0.0,
        };
        let up = clamp_and_step_param(&float_kind, Some(&serde_json::json!(0.95)), 1);
        assert_eq!(up.as_f64(), Some(1.0));
        let down = clamp_and_step_param(&float_kind, Some(&serde_json::json!(-0.98)), -1);
        assert_eq!(down.as_f64(), Some(-1.0));
        let mid = clamp_and_step_param(&float_kind, Some(&serde_json::json!(0.0)), 1);
        assert_eq!(mid.as_f64(), Some(0.1));

        // Int clamping
        let int_kind = EffectParamKind::Int {
            min: 0,
            max: 10,
            default: 5,
        };
        assert_eq!(
            clamp_and_step_param(&int_kind, Some(&serde_json::json!(10)), 1).as_i64(),
            Some(10)
        );
        assert_eq!(
            clamp_and_step_param(&int_kind, Some(&serde_json::json!(0)), -1).as_i64(),
            Some(0)
        );

        // Bool toggle
        let bool_kind = EffectParamKind::Bool { default: false };
        assert_eq!(
            clamp_and_step_param(&bool_kind, Some(&serde_json::json!(false)), 1).as_bool(),
            Some(true)
        );
        assert_eq!(
            clamp_and_step_param(&bool_kind, Some(&serde_json::json!(true)), 1).as_bool(),
            Some(false)
        );

        // Enum wrap-around cycling
        let enum_kind = EffectParamKind::Enum {
            options: vec!["linear".into(), "smooth".into(), "cubic".into()],
            default: "linear".into(),
        };
        assert_eq!(
            clamp_and_step_param(&enum_kind, Some(&serde_json::json!("linear")), -1).as_str(),
            Some("cubic")
        );
        assert_eq!(
            clamp_and_step_param(&enum_kind, Some(&serde_json::json!("cubic")), 1).as_str(),
            Some("linear")
        );

        // ColorHex cycling and RGB parsing
        let col_kind = EffectParamKind::ColorHex {
            default: "#FFFFFF".into(),
        };
        let next_col = clamp_and_step_param(&col_kind, Some(&serde_json::json!("#FFFFFF")), 1);
        assert_eq!(next_col.as_str(), Some("#38BDF8"));
        assert_eq!(parse_hex_color_rgb("#38BDF8"), 0x38BDF8);
    }

    #[test]
    fn chat_composer_utf8_editing_and_live_acp_stream_events() {
        let mut chat = ChatComposerState::new(vec!["init".into()]);
        chat.insert_str("给主镜头加颗粒");
        chat.move_left();
        chat.move_left();
        chat.insert_str("胶片");
        assert_eq!(chat.input_text, "给主镜头加胶片颗粒");
        chat.backspace();
        assert_eq!(chat.input_text, "给主镜头加胶颗粒");
        chat.move_end();
        chat.insert_str(" !!");
        let prompt = chat.take_prompt().expect("non-empty prompt");
        assert_eq!(prompt, "给主镜头加胶颗粒 !!");
        assert!(chat.input_text.is_empty());

        // Live streaming events update assistant bubble + tool cards
        chat.begin_assistant_stream("fx CLI");
        chat.apply_stream_event(AcpStreamEvent::AgentConnected {
            name: "fx".into(),
            version: "0.0.21".into(),
        });
        chat.apply_stream_event(AcpStreamEvent::TextDelta("正在分析".into()));
        chat.apply_stream_event(AcpStreamEvent::ToolActivity(
            "apply_clip_effect(shot-a)".into(),
        ));
        chat.apply_stream_event(AcpStreamEvent::TextDelta("时间线完成。".into()));

        assert!(
            chat.messages
                .iter()
                .any(|m| m.role == ChatMessageRole::Tool)
        );
        let assistant = chat
            .messages
            .iter()
            .find(|m| m.role == ChatMessageRole::Assistant)
            .unwrap();
        assert_eq!(assistant.body, "正在分析时间线完成。");
        assert!(assistant.streaming);

        chat.finish_assistant_stream(&AcpPromptResult {
            agent_name: "fx".into(),
            agent_version: "0.0.21".into(),
            session_id: "sess_1".into(),
            reply_text: "正在分析时间线完成。".into(),
            stop_reason: "end_turn".into(),
        });
        let assistant_done = chat
            .messages
            .iter()
            .find(|m| m.role == ChatMessageRole::Assistant)
            .unwrap();
        assert!(!assistant_done.streaming);
    }

    #[test]
    fn local_media_import_copies_registers_and_appends_to_timeline() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("viva-import-test-{nanos}"));
        std::fs::create_dir_all(&tmp).unwrap();

        let src_png = tmp.join("sample-frame.png");
        let img = RgbaImage::from_pixel(160, 90, image::Rgba([40, 120, 220, 255]));
        img.save(&src_png).unwrap();

        let mut doc = TimelineDocument::default_demo("Import Test");
        let mut map = MediaMap::demo_populated();
        let initial_v1_len = doc
            .tracks
            .iter()
            .find(|t| t.id == "video-1")
            .unwrap()
            .clips
            .len();

        let info = import_local_media_file(&tmp, &mut doc, &mut map, &src_png)
            .expect("import local PNG succeeds");
        assert_eq!(info.media_kind, "image");
        assert!(tmp.join("media").join("sample-frame.png").is_file());

        let entry = map.assets.get(&info.asset_id).expect("asset registered");
        assert_eq!(entry.width, Some(160));
        assert_eq!(entry.height, Some(90));

        let v1 = doc.tracks.iter().find(|t| t.id == "video-1").unwrap();
        assert_eq!(v1.clips.len(), initial_v1_len + 1);
        assert_eq!(v1.clips.last().unwrap().id, info.clip_id);

        let cat = global_catalog();
        let errs: Vec<_> = doc
            .validate(|id| cat.contains(id))
            .into_iter()
            .filter(|d| d.severity == DiagnosticSeverity::Error)
            .collect();
        assert!(errs.is_empty(), "unexpected diagnostics: {errs:?}");

        // Verify `.viva/media-map.json` was persisted automatically by import_local_media_file
        let reloaded_map = load_media_map(&tmp);
        assert!(
            reloaded_map.assets.contains_key(&info.asset_id),
            "persisted .viva/media-map.json must contain imported asset"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn chat_composer_ime_utf8_utf16_preedit_commit_and_enter_guard() {
        let mut chat = ChatComposerState::new(vec![]);
        // Mix ASCII, 3-byte CJK, and 4-byte surrogate-pair emoji ("🎬" = 4 UTF-8 bytes, 2 UTF-16 code units)
        chat.insert_str("剪辑🎬");
        assert_eq!(chat.input_text, "剪辑🎬");
        assert_eq!(chat.text_length_utf16(), 4); // '剪'(1) + '辑'(1) + '🎬'(2)
        assert_eq!(chat.offset_to_utf16(3), 1);
        assert_eq!(chat.offset_to_utf16(6), 2);
        assert_eq!(chat.offset_to_utf16(10), 4);
        assert_eq!(chat.offset_from_utf16(2), 6);
        assert_eq!(chat.offset_from_utf16(4), 10);
        assert_eq!(chat.range_to_utf16(&(3..10)), 1..4);
        assert_eq!(chat.range_from_utf16(&(1..4)), 3..10);
        assert!(chat.should_submit_on_enter());

        // Start Chinese Pinyin IME preedit via replace_and_mark_text_in_utf16_range
        chat.replace_and_mark_text_in_utf16_range(None, "zhuan'chang", Some(11..11));
        assert_eq!(chat.input_text, "剪辑🎬zhuan'chang");
        assert_eq!(chat.marked_range, Some(10..21));
        assert_eq!(chat.marked_utf16_range(), Some(4..15));
        assert_eq!(chat.selected_range, 21..21);
        // Enter MUST NOT submit while IME preedit marked_range is active!
        assert!(!chat.should_submit_on_enter());

        // IME updates preedit candidate in-place (range=None replaces active marked_range)
        chat.replace_and_mark_text_in_utf16_range(None, "转场", Some(0..2));
        assert_eq!(chat.input_text, "剪辑🎬转场");
        assert_eq!(chat.marked_range, Some(10..16));
        assert_eq!(chat.selected_range, 10..16);
        assert!(!chat.should_submit_on_enter());

        // Commit final IME text containing newline -> \r/\n filtered into spaces, marked_range cleared
        chat.replace_text_in_utf16_range(None, "转场\r\n特效");
        assert_eq!(chat.input_text, "剪辑🎬转场 特效");
        assert_eq!(chat.marked_range, None);
        assert_eq!(
            chat.selected_range,
            chat.input_text.len()..chat.input_text.len()
        );
        assert!(chat.should_submit_on_enter());

        // Verify text_for_utf16_range extracts exact UTF-16 slice across emoji boundary
        let (adj, slice) = chat.text_for_utf16_range(1..6);
        assert_eq!(adj, 1..6);
        assert_eq!(slice, "辑🎬转场");
    }

    #[test]
    fn media_map_persistence_reload_and_canonical_speech_word_deletion_preserves_av_pair() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("viva-mediamap-speech-{nanos}"));
        std::fs::create_dir_all(&tmp).unwrap();

        // Build canonical timeline with paired <video> + <audio> sharing link_group "pair-a1000001"
        // plus a word-anchored caption referencing asset:aroll-01#w:w3
        let mut doc = TimelineDocument {
            id: "speech-test".into(),
            composition_id: "main".into(),
            title: "Speech Edit Test".into(),
            format_version: 2,
            fps: 30,
            width: 1920,
            height: 1080,
            duration: 6.0,
            main_magnet_track_id: Some("video-1".into()),
            transitions: vec![],
            markers: vec![],
            tracks: vec![
                Track {
                    id: "captions".into(),
                    name: "Captions".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "cap-w3".into(),
                        label: Some("Caption W3".into()),
                        start: 4.0,
                        duration: 1.5,
                        playback_rate: None,
                        volume: None,
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: None,
                        anchor_start: Some("asset:aroll-01#w:w3".into()),
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Component {
                            composition_src: "components/viva-caption/index.html".into(),
                            backend: ComponentBackend::Native,
                            playback_start: 0.0,
                            variables: BTreeMap::from([(
                                "text".into(),
                                serde_json::json!("收尾词"),
                            )]),
                        },
                    }],
                },
                Track {
                    id: "video-1".into(),
                    name: "V1".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "vid-1".into(),
                        label: Some("A-Roll Video".into()),
                        start: 0.0,
                        duration: 6.0,
                        playback_rate: Some(1.0),
                        volume: Some(1.0),
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: Some("pair-a1000001".into()),
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Video {
                            src: "@project/media/aroll-01.mp4".into(),
                            media_start: 0.0,
                            muted: true,
                        },
                    }],
                },
                Track {
                    id: "audio-1".into(),
                    name: "A1".into(),
                    hidden: false,
                    muted: false,
                    locked: false,
                    duck_spans: vec![],
                    clips: vec![Clip {
                        id: "aud-1".into(),
                        label: Some("A-Roll Mic".into()),
                        start: 0.0,
                        duration: 6.0,
                        playback_rate: Some(1.0),
                        volume: Some(1.0),
                        fade_in: None,
                        fade_out: None,
                        disabled: false,
                        link_group: Some("pair-a1000001".into()),
                        anchor_start: None,
                        anchor_end: None,
                        speed_curve: None,
                        volume_envelope: None,
                        effects: vec![],
                        style: None,
                        kind: ClipKind::Audio {
                            src: "@project/media/aroll-01-mic.wav".into(),
                            media_start: 0.0,
                        },
                    }],
                },
            ],
        };

        // Persist MediaMap to `.viva/media-map.json` and verify cross-component reload
        let mut map = MediaMap::default();
        map.assets.insert(
            "aroll-01".into(),
            MediaAssetEntry {
                asset_id: "aroll-01".into(),
                display_name: "aroll-01.mp4".into(),
                media_path: "@project/media/aroll-01.mp4".into(),
                duration_sec: 6.0,
                width: Some(1920),
                height: Some(1080),
                words: vec![
                    WordTimestamp {
                        word_id: "w1".into(),
                        text: "开场词".into(),
                        start_sec: 0.2,
                        end_sec: 1.5,
                        confidence: 0.99,
                    },
                    WordTimestamp {
                        word_id: "w2".into(),
                        text: "口误词".into(),
                        start_sec: 1.8,
                        end_sec: 3.4,
                        confidence: 0.95,
                    },
                    WordTimestamp {
                        word_id: "w3".into(),
                        text: "收尾词".into(),
                        start_sec: 4.0,
                        end_sec: 5.5,
                        confidence: 0.99,
                    },
                ],
                analyzed_spans: vec![],
                issued_receipts: HashSet::new(),
            },
        );
        map.observations.push(MediaObservation {
            id: "obs_cut_w2".into(),
            asset_id: "aroll-01".into(),
            analysis_key: "speech.transcript".into(),
            start_sec: 1.8,
            end_sec: 3.4,
            text: "口误词".into(),
            speaker: Some("S1".into()),
            receipt_id: None,
        });

        save_media_map(&tmp, &map).expect("save_media_map succeeds");
        let mut reloaded = load_media_map(&tmp);
        assert_eq!(reloaded.assets["aroll-01"].words.len(), 3);
        assert_eq!(reloaded.observations.len(), 1);

        // Execute canonical word deletion via excise_speech_words (wrapping apply_speech_word_deletions)
        let report = excise_speech_words(&mut doc, &mut reloaded, "aroll-01", &["w2".into()], 0.05)
            .expect("speech edit report returned");
        assert_eq!(report.deleted_word_count, 1);
        assert!(report.removed_duration_sec > 1.5);
        assert_eq!(report.new_link_groups.len(), 2);
        assert!(report.updated_anchors_count >= 1);

        // Verify paired video + audio clips both split into 2 segments sharing fresh `pair-<hex>` IDs
        let v_clips = &doc.tracks.iter().find(|t| t.id == "video-1").unwrap().clips;
        let a_clips = &doc.tracks.iter().find(|t| t.id == "audio-1").unwrap().clips;
        assert_eq!(v_clips.len(), 2);
        assert_eq!(a_clips.len(), 2);
        for idx in 0..2 {
            let vlg = v_clips[idx]
                .link_group
                .as_deref()
                .expect("video link_group");
            let alg = a_clips[idx]
                .link_group
                .as_deref()
                .expect("audio link_group");
            assert!(vlg.starts_with("pair-"), "expected pair-<hex>, got {vlg}");
            assert_ne!(vlg, "pair-a1000001");
            assert_eq!(
                vlg, alg,
                "video and paired audio link_group must stay locked"
            );
        }

        // Verify data-fc-anchor caption moved earlier onto the compacted timeline coordinate of w3
        let cap = &doc
            .tracks
            .iter()
            .find(|t| t.id == "captions")
            .unwrap()
            .clips[0];
        assert_eq!(cap.anchor_start.as_deref(), Some("asset:aroll-01#w:w3"));
        assert!(
            cap.start < 2.2,
            "anchored caption should shift earlier after removing w2, got {}",
            cap.start
        );

        // Persist updated MediaMap and verify w2 was pruned while w1 & w3 stay intact
        save_media_map(&tmp, &reloaded).expect("re-save media map");
        let persisted_after = load_media_map(&tmp);
        let remaining_ids: Vec<&str> = persisted_after.assets["aroll-01"]
            .words
            .iter()
            .map(|w| w.word_id.as_str())
            .collect();
        assert_eq!(remaining_ids, vec!["w1", "w3"]);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn persistent_acp_bridge_retains_multiturn_session_and_live_cancels() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("viva-acp-bridge-test-{nanos}"));
        std::fs::create_dir_all(&tmp).unwrap();

        let mock_script = tmp.join("mock_acp_agent.py");
        std::fs::write(
            &mock_script,
            r#"import json, sys, threading

session_id = "sess-viva-persist-42"
turn_counter = 0
memory = []
cancel_flag = threading.Event()
pending = []
cv = threading.Condition()

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def reader():
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        if msg.get("method") in ("session/cancel", "notifications/cancelled"):
            cancel_flag.set()
            continue
        with cv:
            pending.append(msg)
            cv.notify_all()
    with cv:
        pending.append(None)
        cv.notify_all()

threading.Thread(target=reader, daemon=True).start()

while True:
    with cv:
        while not pending:
            cv.wait()
        msg = pending.pop(0)
    if msg is None:
        break
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentInfo": {"name": "mock-persistent", "version": "1.0.0"}
            }
        })
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": session_id}})
    elif method == "session/prompt":
        turn_counter += 1
        cancel_flag.clear()
        prompt = (params.get("prompt") or [{}])[0].get("text", "")
        if "SLOW_CANCEL_TEST" in prompt:
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "WORKING"}
                    }
                }
            })
            got = cancel_flag.wait(timeout=5.0)
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"stopReason": "cancelled" if got else "end_turn"}
            })
        else:
            if "REMEMBER:" in prompt:
                token = prompt.split("REMEMBER:", 1)[1].strip().split()[0]
                memory.append(token)
            reply = f"TURN={turn_counter};MEM={','.join(memory)}"
            send({
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": reply}
                    }
                }
            })
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
"#,
        )
        .unwrap();

        let agent = AcpAgentDescriptor {
            id: "mock-acp".into(),
            display_name: "Mock Persistent ACP".into(),
            binary_path: PathBuf::from("python3"),
            acp_args: vec![mock_script.to_string_lossy().to_string()],
        };

        let bridge = PersistentAcpBridge::new();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async {
            // Turn 1: establishes persistent session and stores context in memory
            let mut turn1 = bridge
                .send_prompt(
                    agent.clone(),
                    tmp.clone(),
                    None,
                    "REMEMBER:viva_alpha".into(),
                    PermissionMode::AutoApproveWorkspace,
                )
                .unwrap();
            let handle1 = turn1.cancel_handle_rx.await.expect("turn 1 cancel handle");
            assert_eq!(handle1.session_id(), "sess-viva-persist-42");
            let r1 = turn1.result_rx.await.unwrap().expect("turn 1 succeeds");
            assert_eq!(r1.turn_index, 0);
            assert_eq!(r1.session_id, "sess-viva-persist-42");
            assert!(r1.reply_text.contains("TURN=1;MEM=viva_alpha"));
            while turn1.event_rx.try_recv().is_ok() {}

            // Turn 2: reuses the SAME persistent process & sessionId and retains Turn 1 memory
            let turn2 = bridge
                .send_prompt(
                    agent.clone(),
                    tmp.clone(),
                    None,
                    "REMEMBER:viva_beta".into(),
                    PermissionMode::AutoApproveWorkspace,
                )
                .unwrap();
            let handle2 = turn2.cancel_handle_rx.await.expect("turn 2 cancel handle");
            assert_eq!(handle2.session_id(), r1.session_id);
            let r2 = turn2.result_rx.await.unwrap().expect("turn 2 succeeds");
            assert_eq!(r2.turn_index, 1);
            assert_eq!(r2.session_id, r1.session_id);
            assert!(
                r2.reply_text.contains("TURN=2;MEM=viva_alpha,viva_beta"),
                "expected retained multi-turn context, got: {}",
                r2.reply_text
            );

            // Turn 3: live cancellation via AcpCancelHandle interrupts in-flight generation
            let mut turn3 = bridge
                .send_prompt(
                    agent.clone(),
                    tmp.clone(),
                    None,
                    "SLOW_CANCEL_TEST".into(),
                    PermissionMode::AutoApproveWorkspace,
                )
                .unwrap();
            let handle3 = turn3.cancel_handle_rx.await.expect("turn 3 cancel handle");
            // Wait until agent signals it started working
            while let Some(ev) = turn3.event_rx.recv().await {
                if matches!(ev, AcpStreamEvent::TextDelta(ref s) if s.contains("WORKING")) {
                    break;
                }
            }
            bridge.cancel_with_handle(handle3);
            let r3 = turn3
                .result_rx
                .await
                .unwrap()
                .expect("cancelled turn completes cleanly");
            assert!(r3.cancelled, "expected cancelled=true, got {r3:?}");
            assert_eq!(r3.stop_reason, "cancelled");
            assert_eq!(r3.session_id, r1.session_id);

            // Reset session spawns a clean turn_index=0 session on next prompt
            let _ = bridge.reset_session().await;
            let turn4 = bridge
                .send_prompt(
                    agent,
                    tmp.clone(),
                    None,
                    "fresh check".into(),
                    PermissionMode::AutoApproveWorkspace,
                )
                .unwrap();
            let r4 = turn4
                .result_rx
                .await
                .unwrap()
                .expect("post-reset turn succeeds");
            assert_eq!(r4.turn_index, 0);
            assert!(r4.reply_text.contains("TURN=1;MEM="));
        });

        drop(bridge);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn timeline_has_audible_clips_detects_audio_and_unmuted_video() {
        let mut doc = TimelineDocument::default_demo("Audio Check");
        assert!(timeline_has_audible_clips(&doc));

        for tr in &mut doc.tracks {
            tr.muted = true;
        }
        assert!(!timeline_has_audible_clips(&doc));
    }

    #[test]
    fn speech_analyzer_transcribe_persists_media_map_and_probes_wav_duration() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp = std::env::temp_dir().join(format!("viva-asr-ui-test-{nanos}"));
        std::fs::create_dir_all(&tmp).unwrap();

        // Synthesize a 2.0-second 48 kHz WAV with speech-band modulated voice harmonics
        let sample_rate = 48_000_u32;
        let total_frames = (sample_rate as usize) * 2;
        let mut samples = Vec::with_capacity(total_frames);
        for i in 0..total_frames {
            let t = i as f64 / sample_rate as f64;
            let val = if (0.2..1.7).contains(&t) {
                let env = 0.55 + 0.45 * (2.0 * std::f64::consts::PI * 4.5 * t).sin().powi(2);
                let tone = 0.25 * (2.0 * std::f64::consts::PI * 210.0 * t).sin()
                    + 0.18 * (2.0 * std::f64::consts::PI * 630.0 * t).sin()
                    + 0.12 * (2.0 * std::f64::consts::PI * 1260.0 * t).sin();
                (tone * env) as f32
            } else {
                0.0
            };
            samples.push([val, val]);
        }
        let src_wav = tmp.join("narration-sample.wav");
        viva_render::write_wav_pcm16_stereo(&src_wav, &samples, sample_rate)
            .expect("write test wav");

        let mut doc = TimelineDocument::default_demo("ASR Test");
        let mut map = MediaMap::default();
        let imported =
            import_local_media_file(&tmp, &mut doc, &mut map, &src_wav).expect("import local wav");
        assert_eq!(imported.media_kind, "audio");
        // Verify AVURLAsset probe recorded real ~2.0s duration instead of hardcoded 6.0s
        let probed_dur = map.assets[&imported.asset_id].duration_sec;
        assert!(
            (probed_dur - 2.0).abs() < 0.25,
            "expected probed WAV duration ~2.0s, got {probed_dur}"
        );

        // Execute SpeechAnalyzer + SenseVoice transcription into MediaMap & `.viva/media-map.json`
        let (word_count, obs_count) =
            transcribe_asset_audio_to_media_map(&tmp, &mut map, &imported.asset_id)
                .expect("transcribe_asset_audio_to_media_map succeeds");
        assert!(word_count > 0, "expected recognized words from WAV");
        assert!(obs_count > 0, "expected speech.transcript observation");

        // Reload `.viva/media-map.json` from disk and verify words + observations persisted
        let reloaded = load_media_map(&tmp);
        assert_eq!(reloaded.assets[&imported.asset_id].words.len(), word_count);
        assert!(
            reloaded
                .observations
                .iter()
                .any(|o| o.asset_id == imported.asset_id && o.analysis_key == "speech.transcript")
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
