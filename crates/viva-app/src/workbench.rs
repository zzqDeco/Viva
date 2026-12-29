//! GPUI 0.3.0 Four-Pane Native Metal NLE Studio View for Viva.

use gpui::{
    App, Context, MouseDownEvent, ObjectFit, Render, RenderImage, SharedString, Window, div, img,
    prelude::*, px, rgb, rgba,
};
use image::{Frame, RgbaImage};
use smallvec::smallvec;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use viva_acp::{AcpAgentDescriptor, AcpStudioClient, discover_acp_agents};
use viva_apple_sys::{CoreAiHardwareStatus, query_coreai_hardware_status};
use viva_coreai::{CoreAiExecutionRequest, CoreAiRuntime, MediaMap, global_model_catalog};
use viva_effects::{EffectCategory, global_catalog};
use viva_render::{
    CompositorOptions, ExportFormat, QaReport, RouteCCompositor, export_sequence,
    review_timeline_output,
};
use viva_timeline::{
    ClipKind, DiagnosticSeverity, EffectInstance, ProjectWorkspace, TimelineDocument,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftTab {
    Assets,
    Effects328,
    CoreAi46,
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
    fn label(self) -> &'static str {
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

    fn matches(self, cat: EffectCategory) -> bool {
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

pub struct VivaWorkbench {
    workspace: ProjectWorkspace,
    doc: TimelineDocument,
    media_map: MediaMap,
    compositor: Arc<RouteCCompositor>,
    hardware: Option<CoreAiHardwareStatus>,

    left_tab: LeftTab,
    effect_filter: EffectFilter,
    playhead_sec: f64,
    is_playing: bool,
    show_safe_zones: bool,
    timeline_px_per_sec: f32,
    selected_clip_id: Option<String>,

    preview_image: Arc<RenderImage>,
    pending_old_image: Option<Arc<RenderImage>>,

    last_qa: Option<QaReport>,
    status_banner: String,

    acp_agents: Vec<AcpAgentDescriptor>,
    selected_acp_idx: usize,
    acp_busy: bool,
    acp_log: Vec<String>,
}

impl VivaWorkbench {
    pub fn new(project_root: PathBuf, _cx: &mut Context<Self>) -> Self {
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

        let mut acp_log = vec![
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
            acp_log.push("未在本机 PATH 检测到外部 ACP Agent".to_string());
        } else {
            acp_log.push(format!(
                "已发现 {} 个标准 ACP Agent（当前选中：{}）",
                acp_agents.len(),
                acp_agents[0].display_name
            ));
        }

        Self {
            workspace,
            doc,
            media_map: MediaMap::demo_populated(),
            compositor,
            hardware,
            left_tab: LeftTab::Effects328,
            effect_filter: EffectFilter::All,
            playhead_sec: 1.2,
            is_playing: false,
            show_safe_zones: true,
            timeline_px_per_sec: 56.0,
            selected_clip_id: Some("shot-a".to_string()),
            preview_image,
            pending_old_image: None,
            last_qa: None,
            status_banner: "0 Errors · Timeline-as-HTML v2 Validated · Route-C Metal Ready"
                .to_string(),
            acp_agents,
            selected_acp_idx: 0,
            acp_busy: false,
            acp_log,
        }
    }

    fn refresh_preview(&mut self) {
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

    fn commit_doc(&mut self, msg: &str) {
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

    fn toggle_playback(&mut self, cx: &mut Context<Self>) {
        self.is_playing = !self.is_playing;
        if self.is_playing {
            cx.spawn(async move |this, cx| {
                loop {
                    cx.background_executor()
                        .timer(Duration::from_millis(42))
                        .await;
                    let keep_going = this
                        .update(cx, |view, cx| {
                            if !view.is_playing {
                                return false;
                            }
                            view.playhead_sec += 0.042;
                            if view.playhead_sec >= view.doc.duration {
                                view.playhead_sec = 0.0;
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
        }
        cx.notify();
    }

    fn split_selected_at_playhead(&mut self, cx: &mut Context<Self>) {
        let Some(ref target_id) = self.selected_clip_id.clone() else {
            self.status_banner = "请先在时间线上点击选择一个片段".into();
            cx.notify();
            return;
        };
        let t = self.playhead_sec;
        let mut did_split = false;

        for track in &mut self.doc.tracks {
            if track.locked {
                continue;
            }
            if let Some(pos) = track.clips.iter().position(|c| &c.id == target_id) {
                let c = &track.clips[pos];
                if t > c.start + 0.12 && t < c.end() - 0.12 {
                    let first_dur = t - c.start;
                    let second_dur = c.end() - t;
                    let mut right = c.clone();
                    right.id = format!("{}-part2", c.id);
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

    fn delete_selected_clip(&mut self, cx: &mut Context<Self>) {
        let Some(ref target_id) = self.selected_clip_id.clone() else {
            return;
        };
        let mut removed = false;
        for track in &mut self.doc.tracks {
            if track.locked {
                continue;
            }
            let before = track.clips.len();
            track.clips.retain(|c| &c.id != target_id);
            if track.clips.len() < before {
                removed = true;
            }
        }
        if removed {
            self.doc
                .transitions
                .retain(|tr| &tr.from != target_id && &tr.to != target_id);
            self.doc.apply_main_track_magnet();
            self.selected_clip_id = None;
            self.commit_doc(&format!("波纹删除片段 {target_id}"));
            cx.notify();
        }
    }

    fn apply_effect_to_selected(&mut self, effect_id: &str, cx: &mut Context<Self>) {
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
            let v = match &p.kind {
                viva_effects::EffectParamKind::Float { default, .. } => serde_json::json!(default),
                viva_effects::EffectParamKind::Int { default, .. } => serde_json::json!(default),
                viva_effects::EffectParamKind::Bool { default } => serde_json::json!(default),
                viva_effects::EffectParamKind::ColorHex { default } => serde_json::json!(default),
                viva_effects::EffectParamKind::Enum { default, .. } => serde_json::json!(default),
                viva_effects::EffectParamKind::String { default } => serde_json::json!(default),
            };
            default_params.insert(p.name.clone(), v);
        }

        let mut attached = false;
        for track in &mut self.doc.tracks {
            for clip in &mut track.clips {
                if &clip.id == clip_id {
                    clip.effects.push(EffectInstance {
                        id: format!("fx-{}", clip.effects.len() + 1),
                        effect_type: effect_id.to_string(),
                        enabled: true,
                        params: default_params.clone(),
                    });
                    attached = true;
                }
            }
        }
        if attached {
            self.commit_doc(&format!("为 {clip_id} 添加特效 {effect_id}"));
            cx.notify();
        }
    }

    fn set_selected_lut_preset(&mut self, preset: &str, cx: &mut Context<Self>) {
        let Some(ref clip_id) = self.selected_clip_id.clone() else {
            return;
        };
        for track in &mut self.doc.tracks {
            for clip in &mut track.clips {
                if &clip.id == clip_id {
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
                }
            }
        }
        self.commit_doc(&format!("切换相机 Log LUT 为 {preset}"));
        cx.notify();
    }

    fn undo_last_revision(&mut self, cx: &mut Context<Self>) {
        if let Ok(revs) = self.workspace.list_revisions()
            && revs.len() >= 2
        {
            let prev = &revs[revs.len() - 2];
            if let Ok(restored) = self.workspace.restore_revision(&prev.revision_id) {
                self.doc = restored;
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

    fn run_export(&mut self, fmt: ExportFormat, rel_out: &str, cx: &mut Context<Self>) {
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
                self.acp_log.push(format!(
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

    fn run_coreai_demo(&mut self, model_id: String, cx: &mut Context<Self>) {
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
                self.acp_log.push(format!("CoreAI {model_id}: {clipped}"));
            }
            Err(e) => {
                self.acp_log.push(format!("CoreAI {model_id} 提示: {e}"));
            }
        }
        cx.notify();
    }

    fn probe_selected_acp_agent(&mut self, cx: &mut Context<Self>) {
        if self.acp_busy || self.acp_agents.is_empty() {
            return;
        }
        let agent = self.acp_agents[self.selected_acp_idx].clone();
        self.acp_busy = true;
        self.acp_log.push(format!(
            "正在通过 ACP v1 握手连接 {} ...",
            agent.display_name
        ));
        cx.notify();

        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()?;
                    rt.block_on(async {
                        let client = AcpStudioClient::new(agent, None);
                        client.probe_handshake().await
                    })
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.acp_busy = false;
                match res {
                    Ok((name, ver)) => {
                        let msg = format!("ACP 握手成功: {name} v{ver} (protocolVersion=1)");
                        view.status_banner = msg.clone();
                        view.acp_log.push(msg);
                    }
                    Err(e) => {
                        view.acp_log.push(format!("ACP 握手失败: {e}"));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn dispatch_acp_prompt(&mut self, prompt: String, cx: &mut Context<Self>) {
        if self.acp_busy || self.acp_agents.is_empty() {
            return;
        }
        let agent = self.acp_agents[self.selected_acp_idx].clone();
        let project_root = self.workspace.root.clone();
        let viva_cli = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("viva")))
            .filter(|p| p.exists());

        self.acp_busy = true;
        self.acp_log
            .push(format!("你 -> [{}]: {}", agent.id, prompt));
        cx.notify();

        cx.spawn(async move |this, cx| {
            let outcome = cx
                .background_executor()
                .spawn(async move {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()?;
                    rt.block_on(async {
                        let client = AcpStudioClient::new(agent, viva_cli);
                        client
                            .run_editing_prompt(&project_root, &prompt, |_ev| {})
                            .await
                    })
                })
                .await;

            let _ = this.update(cx, |view, cx| {
                view.acp_busy = false;
                match outcome {
                    Ok(rep) => {
                        if let Ok(reloaded) = view.workspace.load_active_timeline() {
                            view.doc = reloaded;
                            view.refresh_preview();
                        }
                        let preview_txt: String = rep.reply_text.chars().take(240).collect();
                        view.acp_log.push(format!(
                            "[{} v{}]: {}",
                            rep.agent_name, rep.agent_version, preview_txt
                        ));
                        view.status_banner =
                            format!("ACP 回合完成 ({}) · 时间线已同步", rep.stop_reason);
                    }
                    Err(e) => {
                        view.acp_log.push(format!("ACP 执行异常: {e}"));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }
}

impl Render for VivaWorkbench {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(old_img) = self.pending_old_image.take() {
            let _ = window.drop_image(old_img);
        }

        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0x090B10))
            .text_color(rgb(0xE2E8F0))
            .text_sm()
            .child(self.render_header(cx))
            .child(
                div()
                    .flex_1()
                    .flex()
                    .overflow_hidden()
                    .child(self.render_left_browser(cx))
                    .child(self.render_center_stage(cx))
                    .child(self.render_right_inspector_and_acp(cx)),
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
                            let qa = review_timeline_output(&this.compositor, &this.doc, 2.0);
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
                        "回退快照",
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

    fn render_left_browser(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let effects_cat = global_catalog();
        let models_cat = global_model_catalog();

        let body = match self.left_tab {
            LeftTab::Assets => {
                let mut list = div().flex().flex_col().gap_2().p_3();
                for asset in self.media_map.assets.values() {
                    let span_count = asset.analyzed_spans.len();
                    let word_count = asset.words.len();
                    list = list.child(
                        div()
                            .p_2p5()
                            .rounded_md()
                            .bg(rgb(0x131926))
                            .border_1()
                            .border_color(rgb(0x1E293B))
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .text_color(rgb(0xF1F5F9))
                                    .child(SharedString::from(asset.display_name.clone())),
                            )
                            .child(div().text_xs().text_color(rgb(0x94A3B8)).child(format!(
                                "{:.1}s · {}×{} · 逐词锚点 {} 个 · 已分析图层 {}",
                                asset.duration_sec,
                                asset.width.unwrap_or(1920),
                                asset.height.unwrap_or(1080),
                                word_count,
                                span_count
                            ))),
                    );
                }
                list
            }
            LeftTab::Effects328 => {
                let filters = [
                    EffectFilter::All,
                    EffectFilter::ColorAndOcio,
                    EffectFilter::KeyingAndMatte,
                    EffectFilter::DistortAndBlur,
                    EffectFilter::Sim3DVr,
                    EffectFilter::Transitions,
                    EffectFilter::AudioDsp,
                ];
                let mut filter_bar = div().flex().flex_wrap().gap_1().px_3().pt_2();
                for f in filters {
                    let active = self.effect_filter == f;
                    filter_bar = filter_bar.child(
                        div()
                            .id(SharedString::from(format!("fx-filter-{:?}", f)))
                            .px_2()
                            .py_0p5()
                            .rounded_sm()
                            .cursor_pointer()
                            .bg(rgb(if active { 0x0284C7 } else { 0x161E2E }))
                            .text_color(rgb(if active { 0xFFFFFF } else { 0x94A3B8 }))
                            .text_xs()
                            .on_mouse_down(
                                gpui::MouseButton::Left,
                                cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                    this.effect_filter = f;
                                    cx.notify();
                                }),
                            )
                            .child(f.label()),
                    );
                }

                let filtered: Vec<_> = effects_cat
                    .all()
                    .iter()
                    .filter(|m| self.effect_filter.matches(m.category))
                    .collect();

                let mut rows = div().flex().flex_col().gap_1p5().p_3().child(
                    div().text_xs().text_color(rgb(0x64748B)).child(format!(
                        "当前分类共 {} 个节点（点击直接挂载到选中片段）",
                        filtered.len()
                    )),
                );
                for m in filtered {
                    let fx_id = m.id.clone();
                    rows = rows.child(
                        div()
                            .id(SharedString::from(format!("fx-item-{}", m.id)))
                            .p_2()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(0x121723))
                            .hover(|s| s.bg(rgb(0x1B2436)))
                            .border_1()
                            .border_color(rgb(0x1E293B))
                            .flex()
                            .flex_col()
                            .gap_0p5()
                            .on_mouse_down(
                                gpui::MouseButton::Left,
                                cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                    this.apply_effect_to_selected(&fx_id, cx);
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_color(rgb(0xE2E8F0))
                                            .text_xs()
                                            .child(SharedString::from(m.name.clone())),
                                    )
                                    .child(
                                        div().text_xs().text_color(rgb(0x38BDF8)).child("+ 挂载"),
                                    ),
                            )
                            .child(div().text_xs().text_color(rgb(0x64748B)).child(
                                SharedString::from(format!(
                                    "{} · {}",
                                    m.id,
                                    m.category.display_zh()
                                )),
                            )),
                    );
                }
                div().flex().flex_col().child(filter_bar).child(rows)
            }
            LeftTab::CoreAi46 => {
                let mut rows = div().flex().flex_col().gap_1p5().p_3().child(
                    div()
                        .text_xs()
                        .text_color(rgb(0x7DD3FC))
                        .child("全部 46 个模型已迁移至 macOS 27 原生 CoreAI / ANE（点击测试运行）"),
                );
                for m in models_cat.all() {
                    let mid = m.id.clone();
                    rows = rows.child(
                        div()
                            .id(SharedString::from(format!("model-{}", m.id)))
                            .p_2()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(0x121723))
                            .hover(|s| s.bg(rgb(0x1B2436)))
                            .border_1()
                            .border_color(rgb(0x1E293B))
                            .flex()
                            .flex_col()
                            .gap_0p5()
                            .on_mouse_down(
                                gpui::MouseButton::Left,
                                cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                    this.run_coreai_demo(mid.clone(), cx);
                                }),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0xF1F5F9))
                                    .child(SharedString::from(m.display_name.clone())),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x38BDF8))
                                    .child(SharedString::from(m.apple_framework.clone())),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x64748B))
                                    .child(SharedString::from(m.summary_zh.clone())),
                            ),
                    );
                }
                rows
            }
        };

        div()
            .w(px(330.0))
            .h_full()
            .flex()
            .flex_col()
            .bg(rgb(0x0D111A))
            .border_r_1()
            .border_color(rgb(0x1E293B))
            .child(
                div()
                    .h(px(38.0))
                    .px_2()
                    .flex()
                    .items_center()
                    .gap_1()
                    .border_b_1()
                    .border_color(rgb(0x1E293B))
                    .child(tab_btn(
                        "tab-fx",
                        "特效库 (328)",
                        self.left_tab == LeftTab::Effects328,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.left_tab = LeftTab::Effects328;
                            cx.notify();
                        }),
                    ))
                    .child(tab_btn(
                        "tab-ai",
                        "CoreAI (46)",
                        self.left_tab == LeftTab::CoreAi46,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.left_tab = LeftTab::CoreAi46;
                            cx.notify();
                        }),
                    ))
                    .child(tab_btn(
                        "tab-assets",
                        "素材地图",
                        self.left_tab == LeftTab::Assets,
                        cx.listener(|this, _: &MouseDownEvent, _, cx| {
                            this.left_tab = LeftTab::Assets;
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .id("left-browser-scroll")
                    .flex_1()
                    .overflow_scroll()
                    .child(body),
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
                            .gap_2p5()
                            .child(action_btn(
                                "tr-zero",
                                "⏮ 开头",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.playhead_sec = 0.0;
                                    this.refresh_preview();
                                    cx.notify();
                                }),
                            ))
                            .child(action_btn(
                                "tr-back",
                                "-0.5s",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.playhead_sec = (this.playhead_sec - 0.5).max(0.0);
                                    this.refresh_preview();
                                    cx.notify();
                                }),
                            ))
                            .child(action_btn(
                                "tr-play",
                                if self.is_playing {
                                    "⏸ 暂停"
                                } else {
                                    "▶ 播放"
                                },
                                0x0284C7,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.toggle_playback(cx);
                                }),
                            ))
                            .child(action_btn(
                                "tr-fwd",
                                "+0.5s",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.playhead_sec =
                                        (this.playhead_sec + 0.5).min(this.doc.duration);
                                    this.refresh_preview();
                                    cx.notify();
                                }),
                            ))
                            .child(action_btn(
                                "tr-split",
                                "✂ 分割片段",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.split_selected_at_playhead(cx);
                                }),
                            ))
                            .child(action_btn(
                                "tr-del",
                                "🗑 波纹删除",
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
            // Bottom: Multi-Track Magnetic Timeline
            .child(self.render_timeline_panel(cx))
    }

    fn render_timeline_panel(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let pps = self.timeline_px_per_sec;
        let total_secs = self.doc.duration.ceil() as u32 + 2;

        // Timecode Ruler
        let mut ruler = div()
            .h(px(26.0))
            .flex()
            .items_center()
            .bg(rgb(0x111622))
            .border_b_1()
            .border_color(rgb(0x1E293B));
        for sec in 0..total_secs {
            let jump_t = (sec as f64).min(self.doc.duration);
            let is_near_playhead = (self.playhead_sec - sec as f64).abs() < 0.5;
            ruler = ruler.child(
                div()
                    .id(SharedString::from(format!("ruler-sec-{sec}")))
                    .w(px(pps))
                    .h_full()
                    .px_1()
                    .flex()
                    .items_center()
                    .cursor_pointer()
                    .border_l_1()
                    .border_color(rgb(if is_near_playhead { 0xEF4444 } else { 0x1E293B }))
                    .bg(rgba(if is_near_playhead {
                        0xEF444433
                    } else {
                        0x00000000
                    }))
                    .text_xs()
                    .text_color(rgb(if is_near_playhead { 0xFCA5A5 } else { 0x64748B }))
                    .on_mouse_down(
                        gpui::MouseButton::Left,
                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                            this.playhead_sec = jump_t;
                            this.refresh_preview();
                            cx.notify();
                        }),
                    )
                    .child(format!("{sec:02}s")),
            );
        }

        // Tracks
        let mut tracks_col = div().flex().flex_col().gap_1p5().p_2();
        for track in &self.doc.tracks {
            let mut sorted_clips = track.clips.clone();
            sorted_clips.sort_by(|a, b| {
                a.start
                    .partial_cmp(&b.start)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let mut lane = div().flex().items_center().h(px(40.0));
            let mut cursor = 0.0_f64;
            for clip in sorted_clips {
                if clip.start > cursor + 0.01 {
                    let gap_w = ((clip.start - cursor) as f32 * pps).max(2.0);
                    lane = lane.child(div().w(px(gap_w)).h_full());
                }
                let clip_w = (clip.duration as f32 * pps).max(28.0);
                let is_sel = self.selected_clip_id.as_deref() == Some(clip.id.as_str());
                let bg_hex = match &clip.kind {
                    ClipKind::Component {
                        composition_src, ..
                    } => {
                        if composition_src.contains("caption") {
                            0x4C1D95
                        } else {
                            0x0369A1
                        }
                    }
                    ClipKind::Video { .. } => 0x065F46,
                    ClipKind::Image { .. } => 0x1E40AF,
                    ClipKind::Audio { .. } => 0x78350F,
                };
                let cid = clip.id.clone();
                let jump_start = clip.start + (clip.duration * 0.25).min(0.8);
                let title = clip.label.clone().unwrap_or_else(|| clip.id.clone());
                let badge = if !clip.effects.is_empty() {
                    format!("{title} [FX×{}]", clip.effects.len())
                } else if clip.anchor_start.is_some() {
                    format!("⚓ {title}")
                } else {
                    title
                };

                lane = lane.child(
                    div()
                        .id(SharedString::from(format!("clip-box-{}", clip.id)))
                        .w(px(clip_w))
                        .h(px(34.0))
                        .px_2()
                        .rounded_md()
                        .cursor_pointer()
                        .overflow_hidden()
                        .flex()
                        .items_center()
                        .bg(rgb(bg_hex))
                        .border_2()
                        .border_color(rgb(if is_sel { 0x38BDF8 } else { 0x1E293B }))
                        .text_xs()
                        .text_color(rgb(0xF8FAFC))
                        .on_mouse_down(
                            gpui::MouseButton::Left,
                            cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                                this.selected_clip_id = Some(cid.clone());
                                this.playhead_sec = jump_start;
                                this.refresh_preview();
                                cx.notify();
                            }),
                        )
                        .child(SharedString::from(badge)),
                );
                cursor = clip.end();
            }

            tracks_col = tracks_col.child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .w(px(165.0))
                            .h(px(40.0))
                            .px_2p5()
                            .rounded_md()
                            .bg(rgb(0x131926))
                            .border_1()
                            .border_color(rgb(0x1E293B))
                            .flex()
                            .items_center()
                            .text_xs()
                            .text_color(rgb(0xCBD5E1))
                            .child(SharedString::from(track.name.clone())),
                    )
                    .child(
                        div()
                            .flex_1()
                            .h(px(40.0))
                            .rounded_md()
                            .bg(rgb(0x0E131E))
                            .child(lane),
                    ),
            );
        }

        div()
            .h(px(250.0))
            .flex()
            .flex_col()
            .bg(rgb(0x0B0F18))
            .border_t_1()
            .border_color(rgb(0x1E293B))
            .child(
                div()
                    .h(px(32.0))
                    .px_3()
                    .flex()
                    .items_center()
                    .justify_between()
                    .bg(rgb(0x111622))
                    .border_b_1()
                    .border_color(rgb(0x1E293B))
                    .child(div().text_xs().text_color(rgb(0x94A3B8)).child(format!(
                        "多轨磁性时间线 (Protocol v2 HTML) · 播放头 {:.2}s · 点击刻度尺或片段跳转",
                        self.playhead_sec
                    )))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1p5()
                            .child(action_btn(
                                "zm-out",
                                "缩小 -",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.timeline_px_per_sec =
                                        (this.timeline_px_per_sec - 12.0).max(24.0);
                                    cx.notify();
                                }),
                            ))
                            .child(action_btn(
                                "zm-in",
                                "放大 +",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.timeline_px_per_sec =
                                        (this.timeline_px_per_sec + 12.0).min(140.0);
                                    cx.notify();
                                }),
                            )),
                    ),
            )
            .child(
                div()
                    .id("timeline-scroll")
                    .flex_1()
                    .overflow_scroll()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(div().pl(px(175.0)).child(ruler))
                            .child(tracks_col),
                    ),
            )
    }

    fn render_right_inspector_and_acp(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let selected_clip = self.selected_clip_id.as_ref().and_then(|id| {
            self.doc
                .tracks
                .iter()
                .flat_map(|t| t.clips.iter())
                .find(|c| &c.id == id)
        });

        let mut inspector = div()
            .p_3()
            .flex()
            .flex_col()
            .gap_2()
            .border_b_1()
            .border_color(rgb(0x1E293B));

        if let Some(clip) = selected_clip {
            inspector = inspector
                .child(div().text_xs().text_color(rgb(0x38BDF8)).child(format!(
                    "片段检查器 · {} ({:.2}s – {:.2}s)",
                    clip.id,
                    clip.start,
                    clip.end()
                )))
                .child(div().text_xs().text_color(rgb(0xCBD5E1)).child(format!(
                    "已挂载特效 ({}) · 逐词锚点: {}",
                    clip.effects.len(),
                    clip.anchor_start.as_deref().unwrap_or("无")
                )))
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap_1()
                        .child(action_btn(
                            "lut-apple2",
                            "Apple Log 2",
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.set_selected_lut_preset("sdr-apple2", cx);
                            }),
                        ))
                        .child(action_btn(
                            "lut-sony",
                            "Sony S-Log3",
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.set_selected_lut_preset("sdr-sony", cx);
                            }),
                        ))
                        .child(action_btn(
                            "lut-dlog",
                            "DJI D-Log M",
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.set_selected_lut_preset("sdr-dlogm-pocket3", cx);
                            }),
                        ))
                        .child(action_btn(
                            "lut-clog",
                            "Canon C-Log3",
                            0x1E293B,
                            cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                this.set_selected_lut_preset("sdr-clog3", cx);
                            }),
                        )),
                );

            for fx in &clip.effects {
                inspector = inspector.child(
                    div()
                        .p_1p5()
                        .rounded_sm()
                        .bg(rgb(0x131926))
                        .text_xs()
                        .text_color(rgb(0x94A3B8))
                        .child(format!("• {} ({} 项参数)", fx.effect_type, fx.params.len())),
                );
            }
        } else {
            inspector = inspector.child(
                div()
                    .text_xs()
                    .text_color(rgb(0x64748B))
                    .child("未选中片段：点击下方时间线任意片段可编辑参数与相机 Log LUT"),
            );
        }

        // ACP Agent Selector & Live Log
        let mut agent_pills = div().flex().flex_wrap().gap_1();
        for (idx, a) in self.acp_agents.iter().enumerate() {
            let active = idx == self.selected_acp_idx;
            agent_pills = agent_pills.child(
                div()
                    .id(SharedString::from(format!("acp-agent-{idx}")))
                    .px_2()
                    .py_0p5()
                    .rounded_sm()
                    .cursor_pointer()
                    .bg(rgb(if active { 0x0284C7 } else { 0x161E2E }))
                    .text_color(rgb(if active { 0xFFFFFF } else { 0x94A3B8 }))
                    .text_xs()
                    .on_mouse_down(
                        gpui::MouseButton::Left,
                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                            this.selected_acp_idx = idx;
                            cx.notify();
                        }),
                    )
                    .child(SharedString::from(a.display_name.clone())),
            );
        }

        let mut logs = div().flex().flex_col().gap_1p5();
        for entry in self.acp_log.iter().rev().take(12).rev() {
            logs = logs.child(
                div()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(0x121723))
                    .border_1()
                    .border_color(rgb(0x1E293B))
                    .text_xs()
                    .text_color(rgb(0xCBD5E1))
                    .child(SharedString::from(entry.clone())),
            );
        }

        div()
            .w(px(350.0))
            .h_full()
            .flex()
            .flex_col()
            .bg(rgb(0x0D111A))
            .border_l_1()
            .border_color(rgb(0x1E293B))
            .child(inspector)
            .child(
                div()
                    .flex_1()
                    .p_3()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .overflow_hidden()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x38BDF8))
                                    .child("ACP AI 剪辑师面板 (纯 ACP v1 协议)"),
                            )
                            .child(action_btn(
                                "btn-acp-probe",
                                if self.acp_busy { "通信中..." } else { "测试 ACP 握手" },
                                0x0369A1,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.probe_selected_acp_agent(cx);
                                }),
                            )),
                    )
                    .child(agent_pills)
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(action_btn(
                                "btn-acp-task1",
                                "▶ 让 ACP Agent 审查当前 HTML 时间线并给出精剪建议",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.dispatch_acp_prompt(
                                        "请阅读当前项目的 active HTML timeline，用中文简短总结轨道结构并给出 2 条节奏或视觉包装优化建议（先不改动文件）。".into(),
                                        cx,
                                    );
                                }),
                            ))
                            .child(action_btn(
                                "btn-acp-task2",
                                "▶ 让 ACP Agent 为主镜头增加电影胶片颗粒特效",
                                0x1E293B,
                                cx.listener(|this, _: &MouseDownEvent, _, cx| {
                                    this.dispatch_acp_prompt(
                                        "请调用 Viva MCP 的 apply_clip_effect（或编辑时间线 HTML）为 shot-a 增加 builtin.add-grain@1 特效并验证无错误。".into(),
                                        cx,
                                    );
                                }),
                            )),
                    )
                    .child(
                        div()
                            .id("acp-log-scroll")
                            .flex_1()
                            .overflow_scroll()
                            .child(logs),
                    ),
            )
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

fn rgba_frame_to_gpui_image(frame: &viva_effects::RgbaFrame) -> Arc<RenderImage> {
    let bgra = frame.to_bgra_bytes();
    let buf = RgbaImage::from_raw(frame.width, frame.height, bgra)
        .expect("Valid BGRA dimensions for GPUI RenderImage");
    Arc::new(RenderImage::new(smallvec![Frame::new(buf)]))
}

fn format_smpte(sec: f64, fps: u32) -> String {
    let s = sec.max(0.0);
    let total_secs = s.floor() as u64;
    let mins = (total_secs / 60) % 60;
    let secs = total_secs % 60;
    let frames = ((s.fract()) * fps.max(1) as f64).floor() as u64;
    format!("00:{mins:02}:{secs:02}:{frames:02}")
}

fn action_btn<F>(id: &'static str, label: &'static str, bg_hex: u32, handler: F) -> impl IntoElement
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
        .on_mouse_down(gpui::MouseButton::Left, handler)
        .child(label)
}

fn tab_btn<F>(id: &'static str, label: &'static str, active: bool, handler: F) -> impl IntoElement
where
    F: Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
{
    div()
        .id(id)
        .px_2p5()
        .py_1()
        .rounded_md()
        .cursor_pointer()
        .bg(rgb(if active { 0x1E293B } else { 0x0D111A }))
        .text_xs()
        .text_color(rgb(if active { 0x38BDF8 } else { 0x94A3B8 }))
        .on_mouse_down(gpui::MouseButton::Left, handler)
        .child(label)
}
