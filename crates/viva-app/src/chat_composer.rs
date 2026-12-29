//! Focusable ACP Chat Composer & Real-Time Streaming Turn View (`AcpStreamEvent::TextDelta` & `ToolActivity`).

use gpui::{
    ClipboardItem, Context, CursorStyle, KeyDownEvent, MouseButton, MouseDownEvent, SharedString,
    Window, div, prelude::*, px, rgb,
};
use viva_acp::{AcpPromptResult, AcpStreamEvent, AcpStudioClient};

use crate::workbench::{VivaWorkbench, action_btn};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatMessageRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub id: usize,
    pub role: ChatMessageRole,
    pub header: String,
    pub body: String,
    pub streaming: bool,
}

#[derive(Debug, Clone)]
pub struct ChatComposerState {
    pub input_text: String,
    pub cursor_char_idx: usize,
    pub messages: Vec<ChatMessage>,
    pub active_stream_msg_id: Option<usize>,
    pub live_tool_activities: Vec<String>,
    next_msg_id: usize,
}

impl ChatComposerState {
    pub fn new(initial_notes: Vec<String>) -> Self {
        let mut state = Self {
            input_text: String::new(),
            cursor_char_idx: 0,
            messages: Vec::new(),
            active_stream_msg_id: None,
            live_tool_activities: Vec::new(),
            next_msg_id: 1,
        };
        for note in initial_notes {
            state.push_system(note);
        }
        state
    }

    fn alloc_id(&mut self) -> usize {
        let id = self.next_msg_id;
        self.next_msg_id += 1;
        id
    }

    fn char_len(&self) -> usize {
        self.input_text.chars().count()
    }

    fn byte_offset_for_char(&self, char_idx: usize) -> usize {
        self.input_text
            .char_indices()
            .nth(char_idx)
            .map(|(byte_idx, _)| byte_idx)
            .unwrap_or(self.input_text.len())
    }

    pub fn insert_str(&mut self, raw: &str) {
        let sanitized: String = raw
            .replace('\r', "")
            .chars()
            .map(|c| if c == '\n' || c == '\t' { ' ' } else { c })
            .filter(|c| !c.is_control())
            .collect();
        if sanitized.is_empty() {
            return;
        }
        let clamped_idx = self.cursor_char_idx.min(self.char_len());
        let byte_idx = self.byte_offset_for_char(clamped_idx);
        self.input_text.insert_str(byte_idx, &sanitized);
        self.cursor_char_idx = clamped_idx + sanitized.chars().count();
    }

    pub fn backspace(&mut self) {
        let clamped_idx = self.cursor_char_idx.min(self.char_len());
        if clamped_idx == 0 {
            return;
        }
        let start = self.byte_offset_for_char(clamped_idx - 1);
        let end = self.byte_offset_for_char(clamped_idx);
        self.input_text.replace_range(start..end, "");
        self.cursor_char_idx = clamped_idx - 1;
    }

    pub fn delete_forward(&mut self) {
        let len = self.char_len();
        let clamped_idx = self.cursor_char_idx.min(len);
        if clamped_idx >= len {
            return;
        }
        let start = self.byte_offset_for_char(clamped_idx);
        let end = self.byte_offset_for_char(clamped_idx + 1);
        self.input_text.replace_range(start..end, "");
    }

    pub fn move_left(&mut self) {
        self.cursor_char_idx = self.cursor_char_idx.saturating_sub(1);
    }

    pub fn move_right(&mut self) {
        let len = self.char_len();
        if self.cursor_char_idx < len {
            self.cursor_char_idx += 1;
        }
    }

    pub fn move_home(&mut self) {
        self.cursor_char_idx = 0;
    }

    pub fn move_end(&mut self) {
        self.cursor_char_idx = self.char_len();
    }

    pub fn clear_input(&mut self) {
        self.input_text.clear();
        self.cursor_char_idx = 0;
    }

    pub fn take_prompt(&mut self) -> Option<String> {
        let trimmed = self.input_text.trim().to_string();
        if trimmed.is_empty() {
            return None;
        }
        self.clear_input();
        Some(trimmed)
    }

    pub fn split_at_cursor(&self) -> (&str, &str) {
        let idx = self.cursor_char_idx.min(self.char_len());
        let byte_idx = self.byte_offset_for_char(idx);
        (&self.input_text[..byte_idx], &self.input_text[byte_idx..])
    }

    pub fn push_system(&mut self, body: impl Into<String>) {
        let id = self.alloc_id();
        self.messages.push(ChatMessage {
            id,
            role: ChatMessageRole::System,
            header: "系统".into(),
            body: body.into(),
            streaming: false,
        });
    }

    pub fn push_user(&mut self, agent_id: &str, prompt: &str) {
        let id = self.alloc_id();
        self.messages.push(ChatMessage {
            id,
            role: ChatMessageRole::User,
            header: format!("你 -> [{agent_id}]"),
            body: prompt.to_string(),
            streaming: false,
        });
    }

    pub fn begin_assistant_stream(&mut self, agent_display: &str) {
        let id = self.alloc_id();
        self.live_tool_activities.clear();
        self.active_stream_msg_id = Some(id);
        self.messages.push(ChatMessage {
            id,
            role: ChatMessageRole::Assistant,
            header: format!("{agent_display} (流式响应中...)"),
            body: String::new(),
            streaming: true,
        });
    }

    pub fn apply_stream_event(&mut self, ev: AcpStreamEvent) {
        match ev {
            AcpStreamEvent::AgentConnected { name, version } => {
                if let Some(msg) = self.active_stream_msg_mut() {
                    msg.header = format!("{name} v{version} (流式响应中...)");
                }
            }
            AcpStreamEvent::SessionStarted { session_id } => {
                self.live_tool_activities
                    .push(format!("ACP 会话已建立: {session_id}"));
            }
            AcpStreamEvent::TextDelta(chunk) => {
                if let Some(msg) = self.active_stream_msg_mut() {
                    msg.body.push_str(&chunk);
                } else {
                    let id = self.alloc_id();
                    self.active_stream_msg_id = Some(id);
                    self.messages.push(ChatMessage {
                        id,
                        role: ChatMessageRole::Assistant,
                        header: "ACP Agent".into(),
                        body: chunk,
                        streaming: true,
                    });
                }
            }
            AcpStreamEvent::ToolActivity(activity) => {
                let entry = format!("🔧 {activity}");
                if self.live_tool_activities.last() != Some(&entry) {
                    self.live_tool_activities.push(entry.clone());
                }
                let id = self.alloc_id();
                self.messages.push(ChatMessage {
                    id,
                    role: ChatMessageRole::Tool,
                    header: "MCP / 工具活动".into(),
                    body: activity,
                    streaming: false,
                });
            }
        }
    }

    pub fn finish_assistant_stream(&mut self, rep: &AcpPromptResult) {
        if let Some(msg) = self.active_stream_msg_mut() {
            msg.header = format!(
                "{} v{} · {}",
                rep.agent_name, rep.agent_version, rep.stop_reason
            );
            if msg.body.trim().is_empty() && !rep.reply_text.trim().is_empty() {
                msg.body = rep.reply_text.clone();
            }
            msg.streaming = false;
        } else {
            let id = self.alloc_id();
            self.messages.push(ChatMessage {
                id,
                role: ChatMessageRole::Assistant,
                header: format!("{} v{}", rep.agent_name, rep.agent_version),
                body: rep.reply_text.clone(),
                streaming: false,
            });
        }
        self.active_stream_msg_id = None;
    }

    pub fn fail_assistant_stream(&mut self, err: &str) {
        if let Some(msg) = self.active_stream_msg_mut() {
            msg.streaming = false;
            if msg.body.is_empty() {
                msg.body = format!("执行异常: {err}");
            } else {
                msg.body.push_str(&format!("\n[异常: {err}]"));
            }
        } else {
            self.push_system(format!("ACP 执行异常: {err}"));
        }
        self.active_stream_msg_id = None;
    }

    fn active_stream_msg_mut(&mut self) -> Option<&mut ChatMessage> {
        let active_id = self.active_stream_msg_id?;
        self.messages.iter_mut().find(|m| m.id == active_id)
    }
}

impl VivaWorkbench {
    pub(crate) fn handle_chat_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let ks = &event.keystroke;
        let mods = ks.modifiers;
        let key = ks.key.as_str();

        // Escape blurs the chat input and returns keyboard focus to the NLE stage/timeline
        if key == "escape" {
            window.focus(&self.focus_handle, cx);
            cx.stop_propagation();
            cx.notify();
            return;
        }

        // Cmd+V paste from macOS clipboard
        if mods.platform && key == "v" {
            if let Some(item) = cx.read_from_clipboard()
                && let Some(text) = item.text()
            {
                self.chat.insert_str(&text);
            }
            cx.stop_propagation();
            cx.notify();
            return;
        }

        // Cmd+C copy current draft prompt
        if mods.platform && key == "c" {
            if !self.chat.input_text.is_empty() {
                cx.write_to_clipboard(ClipboardItem::new_string(self.chat.input_text.clone()));
            }
            cx.stop_propagation();
            return;
        }

        // Cmd+Backspace clears the composer buffer
        if mods.platform && key == "backspace" {
            self.chat.clear_input();
            cx.stop_propagation();
            cx.notify();
            return;
        }

        // Cmd+Left / Cmd+Right jump to start/end
        if mods.platform && key == "left" {
            self.chat.move_home();
            cx.stop_propagation();
            cx.notify();
            return;
        }
        if mods.platform && key == "right" {
            self.chat.move_end();
            cx.stop_propagation();
            cx.notify();
            return;
        }

        // Enter submits the prompt to the selected ACP agent
        if key == "enter" && !mods.platform && !mods.control {
            self.submit_chat_input(cx);
            cx.stop_propagation();
            return;
        }

        // Editing navigation & deletion keys
        match key {
            "backspace" => {
                self.chat.backspace();
                cx.stop_propagation();
                cx.notify();
                return;
            }
            "delete" => {
                self.chat.delete_forward();
                cx.stop_propagation();
                cx.notify();
                return;
            }
            "left" => {
                self.chat.move_left();
                cx.stop_propagation();
                cx.notify();
                return;
            }
            "right" => {
                self.chat.move_right();
                cx.stop_propagation();
                cx.notify();
                return;
            }
            "home" => {
                self.chat.move_home();
                cx.stop_propagation();
                cx.notify();
                return;
            }
            "end" => {
                self.chat.move_end();
                cx.stop_propagation();
                cx.notify();
                return;
            }
            "space" if !mods.platform && !mods.control && !mods.alt => {
                self.chat.insert_str(" ");
                cx.stop_propagation();
                cx.notify();
                return;
            }
            _ => {}
        }

        // Regular character input (including IME / Shift-modified characters)
        if !mods.platform && !mods.control {
            if let Some(ref ch) = ks.key_char
                && !ch.is_empty()
                && !ch.chars().all(|c| c.is_control())
            {
                self.chat.insert_str(ch);
                cx.stop_propagation();
                cx.notify();
                return;
            }
            if key.chars().count() == 1 {
                let s = if mods.shift {
                    key.to_uppercase()
                } else {
                    key.to_string()
                };
                self.chat.insert_str(&s);
                cx.stop_propagation();
                cx.notify();
                return;
            }
        }

        // Prevent unhandled keystrokes inside chat input from leaking to stage shortcuts
        cx.stop_propagation();
    }

    pub(crate) fn submit_chat_input(&mut self, cx: &mut Context<Self>) {
        let Some(prompt) = self.chat.take_prompt() else {
            return;
        };
        if self.acp_agents.is_empty() {
            self.chat.push_user("local", &prompt);
            self.chat.push_system(
                "未在本机 PATH 检测到外部 ACP Agent（如 fx / opencode / cursor-agent），无法派发远程会话。",
            );
            self.status_banner = "未检测到可用 ACP Agent".into();
            cx.notify();
            return;
        }
        self.dispatch_acp_prompt(prompt, cx);
    }

    pub(crate) fn probe_selected_acp_agent(&mut self, cx: &mut Context<Self>) {
        if self.acp_busy || self.acp_agents.is_empty() {
            return;
        }
        let agent = self.acp_agents[self.selected_acp_idx].clone();
        self.acp_busy = true;
        self.chat.push_system(format!(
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
                        view.chat.push_system(msg);
                    }
                    Err(e) => {
                        view.chat.push_system(format!("ACP 握手失败: {e}"));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn dispatch_acp_prompt(&mut self, prompt: String, cx: &mut Context<Self>) {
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
        self.chat.push_user(&agent.id, &prompt);
        self.chat.begin_assistant_stream(&agent.display_name);
        self.status_banner = format!("ACP [{}] 正在流式处理指令...", agent.display_name);
        cx.notify();

        let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel::<AcpStreamEvent>();

        // Real-time UI stream consumer: wakes immediately on each TextDelta / ToolActivity
        cx.spawn(async move |this, cx| {
            while let Some(ev) = ev_rx.recv().await {
                let keep_going = this
                    .update(cx, |view, cx| {
                        if let AcpStreamEvent::ToolActivity(ref act) = ev {
                            view.status_banner = format!("ACP 工具调用: {act}");
                        }
                        view.chat.apply_stream_event(ev);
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

        // Background ACP v1 JSON-RPC 2.0 session executor
        cx.spawn(async move |this, cx| {
            let outcome = cx
                .background_executor()
                .spawn(async move {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()?;
                    rt.block_on(async move {
                        let client = AcpStudioClient::new(agent, viva_cli);
                        let res = client
                            .run_editing_prompt(&project_root, &prompt, |ev| {
                                let _ = ev_tx.send(ev);
                            })
                            .await;
                        drop(ev_tx);
                        res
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
                        view.chat.finish_assistant_stream(&rep);
                        view.status_banner =
                            format!("ACP 回合完成 ({}) · 时间线已同步", rep.stop_reason);
                    }
                    Err(e) => {
                        view.chat.fail_assistant_stream(&e.to_string());
                        view.status_banner = format!("ACP 执行异常: {e}");
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(crate) fn render_acp_chat_panel(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let chat_focused = self.chat_focus_handle.is_focused(window);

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
                        MouseButton::Left,
                        cx.listener(move |this, _: &MouseDownEvent, _, cx| {
                            this.selected_acp_idx = idx;
                            cx.notify();
                        }),
                    )
                    .child(SharedString::from(a.display_name.clone())),
            );
        }

        let mut message_list = div().flex().flex_col().gap_1p5();
        for msg in self.chat.messages.iter().rev().take(18).rev() {
            let (bg_hex, border_hex, header_color) = match msg.role {
                ChatMessageRole::User => (0x0F2942, 0x0369A1, 0x7DD3FC),
                ChatMessageRole::Assistant => (
                    0x121928,
                    if msg.streaming { 0x38BDF8 } else { 0x1E293B },
                    0x34D399,
                ),
                ChatMessageRole::Tool => (0x1C1917, 0x78350F, 0xFBBF24),
                ChatMessageRole::System => (0x121723, 0x1E293B, 0x94A3B8),
            };
            let display_body = if msg.body.is_empty() && msg.streaming {
                "正在等待 ACP 流式输出...".to_string()
            } else {
                msg.body.clone()
            };
            message_list = message_list.child(
                div()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(bg_hex))
                    .border_1()
                    .border_color(rgb(border_hex))
                    .flex()
                    .flex_col()
                    .gap_0p5()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(header_color))
                            .child(SharedString::from(msg.header.clone())),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0xE2E8F0))
                            .child(SharedString::from(display_body)),
                    ),
            );
        }

        // Composer input box with real keyboard focus, cursor indicator, and Cmd+V paste
        let (before_caret, after_caret) = self.chat.split_at_cursor();
        let is_empty = self.chat.input_text.is_empty();

        let input_content = if is_empty && !chat_focused {
            div()
                .text_xs()
                .text_color(rgb(0x64748B))
                .child("点击此处输入剪辑指令 (支持 ⌘V 粘贴, Enter 发送, Esc 返回时间线)")
        } else {
            let mut row = div()
                .flex()
                .flex_wrap()
                .items_center()
                .text_xs()
                .text_color(rgb(0xF8FAFC));
            if !before_caret.is_empty() {
                row = row.child(SharedString::from(before_caret.to_string()));
            }
            if chat_focused {
                row = row.child(div().w(px(1.5)).h(px(14.0)).bg(rgb(0x38BDF8)));
            }
            if !after_caret.is_empty() {
                row = row.child(SharedString::from(after_caret.to_string()));
            }
            if is_empty && chat_focused {
                row = row.child(
                    div()
                        .ml_1()
                        .text_xs()
                        .text_color(rgb(0x475569))
                        .child("输入 Prompt 后按 Enter..."),
                );
            }
            row
        };

        let composer_box = div()
            .id("acp-chat-input")
            .track_focus(&self.chat_focus_handle)
            .flex_1()
            .min_h(px(34.0))
            .px_2p5()
            .py_1p5()
            .rounded_md()
            .cursor(CursorStyle::IBeam)
            .bg(rgb(if chat_focused { 0x0B1526 } else { 0x111827 }))
            .border_1()
            .border_color(rgb(if chat_focused { 0x38BDF8 } else { 0x334155 }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _: &MouseDownEvent, window, cx| {
                    window.focus(&this.chat_focus_handle, cx);
                    this.chat.move_end();
                    cx.stop_propagation();
                    cx.notify();
                }),
            )
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                this.handle_chat_key_down(event, window, cx);
            }))
            .child(input_content);

        let send_btn = div()
            .id("btn-acp-send")
            .px_2p5()
            .py_1p5()
            .rounded_md()
            .cursor_pointer()
            .bg(rgb(if self.acp_busy { 0x334155 } else { 0x0284C7 }))
            .hover(|s| s.opacity(0.88))
            .text_xs()
            .text_color(rgb(0xFFFFFF))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _: &MouseDownEvent, window, cx| {
                    window.focus(&this.chat_focus_handle, cx);
                    this.submit_chat_input(cx);
                    cx.stop_propagation();
                }),
            )
            .child(if self.acp_busy { "…" } else { "发送 ↵" });

        div()
            .flex_1()
            .min_h(px(220.0))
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
                            .child(if chat_focused {
                                "ACP AI 剪辑师 · 输入已聚焦 (Esc 返回快捷键)"
                            } else {
                                "ACP AI 剪辑师面板 (纯 ACP v1 流式协议)"
                            }),
                    )
                    .child(action_btn(
                        "btn-acp-probe",
                        if self.acp_busy {
                            "通信中..."
                        } else {
                            "测试握手"
                        },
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
                    .gap_1()
                    .child(action_btn(
                        "btn-acp-task1",
                        "▶ 审查时间线",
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
                        "▶ 胶片颗粒特效",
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
                    .child(message_list),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1p5()
                    .child(composer_box)
                    .child(send_btn),
            )
    }
}
