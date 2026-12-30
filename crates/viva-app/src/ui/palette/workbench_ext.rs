//! `VivaWorkbench` integration for the global ⌘K Command Palette overlay.

use super::catalog::{AppActionId, CatalogLocale, ProjectContext, SlashCommandId};
use super::state::PaletteAction;
use super::view::{PaletteCallbacks, render_command_palette_overlay};
use crate::ui::i18n::{AppLocale, current_locale};
use crate::workbench::{LeftTab, VivaWorkbench};
use gpui::{AnyElement, Context, Entity, Focusable, KeyDownEvent, Window, div, prelude::*};
use gpui_component::input::{InputEvent, InputState};
use rust_i18n::t;
use std::rc::Rc;
use viva_render::ExportFormat;

const PALETTE_ZOOM_STEP_PX_PER_SEC: f32 = 12.0;
const PALETTE_ZOOM_MIN_PX_PER_SEC: f32 = 24.0;
const PALETTE_ZOOM_MAX_PX_PER_SEC: f32 = 140.0;

fn active_catalog_locale() -> CatalogLocale {
    match current_locale() {
        AppLocale::En => CatalogLocale::En,
        AppLocale::ZhCn => CatalogLocale::ZhCn,
    }
}

impl VivaWorkbench {
    /// Builds the live [`ProjectContext`] snapshot from the current timeline doc and media map.
    pub(crate) fn palette_project_context(&self) -> ProjectContext {
        ProjectContext::from_doc_and_media(&self.doc, &self.media_map)
    }

    /// Lazily initializes the native `gpui-component` search input entity for CJK IME support.
    fn ensure_palette_search_input(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<InputState> {
        let placeholder = t!("palette.placeholder").into_owned();
        if let Some(existing) = self.palette_ui.search_input.clone() {
            if self.palette_ui.last_placeholder.as_deref() != Some(placeholder.as_str()) {
                let ph = placeholder.clone();
                existing.update(cx, |s, cx| {
                    s.set_placeholder(ph, window, cx);
                });
                self.palette_ui.last_placeholder = Some(placeholder);
            }
            return existing;
        }

        let ph = placeholder.clone();
        let input = cx.new(|cx| InputState::new(window, cx).placeholder(ph));
        let sub = cx.subscribe_in(
            &input,
            window,
            |this, entity, ev: &InputEvent, window, cx| match ev {
                InputEvent::Change => {
                    let value = entity.read(cx).value().to_string();
                    if this.palette_ui.query != value {
                        let project = this.palette_project_context();
                        this.palette_ui.set_query(value, &project);
                        cx.notify();
                    }
                }
                InputEvent::PressEnter { shift, secondary } => {
                    if !this.palette_ui.is_open {
                        return;
                    }
                    let action = if *shift || *secondary {
                        this.palette_ui.send_selected_to_agent()
                    } else {
                        this.palette_ui.activate_selected()
                    };
                    if let Some(act) = action {
                        this.execute_palette_action(act, window, cx);
                    } else {
                        cx.notify();
                    }
                }
                InputEvent::Focus | InputEvent::Blur => {}
            },
        );
        self.palette_ui.search_input = Some(input.clone());
        self.palette_ui.search_input_sub = Some(sub);
        self.palette_ui.last_placeholder = Some(placeholder);
        input
    }

    /// Opens the global ⌘K Command Palette refreshed against the live project and active locale.
    pub(crate) fn open_command_palette(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let project = self.palette_project_context();
        self.palette_ui
            .sync_locale(active_catalog_locale(), &project);
        self.palette_ui.open(&project);
        let input = self.ensure_palette_search_input(window, cx);
        input.update(cx, |s, cx| {
            s.set_value(String::new(), window, cx);
        });
        let fh = input.read(cx).focus_handle(cx);
        window.focus(&fh, cx);
        cx.notify();
    }

    /// Toggles the global ⌘K Command Palette overlay.
    pub(crate) fn toggle_command_palette(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.palette_ui.is_open {
            self.palette_ui.close();
            window.focus(&self.focus_handle, cx);
            cx.notify();
        } else {
            self.open_command_palette(window, cx);
        }
    }

    /// Closes the ⌘K Command Palette overlay.
    pub(crate) fn close_command_palette(&mut self, cx: &mut Context<Self>) {
        if self.palette_ui.is_open {
            self.palette_ui.close();
            cx.notify();
        }
    }

    /// Handles keyboard navigation, filter cycling, and escape while the palette is open.
    /// Text input, backspace, IME preedit/commit, and Enter are delegated to the focused
    /// `gpui-component` `Input` when initialized.
    pub(crate) fn handle_palette_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.palette_ui.is_open {
            return false;
        }
        let ks = &event.keystroke;
        let key = ks.key.as_str();
        let mods = &ks.modifiers;

        if key == "escape" {
            self.close_command_palette(cx);
            window.focus(&self.focus_handle, cx);
            return true;
        }
        if key == "up" || (mods.control && key == "p") {
            self.palette_ui.move_selection(-1);
            cx.notify();
            return true;
        }
        if key == "down" || (mods.control && key == "n") {
            self.palette_ui.move_selection(1);
            cx.notify();
            return true;
        }
        if key == "pageup" {
            self.palette_ui.move_selection(-6);
            cx.notify();
            return true;
        }
        if key == "pagedown" {
            self.palette_ui.move_selection(6);
            cx.notify();
            return true;
        }
        if key == "tab" {
            let project = self.palette_project_context();
            self.palette_ui.cycle_filter(!mods.shift, &project);
            cx.notify();
            return true;
        }
        // When the native Input is active, let it own typing, backspace, IME composition, and
        // Enter (`InputEvent::PressEnter`) so CJK preedit/commit never triggers early.
        if self.palette_ui.search_input.is_some() {
            return false;
        }
        if key == "enter" {
            let action = if mods.shift {
                self.palette_ui.send_selected_to_agent()
            } else {
                self.palette_ui.activate_selected()
            };
            if let Some(act) = action {
                self.execute_palette_action(act, window, cx);
            } else {
                cx.notify();
            }
            return true;
        }
        if key == "backspace" {
            let project = self.palette_project_context();
            if mods.platform {
                self.palette_ui.set_query(String::new(), &project);
            } else {
                self.palette_ui.pop_char(&project);
            }
            cx.notify();
            return true;
        }
        // Ignore command-modified shortcuts so global keys like Cmd+K / Cmd+Q behave normally.
        if mods.platform || mods.control || mods.alt {
            return false;
        }
        if let Some(key_char) = &ks.key_char
            && !key_char.is_empty()
            && !key_char.chars().any(char::is_control)
        {
            let project = self.palette_project_context();
            self.palette_ui.push_str(key_char, &project);
            cx.notify();
            return true;
        }
        if key == "space" {
            let project = self.palette_project_context();
            self.palette_ui.push_str(" ", &project);
            cx.notify();
            return true;
        }
        false
    }

    /// Executes a resolved [`PaletteAction`] against the live workbench.
    pub(crate) fn execute_palette_action(
        &mut self,
        action: PaletteAction,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match action {
            PaletteAction::RunAppAction(id) => self.run_palette_app_action(id, window, cx),
            PaletteAction::ApplyEffect(effect_id) => {
                self.apply_effect_to_selected(&effect_id, cx);
                window.focus(&self.focus_handle, cx);
            }
            PaletteAction::RunCoreAi(operator_id) => {
                self.run_coreai_demo(operator_id, cx);
                window.focus(&self.focus_handle, cx);
            }
            PaletteAction::RunSlashCommand(cmd) => self.run_palette_slash_command(cmd, window, cx),
            PaletteAction::JumpToTime(sec) => {
                self.playhead_sec = sec.clamp(0.0, self.doc.duration.max(0.0));
                self.refresh_preview();
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            PaletteAction::SelectClip(clip_id) => {
                let start = self
                    .doc
                    .tracks
                    .iter()
                    .flat_map(|t| t.clips.iter())
                    .find(|c| c.id == clip_id)
                    .map(|c| c.start);
                self.selected_clip_id = Some(clip_id);
                if let Some(s) = start {
                    self.playhead_sec = s.clamp(0.0, self.doc.duration.max(0.0));
                    self.refresh_preview();
                }
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            PaletteAction::SelectAsset(_asset_id) => {
                self.open_drawer(LeftTab::Assets);
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            PaletteAction::SendToAgent {
                insert_text,
                prompt,
                ..
            } => {
                let payload = if prompt.trim().is_empty() {
                    insert_text
                } else {
                    prompt
                };
                self.insert_text_into_chat_and_focus(&payload, window, cx);
            }
        }
    }

    fn run_palette_app_action(
        &mut self,
        id: AppActionId,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match id {
            AppActionId::OpenCommandPalette => self.toggle_command_palette(window, cx),
            AppActionId::UndoEdit => self.undo_revision(cx),
            AppActionId::RedoEdit => self.redo_revision(cx),
            AppActionId::TogglePlay => self.toggle_playback(cx),
            AppActionId::SplitClip => self.split_selected_at_playhead(cx),
            AppActionId::DeleteClip => self.delete_selected_clip(cx),
            AppActionId::ToggleSafeZones => {
                self.show_safe_zones = !self.show_safe_zones;
                self.refresh_preview();
                cx.notify();
            }
            AppActionId::ExportMp4 => self.run_export(ExportFormat::Mp4, "viva-master.mp4", cx),
            AppActionId::ImportMedia => self.trigger_local_media_import(cx),
            AppActionId::AddMarker => self.add_marker_at_playhead(cx),
            AppActionId::ZoomInTimeline => {
                self.timeline_px_per_sec = (self.timeline_px_per_sec
                    + PALETTE_ZOOM_STEP_PX_PER_SEC)
                    .min(PALETTE_ZOOM_MAX_PX_PER_SEC);
                cx.notify();
            }
            AppActionId::ZoomOutTimeline => {
                self.timeline_px_per_sec = (self.timeline_px_per_sec
                    - PALETTE_ZOOM_STEP_PX_PER_SEC)
                    .max(PALETTE_ZOOM_MIN_PX_PER_SEC);
                cx.notify();
            }
            AppActionId::FocusEffectSearch => {
                self.open_drawer(LeftTab::Effects328);
                window.focus(&self.effect_search_focus_handle, cx);
                cx.notify();
            }
            AppActionId::QuitApp => {
                let _ = viva_apple_sys::audio_player_stop();
                cx.quit();
            }
        }
    }

    fn run_palette_slash_command(
        &mut self,
        cmd: SlashCommandId,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match cmd {
            SlashCommandId::Export => self.run_export(ExportFormat::Mp4, "viva-master.mp4", cx),
            SlashCommandId::SplitAtPlayhead => self.split_selected_at_playhead(cx),
            SlashCommandId::AddMarker => self.add_marker_at_playhead(cx),
            SlashCommandId::ImportMedia => self.trigger_local_media_import(cx),
            SlashCommandId::Undo => self.undo_revision(cx),
            SlashCommandId::Redo => self.redo_revision(cx),
            SlashCommandId::RemovePauses => self.run_coreai_demo("vad".to_string(), cx),
            SlashCommandId::AddCaptions => self.run_coreai_demo("transcribe".to_string(), cx),
            SlashCommandId::CleanAudio => self.run_coreai_demo("audio_clean".to_string(), cx),
            SlashCommandId::DetectBeats => self.run_coreai_demo("beats".to_string(), cx),
            SlashCommandId::OcrText => self.run_coreai_demo("ocr".to_string(), cx),
            SlashCommandId::CutoutSubject => self.run_coreai_demo("matte".to_string(), cx),
            SlashCommandId::UpscaleClip => self.run_coreai_demo("upscale".to_string(), cx),
            SlashCommandId::SeparateSpeakers => self.run_coreai_demo("diarization".to_string(), cx),
            SlashCommandId::DraftVoiceover => self.run_coreai_demo("scratch_tts".to_string(), cx),
            SlashCommandId::AutoColor => self.apply_effect_to_selected("builtin.auto-color@1", cx),
            SlashCommandId::SummarizeTimeline => {
                let prompt = self
                    .palette_ui
                    .catalog()
                    .entries()
                    .iter()
                    .find(|e| e.id == "slash:summarize")
                    .and_then(|e| e.prompt_template.clone())
                    .unwrap_or_else(|| "/summarize".to_string());
                self.insert_text_into_chat_and_focus(&prompt, window, cx);
            }
        }
    }

    /// Renders the global ⌘K Command Palette overlay when open (empty element otherwise).
    pub(crate) fn render_command_palette(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        if !self.palette_ui.is_open {
            return div().into_any_element();
        }
        let project = self.palette_project_context();
        self.palette_ui
            .sync_locale(active_catalog_locale(), &project);
        let _ = self.ensure_palette_search_input(window, cx);

        let entity_close = cx.entity();
        let entity_filter = cx.entity();
        let entity_activate = cx.entity();
        let entity_send = cx.entity();
        let win_close = window.window_handle();
        let win_activate = window.window_handle();
        let win_send = window.window_handle();

        let overlay = render_command_palette_overlay(
            &self.palette_ui,
            cx,
            PaletteCallbacks {
                on_close: Rc::new(move |app| {
                    let _ = win_close.update(app, |_, window, app| {
                        entity_close.update(app, |this, cx| {
                            this.close_command_palette(cx);
                            window.focus(&this.focus_handle, cx);
                        });
                    });
                }),
                on_select_filter: Rc::new(move |filter, app| {
                    entity_filter.update(app, |this, cx| {
                        let proj = this.palette_project_context();
                        this.palette_ui.set_filter(filter, &proj);
                        cx.notify();
                    });
                }),
                on_activate: Rc::new(move |idx, app| {
                    let _ = win_activate.update(app, |_, window, app| {
                        entity_activate.update(app, |this, cx| {
                            if let Some(act) = this.palette_ui.activate_index(idx) {
                                this.execute_palette_action(act, window, cx);
                            }
                        });
                    });
                }),
                on_send_to_agent: Rc::new(move |idx, app| {
                    let _ = win_send.update(app, |_, window, app| {
                        entity_send.update(app, |this, cx| {
                            if let Some(act) = this.palette_ui.send_index_to_agent(idx) {
                                this.execute_palette_action(act, window, cx);
                            }
                        });
                    });
                }),
            },
        );

        // Capture Up/Down/Tab/Esc before the focused `Input` consumes them, while letting the
        // `Input` handle typing, backspace, IME composition, and Enter commits natively.
        div()
            .id("command-palette-capture")
            .absolute()
            .inset_0()
            .capture_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                if this.handle_palette_key_down(event, window, cx) {
                    cx.stop_propagation();
                }
            }))
            .child(overlay)
            .into_any_element()
    }
}
