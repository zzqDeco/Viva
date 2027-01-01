//! `VivaWorkbench` integration for the global ⌘K Command Palette overlay.

use super::catalog::{AppActionId, CatalogLocale, ProjectContext, SlashCommandId};
use super::state::PaletteAction;
use super::view::{PaletteCallbacks, render_command_palette_overlay};
use crate::ui::i18n::{AppLocale, current_locale};
use crate::ui::shell::RightDockTab;
use crate::ui::theme::{ThemeMode, VivaTheme};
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

/// Maps editorial slash commands to their offline CoreAI fallback operator IDs.
const fn editorial_slash_fallback_operator(cmd: SlashCommandId) -> Option<&'static str> {
    match cmd {
        SlashCommandId::RemovePauses => Some("vad"),
        SlashCommandId::AddCaptions => Some("transcribe"),
        SlashCommandId::CleanAudio => Some("audio_clean"),
        SlashCommandId::DetectBeats => Some("beats"),
        SlashCommandId::OcrText => Some("ocr"),
        SlashCommandId::CutoutSubject => Some("matte"),
        SlashCommandId::UpscaleClip => Some("upscale"),
        SlashCommandId::SeparateSpeakers => Some("diarization"),
        SlashCommandId::DraftVoiceover => Some("scratch_tts"),
        _ => None,
    }
}

impl VivaWorkbench {
    /// Builds the live [`ProjectContext`] snapshot from the current timeline doc and media library.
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

    /// Capture-phase handler for navigation, filter cycling, and escape inside the overlay.
    /// Returns `true` only for keys that should be intercepted before the focused `Input` sees them.
    fn handle_palette_capture_key_down(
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
        false
    }

    /// Bubble-phase keyboard gate called from `VivaWorkbench`'s root `on_key_down` before
    /// `handle_stage_key_down`.
    ///
    /// When the palette is open and backed by the native `gpui-component` `Input`, this returns
    /// `true` without stopping propagation so printable keys (`Space`, `s`, `m`, `-`, `=`, `+`,
    /// etc.) still flow to macOS `NSTextInputClient` / IME while never firing timeline stage
    /// shortcuts.
    pub(crate) fn handle_palette_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.palette_ui.is_open {
            return false;
        }
        if self.handle_palette_capture_key_down(event, window, cx) {
            return true;
        }
        // When the native Input is active, keep propagation intact for IME/character delivery
        // while returning `true` to prevent timeline stage shortcuts from firing underneath.
        if self.palette_ui.search_input.is_some() {
            return true;
        }

        let ks = &event.keystroke;
        let key = ks.key.as_str();
        let mods = &ks.modifiers;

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
        if mods.platform || mods.control || mods.alt {
            // Block Cmd+Z / Cmd+Shift+Z / Cmd+Y stage fallbacks while the palette is open.
            return true;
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
        // Swallow remaining non-shortcut keys so stage handlers never trigger underneath.
        true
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
            PaletteAction::ApplyLutPreset(preset) => {
                if self.selected_clip_id.is_none() {
                    self.status_banner = t!("drawers.effects.no_clip_selected").into_owned();
                    cx.notify();
                } else {
                    self.set_selected_lut_preset(&preset, cx);
                }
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
            PaletteAction::SelectAsset(asset_id) => {
                self.open_drawer(LeftTab::Assets);
                self.append_existing_asset_to_timeline(&asset_id, cx);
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
                self.focus_right_dock_tab(RightDockTab::Assistant, cx);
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
            AppActionId::OpenAgentManager => {
                self.open_agent_manager_modal(window, cx);
            }
            AppActionId::SetThemeDark => {
                VivaTheme::set_mode(Some(ThemeMode::Dark), Some(window), cx);
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            AppActionId::SetThemeLight => {
                VivaTheme::set_mode(Some(ThemeMode::Light), Some(window), cx);
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            AppActionId::SetThemeSystem => {
                VivaTheme::set_mode(None, Some(window), cx);
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            AppActionId::SetLocaleZhCn => {
                crate::ui::i18n::set_locale(AppLocale::ZhCn);
                cx.set_menus(crate::build_macos_menus());
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            AppActionId::SetLocaleEn => {
                crate::ui::i18n::set_locale(AppLocale::En);
                cx.set_menus(crate::build_macos_menus());
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            AppActionId::NewProjectInFolder => {
                self.trigger_new_project_in_folder(cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::OpenProjectFolder => {
                self.trigger_open_project_folder(cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::UndoEdit => {
                self.undo_revision(cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::RedoEdit => {
                self.redo_revision(cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::TogglePlay => {
                self.toggle_playback(cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::SplitClip => {
                self.split_selected_at_playhead(cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::DeleteClip => {
                self.delete_selected_clip(cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::AutoCloseGaps => {
                self.doc.apply_main_track_magnet();
                self.commit_doc(&t!("shell.status.magnet_done"));
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            AppActionId::ReviewTimelineQa => {
                self.run_timeline_qa(cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::ToggleRightDock => {
                self.toggle_right_dock(cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::FocusInspectorTab => {
                self.toggle_inspector_overlay(cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::FocusAssistantTab => {
                self.focus_right_dock_tab(RightDockTab::Assistant, cx);
                self.ensure_composer_state(crate::ui::chat::ComposerVariant::Compact, window, cx);
                if let Some(ref state) = self.chat_ui.composer_state {
                    let fh = state.read(cx).focus_handle(cx);
                    window.focus(&fh, cx);
                }
            }
            AppActionId::ToggleSafeZones => {
                self.show_safe_zones = !self.show_safe_zones;
                self.refresh_preview();
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            AppActionId::ExportMp4 => {
                self.run_export(ExportFormat::Mp4, "viva-master.mp4", cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::ImportMedia => {
                self.trigger_local_media_import(cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::AddMarker => {
                self.add_marker_at_playhead(cx);
                window.focus(&self.focus_handle, cx);
            }
            AppActionId::ZoomInTimeline => {
                self.timeline_px_per_sec = (self.timeline_px_per_sec
                    + PALETTE_ZOOM_STEP_PX_PER_SEC)
                    .min(PALETTE_ZOOM_MAX_PX_PER_SEC);
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            AppActionId::ZoomOutTimeline => {
                self.timeline_px_per_sec = (self.timeline_px_per_sec
                    - PALETTE_ZOOM_STEP_PX_PER_SEC)
                    .max(PALETTE_ZOOM_MIN_PX_PER_SEC);
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            AppActionId::FocusEffectSearch => {
                if self.selected_clip_id.is_some()
                    && !self.is_project_empty()
                    && self.drawers_ui.active_center_surface
                        == crate::ui::drawers::CenterSurface::Composition
                {
                    self.shell.canvas.hud_popover =
                        Some(crate::ui::shell::HudPopover::EffectPicker);
                    if let Some(ref input) = self.drawers_ui.compact_effect_input {
                        let fh = input.read(cx).focus_handle(cx);
                        window.focus(&fh, cx);
                    } else {
                        self.pending_focus_effects_search = true;
                    }
                    cx.notify();
                } else {
                    self.open_command_palette(window, cx);
                    let project = self.palette_project_context();
                    self.palette_ui
                        .set_filter(super::catalog::PaletteFilter::Effects, &project);
                    cx.notify();
                }
            }
            AppActionId::ToggleFullScreen => {
                window.toggle_fullscreen();
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            AppActionId::ZoomWindow => {
                window.zoom_window();
                window.focus(&self.focus_handle, cx);
                cx.notify();
            }
            AppActionId::QuitApp => {
                let _ = viva_apple_sys::audio_player_stop();
                cx.quit();
            }
        }
    }

    fn slash_prompt_template(&self, cmd: SlashCommandId) -> String {
        let entry_id = format!("slash:{}", cmd.as_str());
        self.palette_ui
            .catalog()
            .entries()
            .iter()
            .find(|e| e.id == entry_id)
            .and_then(|e| e.prompt_template.clone())
            .unwrap_or_else(|| format!("/{}", cmd.as_str()))
    }

    fn run_palette_slash_command(
        &mut self,
        cmd: SlashCommandId,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(fallback_operator) = editorial_slash_fallback_operator(cmd) {
            if !self.acp_agents.is_empty() {
                let prompt = self.slash_prompt_template(cmd);
                if !self.acp_busy {
                    let full_prompt = if let Some(ref clip_id) = self.selected_clip_id {
                        format!("[Context: @clip:{clip_id}]\n{prompt}")
                    } else {
                        prompt.clone()
                    };
                    let display_prompt = format!("/{} · {prompt}", cmd.as_str());
                    self.dispatch_tracked_acp_prompt(full_prompt, display_prompt, cx);
                    window.focus(&self.focus_handle, cx);
                } else {
                    self.insert_text_into_chat_and_focus(&prompt, window, cx);
                }
            } else {
                self.run_coreai_demo(fallback_operator.to_string(), cx);
                window.focus(&self.focus_handle, cx);
            }
            return;
        }

        match cmd {
            SlashCommandId::Export => {
                self.run_export(ExportFormat::Mp4, "viva-master.mp4", cx);
                window.focus(&self.focus_handle, cx);
            }
            SlashCommandId::SplitAtPlayhead => {
                self.split_selected_at_playhead(cx);
                window.focus(&self.focus_handle, cx);
            }
            SlashCommandId::AddMarker => {
                self.add_marker_at_playhead(cx);
                window.focus(&self.focus_handle, cx);
            }
            SlashCommandId::ImportMedia => {
                self.trigger_local_media_import(cx);
                window.focus(&self.focus_handle, cx);
            }
            SlashCommandId::Undo => {
                self.undo_revision(cx);
                window.focus(&self.focus_handle, cx);
            }
            SlashCommandId::Redo => {
                self.redo_revision(cx);
                window.focus(&self.focus_handle, cx);
            }
            SlashCommandId::AutoColor => {
                self.apply_effect_to_selected("builtin.auto-color@1", cx);
                window.focus(&self.focus_handle, cx);
            }
            SlashCommandId::SummarizeTimeline => {
                let prompt = self.slash_prompt_template(cmd);
                self.focus_right_dock_tab(RightDockTab::Assistant, cx);
                self.insert_text_into_chat_and_focus(&prompt, window, cx);
            }
            // All editorial slash commands are handled via `editorial_slash_fallback_operator`.
            SlashCommandId::RemovePauses
            | SlashCommandId::AddCaptions
            | SlashCommandId::CleanAudio
            | SlashCommandId::DetectBeats
            | SlashCommandId::OcrText
            | SlashCommandId::CutoutSubject
            | SlashCommandId::UpscaleClip
            | SlashCommandId::SeparateSpeakers
            | SlashCommandId::DraftVoiceover => {}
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

        // Capture Up/Down/PageUp/PageDown/Tab/Esc before the focused `Input` consumes them,
        // while letting the `Input` handle typing, backspace, IME composition, and Enter commits.
        div()
            .id("command-palette-capture")
            .absolute()
            .inset_0()
            .capture_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                if this.handle_palette_capture_key_down(event, window, cx) {
                    cx.stop_propagation();
                }
            }))
            .child(overlay)
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn editorial_slash_commands_map_to_expected_fallback_operators() {
        assert_eq!(
            editorial_slash_fallback_operator(SlashCommandId::RemovePauses),
            Some("vad")
        );
        assert_eq!(
            editorial_slash_fallback_operator(SlashCommandId::AddCaptions),
            Some("transcribe")
        );
        assert_eq!(
            editorial_slash_fallback_operator(SlashCommandId::CleanAudio),
            Some("audio_clean")
        );
        assert_eq!(
            editorial_slash_fallback_operator(SlashCommandId::DetectBeats),
            Some("beats")
        );
        assert_eq!(
            editorial_slash_fallback_operator(SlashCommandId::OcrText),
            Some("ocr")
        );
        assert_eq!(
            editorial_slash_fallback_operator(SlashCommandId::CutoutSubject),
            Some("matte")
        );
        assert_eq!(
            editorial_slash_fallback_operator(SlashCommandId::UpscaleClip),
            Some("upscale")
        );
        assert_eq!(
            editorial_slash_fallback_operator(SlashCommandId::SeparateSpeakers),
            Some("diarization")
        );
        assert_eq!(
            editorial_slash_fallback_operator(SlashCommandId::DraftVoiceover),
            Some("scratch_tts")
        );
        assert_eq!(
            editorial_slash_fallback_operator(SlashCommandId::Export),
            None
        );
        assert_eq!(
            editorial_slash_fallback_operator(SlashCommandId::AutoColor),
            None
        );
        assert_eq!(
            editorial_slash_fallback_operator(SlashCommandId::SummarizeTimeline),
            None
        );
    }
}
