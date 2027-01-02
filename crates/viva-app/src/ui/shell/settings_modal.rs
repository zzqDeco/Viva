//! Native macOS `Settings… (⌘,)` modal for Viva preferences:
//! - Appearance (`Follow System` / `Dark` / `Light`)
//! - Interface Language (`简体中文` / `English`)
//! - Media Import auto-transcription toggle
//! - Quick links to Manage AI Assistants and Open Logs Folder

use gpui::{
    AnyElement, Context, FontWeight, IntoElement, ParentElement, SharedString, Styled, Window, div,
};
use rust_i18n::t;

use crate::ui::components::{
    Button, ButtonSize, ButtonVariant, IconName, Modal, SegmentItem, SegmentedControl,
};
use crate::ui::i18n::{AppLocale, current_locale, set_locale};
use crate::ui::theme::{ActiveVivaTheme, ThemeMode, VivaTheme};
use crate::workbench::VivaWorkbench;

/// Width multiplier against `theme.spacing.xxl` (`24 * 22 = 528px`).
const SETTINGS_MODAL_MAX_WIDTH_UNITS: f32 = 22.0;

fn appearance_segment_index(appearance_override: Option<ThemeMode>) -> usize {
    match appearance_override {
        None => 0,
        Some(ThemeMode::Dark) => 1,
        Some(ThemeMode::Light) => 2,
    }
}

fn appearance_from_segment_index(idx: usize) -> Option<ThemeMode> {
    match idx {
        1 => Some(ThemeMode::Dark),
        2 => Some(ThemeMode::Light),
        _ => None,
    }
}

fn locale_segment_index(locale: AppLocale) -> usize {
    match locale {
        AppLocale::ZhCn => 0,
        AppLocale::En => 1,
    }
}

fn locale_from_segment_index(idx: usize) -> AppLocale {
    match idx {
        1 => AppLocale::En,
        _ => AppLocale::ZhCn,
    }
}

fn theme_preference_key(mode: Option<ThemeMode>) -> &'static str {
    match mode {
        None => "system",
        Some(ThemeMode::Dark) => "dark",
        Some(ThemeMode::Light) => "light",
    }
}

impl VivaWorkbench {
    /// Opens the native `Settings… (⌘,)` modal and closes any competing overlays.
    pub fn open_settings_modal(&mut self, cx: &mut Context<Self>) {
        self.palette_ui.close();
        self.export_ui.close();
        self.chat_ui.agent_manager_open = false;
        self.shell.settings_open = true;
        cx.notify();
    }

    /// Closes the native `Settings…` modal.
    pub fn close_settings_modal(&mut self, cx: &mut Context<Self>) {
        if self.shell.settings_open {
            self.shell.settings_open = false;
            cx.notify();
        }
    }

    /// Applies and persists an explicit appearance preference (`None` = Follow System),
    /// keeping the macOS `Viva -> Appearance` menu checkmarks synchronized.
    pub fn apply_appearance_preference(
        &mut self,
        mode: Option<ThemeMode>,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        VivaTheme::set_mode(mode, window, cx);
        self.shell.layout.preferred_theme = Some(theme_preference_key(mode).to_string());
        self.shell.save_layout();
        cx.set_menus(crate::build_macos_menus_with_appearance(mode));
        cx.notify();
    }

    /// Applies and persists the active UI language (`zh-CN` / `en`), refreshing macOS menus
    /// and re-rendering all localized labels immediately.
    pub fn apply_locale_preference(&mut self, locale: AppLocale, cx: &mut Context<Self>) {
        set_locale(locale);
        self.shell.layout.preferred_locale = Some(locale.code().to_string());
        self.shell.save_layout();
        let active_override = cx.viva_theme().appearance_override;
        cx.set_menus(crate::build_macos_menus_with_appearance(active_override));
        cx.notify();
    }

    /// Updates and persists whether newly imported audio/video clips auto-transcribe in the background.
    pub fn set_auto_ingest_preference(&mut self, enabled: bool, cx: &mut Context<Self>) {
        self.timeline_ui.auto_ingest_enabled = enabled;
        self.shell.layout.auto_ingest_enabled = enabled;
        self.shell.save_layout();
        if !enabled {
            self.timeline_ui.auto_ingest_queue.clear();
            self.status_banner = t!("timeline.transcript.auto_ingest_disabled").into_owned();
        } else {
            self.status_banner = t!("timeline.transcript.auto_ingest_enabled").into_owned();
        }
        cx.notify();
    }

    /// Renders the centered `Settings…` modal overlay when `self.shell.settings_open == true`.
    pub(crate) fn render_settings_modal_overlay(
        &self,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if !self.shell.settings_open {
            return None;
        }
        let theme = cx.viva_theme().clone();
        let active_appearance = theme.appearance_override;
        let active_locale = current_locale();
        let auto_ingest = self.timeline_ui.auto_ingest_enabled;

        let weak_close_confirm = cx.entity().downgrade();
        let weak_close_cancel = cx.entity().downgrade();
        let weak_theme = cx.entity().downgrade();
        let weak_locale = cx.entity().downgrade();
        let weak_ingest = cx.entity().downgrade();
        let weak_agents = cx.entity().downgrade();
        let weak_logs = cx.entity().downgrade();

        let appearance_items = vec![
            SegmentItem::new(t!("theme.menu.theme_system").into_owned()),
            SegmentItem::new(t!("theme.menu.theme_dark").into_owned()),
            SegmentItem::new(t!("theme.menu.theme_light").into_owned()),
        ];
        let appearance_control = SegmentedControl::new("settings-appearance-seg", appearance_items)
            .selected(appearance_segment_index(active_appearance))
            .accessibility_label(t!("shell.settings.appearance_label").into_owned())
            .on_change(move |idx, window, cx| {
                let target = appearance_from_segment_index(idx);
                let _ = weak_theme.update(cx, |this, cx| {
                    this.apply_appearance_preference(target, Some(window), cx);
                });
            });

        let language_items = vec![
            SegmentItem::new(t!("theme.menu.locale_zh_cn").into_owned()),
            SegmentItem::new(t!("theme.menu.locale_en").into_owned()),
        ];
        let language_control = SegmentedControl::new("settings-language-seg", language_items)
            .selected(locale_segment_index(active_locale))
            .accessibility_label(t!("shell.settings.language_label").into_owned())
            .on_change(move |idx, _, cx| {
                let target = locale_from_segment_index(idx);
                let _ = weak_locale.update(cx, |this, cx| {
                    this.apply_locale_preference(target, cx);
                });
            });

        let ingest_items = vec![
            SegmentItem::new(t!("common.label.on").into_owned()),
            SegmentItem::new(t!("common.label.off").into_owned()),
        ];
        let ingest_control = SegmentedControl::new("settings-auto-ingest-seg", ingest_items)
            .selected(if auto_ingest { 0 } else { 1 })
            .accessibility_label(t!("shell.settings.import_label").into_owned())
            .on_change(move |idx, _, cx| {
                let enabled = idx == 0;
                let _ = weak_ingest.update(cx, |this, cx| {
                    this.set_auto_ingest_preference(enabled, cx);
                });
            });

        let body = div()
            .w_full()
            .flex()
            .flex_col()
            .gap(theme.spacing.md)
            .child(setting_row(
                t!("shell.settings.appearance_label").into_owned(),
                t!("shell.settings.appearance_hint").into_owned(),
                appearance_control.into_any_element(),
                &theme,
            ))
            .child(setting_row(
                t!("shell.settings.language_label").into_owned(),
                t!("shell.settings.language_hint").into_owned(),
                language_control.into_any_element(),
                &theme,
            ))
            .child(setting_row(
                t!("shell.settings.import_label").into_owned(),
                t!("shell.settings.auto_transcribe_hint").into_owned(),
                ingest_control.into_any_element(),
                &theme,
            ))
            .child(
                div()
                    .w_full()
                    .p(theme.spacing.md)
                    .rounded(theme.radii.md)
                    .bg(theme.colors.bg.panel)
                    .border_1()
                    .border_color(theme.colors.border.subtle)
                    .flex()
                    .flex_col()
                    .gap(theme.spacing.sm)
                    .child(
                        div()
                            .text_size(theme.typography.label)
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.colors.text.primary)
                            .child(SharedString::from(
                                t!("shell.settings.tools_label").into_owned(),
                            )),
                    )
                    .child(
                        div()
                            .w_full()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(theme.spacing.sm)
                            .child(
                                Button::new("settings-manage-agents")
                                    .variant(ButtonVariant::Secondary)
                                    .size(ButtonSize::Sm)
                                    .icon(IconName::Bot)
                                    .label(t!("theme.menu.manage_agents").into_owned())
                                    .on_click(move |_, window, cx| {
                                        let _ = weak_agents.update(cx, |this, cx| {
                                            this.close_settings_modal(cx);
                                            this.open_agent_manager_modal(window, cx);
                                        });
                                    }),
                            )
                            .child(
                                Button::new("settings-open-logs")
                                    .variant(ButtonVariant::Secondary)
                                    .size(ButtonSize::Sm)
                                    .icon(IconName::FolderOpen)
                                    .label(t!("theme.menu.open_logs_folder").into_owned())
                                    .on_click(move |_, _, cx| {
                                        let _ = weak_logs.update(cx, |this, cx| {
                                            this.open_logs_folder_in_finder(cx);
                                        });
                                    }),
                            ),
                    ),
            );

        let modal = Modal::new(
            "viva-settings-modal",
            t!("shell.settings.title").into_owned(),
        )
        .description(t!("shell.settings.description").into_owned())
        .icon(IconName::Settings)
        .max_w(theme.spacing.xxl * SETTINGS_MODAL_MAX_WIDTH_UNITS)
        .confirm_label(t!("common.action.done").into_owned())
        .cancel_label(t!("common.action.close").into_owned())
        .on_confirm(move |_, _, cx| {
            let _ = weak_close_confirm.update(cx, |this, cx| {
                this.close_settings_modal(cx);
            });
        })
        .on_cancel(move |_, cx| {
            let _ = weak_close_cancel.update(cx, |this, cx| {
                this.close_settings_modal(cx);
            });
        })
        .child(body);

        Some(modal.into_any_element())
    }
}

fn setting_row(
    title: String,
    hint: String,
    control: AnyElement,
    theme: &VivaTheme,
) -> impl IntoElement {
    div()
        .w_full()
        .p(theme.spacing.md)
        .rounded(theme.radii.md)
        .bg(theme.colors.bg.panel)
        .border_1()
        .border_color(theme.colors.border.subtle)
        .flex()
        .flex_col()
        .gap(theme.spacing.sm)
        .child(
            div()
                .flex()
                .flex_col()
                .gap(theme.spacing.xs)
                .child(
                    div()
                        .text_size(theme.typography.label)
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(theme.colors.text.primary)
                        .child(SharedString::from(title)),
                )
                .child(
                    div()
                        .text_size(theme.typography.caption)
                        .text_color(theme.colors.text.secondary)
                        .child(SharedString::from(hint)),
                ),
        )
        .child(control)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_segment_indices_roundtrip() {
        for (idx, mode) in [
            (0, None),
            (1, Some(ThemeMode::Dark)),
            (2, Some(ThemeMode::Light)),
        ] {
            assert_eq!(appearance_segment_index(mode), idx);
            assert_eq!(appearance_from_segment_index(idx), mode);
        }
        assert_eq!(locale_segment_index(AppLocale::ZhCn), 0);
        assert_eq!(locale_segment_index(AppLocale::En), 1);
        assert_eq!(locale_from_segment_index(0), AppLocale::ZhCn);
        assert_eq!(locale_from_segment_index(1), AppLocale::En);
    }
}
