//! `viva-app` — Viva Native macOS Video Workbench powered by Rust + GPUI 0.3.0 + Apple CoreAI.

pub mod browser_view;
pub mod chat_composer;
pub mod inspector_view;
pub mod timeline_view;
pub mod transcript_view;
pub mod ui;
pub mod workbench;

pub use workbench::{LeftTab, SmokeTestReport, VivaWorkbench, run_smoke_test};

rust_i18n::i18n!("locales", fallback = "en");

use gpui::{
    App, Bounds, Focusable, KeyBinding, Menu, MenuItem, OsAction, SystemMenuType, WindowBounds,
    WindowOptions, actions, prelude::*, px, size,
};
use gpui_platform::application;
use rust_i18n::t;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

actions!(
    viva_app,
    [
        QuitApp,
        HideApp,
        HideOtherApps,
        ShowAllApps,
        OpenSettings,
        OpenAgentManager,
        SetThemeDark,
        SetThemeLight,
        SetThemeSystem,
        SetLocaleZhCn,
        SetLocaleEn,
        NewProjectInFolder,
        NewEmptyProject,
        OpenProjectFolder,
        SaveProjectAsFolder,
        ClearRecentProjects,
        OpenRecentProject0,
        OpenRecentProject1,
        OpenRecentProject2,
        OpenRecentProject3,
        OpenRecentProject4,
        OpenRecentProject5,
        ImportMedia,
        ExportMp4,
        ExportFcpxml,
        ExportOtio,
        ExportJianying,
        UndoEdit,
        RedoEdit,
        CutText,
        CopyText,
        PasteText,
        SelectAllText,
        SplitClip,
        DeleteClip,
        OpenCommandPalette,
        FocusEffectSearch,
        AutoCloseGaps,
        ReviewTimelineQa,
        AddMarker,
        NewPortraitSequence,
        NewLandscapeSequence,
        TogglePlay,
        ToggleSafeZones,
        ZoomInTimeline,
        ZoomOutTimeline,
        ToggleAssetsDrawer,
        ToggleDocumentsDrawer,
        ToggleCompositionsDrawer,
        ToggleTimelinePanel,
        ToggleRightDock,
        FocusInspectorTab,
        FocusAssistantTab,
        ToggleFullScreen,
        MinimizeWindow,
        ZoomWindow,
        OpenLogsFolder,
    ]
);

pub fn build_macos_menus() -> Vec<Menu> {
    build_macos_menus_with_appearance(Some(ui::theme::ThemeMode::Dark))
}

pub fn build_macos_menus_with_appearance(
    appearance_override: Option<ui::theme::ThemeMode>,
) -> Vec<Menu> {
    let active_locale = ui::i18n::current_locale();
    vec![
        Menu {
            name: t!("theme.menu.app").into_owned().into(),
            items: vec![
                MenuItem::action(t!("theme.menu.settings").into_owned(), OpenSettings),
                MenuItem::action(
                    t!("theme.menu.manage_agents").into_owned(),
                    OpenAgentManager,
                ),
                MenuItem::separator(),
                MenuItem::submenu(Menu {
                    name: t!("theme.menu.appearance").into_owned().into(),
                    items: vec![
                        MenuItem::action(
                            t!("theme.menu.theme_system").into_owned(),
                            SetThemeSystem,
                        )
                        .checked(appearance_override.is_none()),
                        MenuItem::action(t!("theme.menu.theme_dark").into_owned(), SetThemeDark)
                            .checked(appearance_override == Some(ui::theme::ThemeMode::Dark)),
                        MenuItem::action(t!("theme.menu.theme_light").into_owned(), SetThemeLight)
                            .checked(appearance_override == Some(ui::theme::ThemeMode::Light)),
                    ],
                    disabled: false,
                }),
                MenuItem::submenu(Menu {
                    name: t!("theme.menu.language").into_owned().into(),
                    items: vec![
                        MenuItem::action(t!("theme.menu.locale_zh_cn").into_owned(), SetLocaleZhCn)
                            .checked(active_locale == ui::i18n::AppLocale::ZhCn),
                        MenuItem::action(t!("theme.menu.locale_en").into_owned(), SetLocaleEn)
                            .checked(active_locale == ui::i18n::AppLocale::En),
                    ],
                    disabled: false,
                }),
                MenuItem::separator(),
                MenuItem::os_submenu(
                    t!("theme.menu.services").into_owned(),
                    SystemMenuType::Services,
                ),
                MenuItem::separator(),
                MenuItem::action(t!("theme.menu.hide_app").into_owned(), HideApp),
                MenuItem::action(t!("theme.menu.hide_others").into_owned(), HideOtherApps),
                MenuItem::action(t!("theme.menu.show_all").into_owned(), ShowAllApps),
                MenuItem::separator(),
                MenuItem::action(t!("theme.menu.quit").into_owned(), QuitApp),
            ],
            disabled: false,
        },
        Menu {
            name: t!("theme.menu.file").into_owned().into(),
            items: {
                let recent_paths: Vec<PathBuf> = ui::shell::ShellLayoutState::load_default()
                    .recent_projects
                    .into_iter()
                    .filter(|p| p.is_dir())
                    .take(6)
                    .collect();
                let mut recent_items: Vec<MenuItem> = Vec::new();
                for (idx, path) in recent_paths.iter().enumerate() {
                    let label = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| path.display().to_string());
                    match idx {
                        0 => recent_items.push(MenuItem::action(label, OpenRecentProject0)),
                        1 => recent_items.push(MenuItem::action(label, OpenRecentProject1)),
                        2 => recent_items.push(MenuItem::action(label, OpenRecentProject2)),
                        3 => recent_items.push(MenuItem::action(label, OpenRecentProject3)),
                        4 => recent_items.push(MenuItem::action(label, OpenRecentProject4)),
                        5 => recent_items.push(MenuItem::action(label, OpenRecentProject5)),
                        _ => {}
                    }
                }
                if recent_items.is_empty() {
                    recent_items.push(MenuItem::action(
                        t!("theme.menu.open_recent_empty").into_owned(),
                        ClearRecentProjects,
                    ));
                } else {
                    recent_items.push(MenuItem::separator());
                    recent_items.push(MenuItem::action(
                        t!("theme.menu.clear_recent").into_owned(),
                        ClearRecentProjects,
                    ));
                }

                vec![
                    MenuItem::action(
                        t!("theme.menu.new_project_folder").into_owned(),
                        NewProjectInFolder,
                    ),
                    MenuItem::action(
                        t!("theme.menu.clear_sequence").into_owned(),
                        NewEmptyProject,
                    ),
                    MenuItem::action(
                        t!("theme.menu.open_project_folder").into_owned(),
                        OpenProjectFolder,
                    ),
                    MenuItem::submenu(Menu {
                        name: t!("theme.menu.open_recent").into_owned().into(),
                        items: recent_items,
                        disabled: false,
                    }),
                    MenuItem::action(
                        t!("theme.menu.save_project_as").into_owned(),
                        SaveProjectAsFolder,
                    ),
                    MenuItem::separator(),
                    MenuItem::action(t!("theme.menu.import_media").into_owned(), ImportMedia),
                    MenuItem::separator(),
                    MenuItem::action(t!("theme.menu.export_mp4").into_owned(), ExportMp4),
                    MenuItem::action(t!("theme.menu.export_fcpxml").into_owned(), ExportFcpxml),
                    MenuItem::action(t!("theme.menu.export_otio").into_owned(), ExportOtio),
                    MenuItem::action(
                        t!("theme.menu.export_jianying").into_owned(),
                        ExportJianying,
                    ),
                ]
            },
            disabled: false,
        },
        Menu {
            name: t!("theme.menu.edit").into_owned().into(),
            items: vec![
                MenuItem::os_action(t!("theme.menu.undo").into_owned(), UndoEdit, OsAction::Undo),
                MenuItem::os_action(t!("theme.menu.redo").into_owned(), RedoEdit, OsAction::Redo),
                MenuItem::separator(),
                MenuItem::os_action(t!("theme.menu.cut").into_owned(), CutText, OsAction::Cut),
                MenuItem::os_action(t!("theme.menu.copy").into_owned(), CopyText, OsAction::Copy),
                MenuItem::os_action(
                    t!("theme.menu.paste").into_owned(),
                    PasteText,
                    OsAction::Paste,
                ),
                MenuItem::os_action(
                    t!("theme.menu.select_all").into_owned(),
                    SelectAllText,
                    OsAction::SelectAll,
                ),
                MenuItem::separator(),
                MenuItem::action(t!("theme.menu.split_clip").into_owned(), SplitClip),
                MenuItem::action(t!("theme.menu.delete_clip").into_owned(), DeleteClip),
                MenuItem::separator(),
                MenuItem::action(
                    t!("theme.menu.command_palette").into_owned(),
                    OpenCommandPalette,
                ),
                MenuItem::action(
                    t!("theme.menu.search_effects").into_owned(),
                    FocusEffectSearch,
                ),
            ],
            disabled: false,
        },
        Menu {
            name: t!("theme.menu.timeline").into_owned().into(),
            items: vec![
                MenuItem::action(t!("theme.menu.auto_close_gaps").into_owned(), AutoCloseGaps),
                MenuItem::action(t!("theme.menu.review_video").into_owned(), ReviewTimelineQa),
                MenuItem::action(t!("theme.menu.add_marker").into_owned(), AddMarker),
                MenuItem::separator(),
                MenuItem::action(
                    t!("theme.menu.new_portrait_sequence").into_owned(),
                    NewPortraitSequence,
                ),
                MenuItem::action(
                    t!("theme.menu.new_landscape_sequence").into_owned(),
                    NewLandscapeSequence,
                ),
            ],
            disabled: false,
        },
        Menu {
            name: t!("theme.menu.view").into_owned().into(),
            items: vec![
                MenuItem::action(t!("theme.menu.toggle_play").into_owned(), TogglePlay),
                MenuItem::action(
                    t!("theme.menu.toggle_safe_zones").into_owned(),
                    ToggleSafeZones,
                ),
                MenuItem::separator(),
                MenuItem::action(
                    t!("theme.menu.zoom_in_timeline").into_owned(),
                    ZoomInTimeline,
                ),
                MenuItem::action(
                    t!("theme.menu.zoom_out_timeline").into_owned(),
                    ZoomOutTimeline,
                ),
                MenuItem::separator(),
                MenuItem::action(
                    t!("theme.menu.assets_drawer").into_owned(),
                    ToggleAssetsDrawer,
                ),
                MenuItem::action(
                    t!("theme.menu.documents_drawer").into_owned(),
                    ToggleDocumentsDrawer,
                ),
                MenuItem::action(
                    t!("theme.menu.compositions_drawer").into_owned(),
                    ToggleCompositionsDrawer,
                ),
                MenuItem::action(
                    t!("theme.menu.bottom_timeline").into_owned(),
                    ToggleTimelinePanel,
                ),
                MenuItem::separator(),
                MenuItem::action(t!("theme.menu.right_panel").into_owned(), ToggleRightDock),
                MenuItem::action(
                    t!("theme.menu.inspector_overlay").into_owned(),
                    FocusInspectorTab,
                ),
                MenuItem::action(
                    t!("theme.menu.assistant_tab").into_owned(),
                    FocusAssistantTab,
                ),
                MenuItem::separator(),
                MenuItem::action(
                    t!("theme.menu.toggle_full_screen").into_owned(),
                    ToggleFullScreen,
                ),
                MenuItem::separator(),
                MenuItem::action(
                    t!("theme.menu.open_logs_folder").into_owned(),
                    OpenLogsFolder,
                ),
            ],
            disabled: false,
        },
        Menu {
            name: t!("theme.menu.window").into_owned().into(),
            items: vec![
                MenuItem::action(t!("theme.menu.minimize").into_owned(), MinimizeWindow),
                MenuItem::action(t!("theme.menu.zoom").into_owned(), ZoomWindow),
                MenuItem::separator(),
                MenuItem::action(
                    t!("theme.menu.toggle_full_screen").into_owned(),
                    ToggleFullScreen,
                ),
                MenuItem::separator(),
                MenuItem::action(
                    t!("theme.menu.open_logs_folder").into_owned(),
                    OpenLogsFolder,
                ),
            ],
            disabled: false,
        },
    ]
}

pub fn build_macos_keybindings() -> Vec<KeyBinding> {
    vec![
        KeyBinding::new("cmd-q", QuitApp, None),
        KeyBinding::new("cmd-h", HideApp, None),
        KeyBinding::new("cmd-alt-h", HideOtherApps, None),
        KeyBinding::new("ctrl-cmd-f", ToggleFullScreen, None),
        KeyBinding::new("cmd-,", OpenSettings, None),
        KeyBinding::new("cmd-shift-n", NewProjectInFolder, None),
        KeyBinding::new("cmd-n", NewEmptyProject, None),
        KeyBinding::new("cmd-o", OpenProjectFolder, None),
        KeyBinding::new("cmd-alt-s", SaveProjectAsFolder, None),
        KeyBinding::new("cmd-shift-i", ImportMedia, None),
        KeyBinding::new("cmd-e", ExportMp4, None),
        KeyBinding::new("cmd-l", ToggleRightDock, None),
        KeyBinding::new("cmd-i", FocusInspectorTab, None),
        KeyBinding::new("cmd-shift-l", FocusAssistantTab, None),
        KeyBinding::new("cmd-k", OpenCommandPalette, None),
        KeyBinding::new("cmd-z", UndoEdit, Some("!ChatComposer && !EffectSearch")),
        KeyBinding::new(
            "cmd-shift-z",
            RedoEdit,
            Some("!ChatComposer && !EffectSearch"),
        ),
        KeyBinding::new("cmd-y", RedoEdit, Some("!ChatComposer && !EffectSearch")),
        KeyBinding::new("cmd-b", SplitClip, Some("!ChatComposer && !EffectSearch")),
        KeyBinding::new(
            "cmd-backspace",
            DeleteClip,
            Some("!ChatComposer && !EffectSearch"),
        ),
        KeyBinding::new("cmd-p", TogglePlay, Some("!ChatComposer && !EffectSearch")),
        KeyBinding::new("cmd-m", AddMarker, Some("!ChatComposer && !EffectSearch")),
        KeyBinding::new(
            "cmd-=",
            ZoomInTimeline,
            Some("!ChatComposer && !EffectSearch"),
        ),
        KeyBinding::new(
            "cmd--",
            ZoomOutTimeline,
            Some("!ChatComposer && !EffectSearch"),
        ),
        KeyBinding::new("cmd-f", FocusEffectSearch, None),
        KeyBinding::new("cmd-shift-s", ToggleSafeZones, None),
        KeyBinding::new(
            "cmd-1",
            ToggleAssetsDrawer,
            Some("!ChatComposer && !EffectSearch"),
        ),
        KeyBinding::new(
            "cmd-2",
            ToggleDocumentsDrawer,
            Some("!ChatComposer && !EffectSearch"),
        ),
        KeyBinding::new(
            "cmd-3",
            ToggleCompositionsDrawer,
            Some("!ChatComposer && !EffectSearch"),
        ),
        KeyBinding::new(
            "cmd-4",
            ToggleTimelinePanel,
            Some("!ChatComposer && !EffectSearch"),
        ),
    ]
}

const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
// Initial desktop window dimensions for launching the main workbench.
pub(crate) const DEFAULT_WINDOW_WIDTH_PX: f32 = 1440.0;
pub(crate) const DEFAULT_WINDOW_HEIGHT_PX: f32 = 900.0;

struct ActiveMainWorkbench(gpui::WeakEntity<VivaWorkbench>);
impl gpui::Global for ActiveMainWorkbench {}

#[derive(Debug, PartialEq, Eq)]
enum CliAction {
    Version,
    SmokeTest,
    Help,
    Gallery,
    LaunchGui {
        project_dir: PathBuf,
        start_empty: bool,
    },
}

fn is_inside_macos_app_bundle(exe: &Path) -> bool {
    let comps: Vec<String> = exe
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    comps.windows(3).any(|w| {
        w[0].ends_with(".app")
            && w[1].eq_ignore_ascii_case("Contents")
            && w[2].eq_ignore_ascii_case("MacOS")
    })
}

fn resolve_default_project_dir_with(
    cwd: Option<&Path>,
    current_exe: Option<&Path>,
    home: Option<&Path>,
) -> PathBuf {
    let bundled = current_exe.is_some_and(is_inside_macos_app_bundle);
    let at_root = cwd.is_none_or(|p| p == Path::new("/"));
    if bundled || at_root {
        if let Some(h) = home {
            return h
                .join("Library")
                .join("Application Support")
                .join("Viva")
                .join("workspace");
        }
        return std::env::temp_dir().join("viva-workspace");
    }
    cwd.unwrap_or_else(|| Path::new(".")).join("viva-workspace")
}

fn default_project_dir() -> PathBuf {
    let layout = ui::shell::ShellLayoutState::load_default();
    if let Some(last) = layout.last_project_dir
        && last.is_dir()
        && !ui::shell::layout_store::is_scratch_or_demo_project_dir(&last)
    {
        return last;
    }
    let cwd = std::env::current_dir().ok();
    let exe = std::env::current_exe().ok();
    let home = std::env::var_os("HOME").map(PathBuf::from);
    resolve_default_project_dir_with(cwd.as_deref(), exe.as_deref(), home.as_deref())
}

fn parse_cli_args<I>(args: I) -> CliAction
where
    I: IntoIterator<Item = String>,
{
    let mut project_dir: Option<PathBuf> = None;
    let mut start_empty = false;
    for arg in args.into_iter().skip(1) {
        match arg.as_str() {
            "--version" | "-V" => return CliAction::Version,
            "--smoke-test" => return CliAction::SmokeTest,
            "--help" | "-h" => return CliAction::Help,
            "--empty" => start_empty = true,
            "gallery" if project_dir.is_none() => return CliAction::Gallery,
            other if !other.starts_with('-') && project_dir.is_none() => {
                project_dir = Some(PathBuf::from(other));
            }
            _ => {}
        }
    }
    let resolved = project_dir.unwrap_or_else(default_project_dir);
    CliAction::LaunchGui {
        project_dir: resolved,
        start_empty,
    }
}

fn print_help() {
    println!(
        "viva-app {APP_VERSION} — Viva Native macOS GPUI 0.3.0 Video Workbench\n\n\
         USAGE:\n\
         \tviva-app [OPTIONS] [PROJECT_DIR]\n\
         \tviva-app gallery\n\n\
         OPTIONS:\n\
         \t-V, --version      Print version and exit\n\
         \t    --empty        Launch with an empty timeline canvas for new-project onboarding\n\
         \t    --smoke-test   Run headless workspace/compositor/catalog/BGRA verification and print JSON\n\
         \t-h, --help         Print this help message"
    );
}

/// Main entry point invoked by `src/main.rs`.
pub fn run_main() -> ExitCode {
    ui::i18n::init_locale();
    match parse_cli_args(std::env::args()) {
        CliAction::Version => {
            println!("viva-app {APP_VERSION}");
            ExitCode::SUCCESS
        }
        CliAction::Help => {
            print_help();
            ExitCode::SUCCESS
        }
        CliAction::Gallery => {
            viva_acp::init_viva_telemetry(viva_acp::VivaLogMode::GuiApp);
            viva_acp::install_panic_crash_hook("viva-app");
            ui::gallery::run()
        }
        CliAction::SmokeTest => {
            viva_acp::init_viva_telemetry(viva_acp::VivaLogMode::GuiApp);
            viva_acp::install_panic_crash_hook("viva-app");
            match run_smoke_test() {
                Ok(report) => {
                    match serde_json::to_string_pretty(&report) {
                        Ok(json) => println!("{json}"),
                        Err(e) => {
                            eprintln!("Failed to serialize smoke-test JSON: {e}");
                            return ExitCode::FAILURE;
                        }
                    }
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("viva-app smoke-test failed: {err:#}");
                    ExitCode::FAILURE
                }
            }
        }
        CliAction::LaunchGui {
            project_dir,
            start_empty,
        } => {
            viva_acp::init_viva_telemetry(viva_acp::VivaLogMode::GuiApp);
            viva_acp::install_panic_crash_hook("viva-app");
            let saved_prefs = ui::shell::ShellLayoutState::load_default();
            if std::env::var_os("VIVA_LOCALE").is_none()
                && let Some(saved_locale) = saved_prefs.parsed_locale()
            {
                ui::i18n::set_locale(saved_locale);
            }
            let saved_theme_override = saved_prefs.parsed_theme_override();
            let saved_window_placement = saved_prefs.window_placement;
            application()
                .with_assets(gpui_kit_assets::AllAssets)
                .run(move |cx: &mut App| {
                    gpui_component::init(cx);
                    ui::theme::VivaTheme::init(cx);
                    if let Some(mode_override) = saved_theme_override {
                        ui::theme::VivaTheme::set_mode(mode_override, None, cx);
                    }
                    cx.on_action(|_: &QuitApp, cx| {
                        if let Some(wb) = cx
                            .try_global::<ActiveMainWorkbench>()
                            .and_then(|g| g.0.upgrade())
                        {
                            let mut flushed_with_win = false;
                            if let Some(win_handle) = cx.windows().into_iter().next() {
                                let _ = win_handle.update(cx, |_, window, cx| {
                                    wb.update(cx, |this, cx| {
                                        this.flush_all_persistent_state(Some(window), cx);
                                    });
                                    flushed_with_win = true;
                                });
                            }
                            if !flushed_with_win {
                                wb.update(cx, |this, cx| {
                                    this.flush_all_persistent_state(None, cx);
                                });
                            }
                        }
                        let _ = viva_apple_sys::audio_player_stop();
                        cx.quit();
                    });
                    cx.on_action(|_: &HideApp, cx| {
                        cx.hide();
                    });
                    cx.on_action(|_: &HideOtherApps, cx| {
                        cx.hide_other_apps();
                    });
                    cx.on_action(|_: &ShowAllApps, cx| {
                        cx.unhide_other_apps();
                    });
                    cx.bind_keys(build_macos_keybindings());
                    let active_override = cx
                        .try_global::<ui::theme::VivaTheme>()
                        .and_then(|t| t.appearance_override);
                    cx.set_menus(build_macos_menus_with_appearance(active_override));

                    let (display_id, window_bounds) = saved_window_placement
                        .map(|p| {
                            p.resolve_for_open(
                                DEFAULT_WINDOW_WIDTH_PX,
                                DEFAULT_WINDOW_HEIGHT_PX,
                                cx,
                            )
                        })
                        .unwrap_or_else(|| {
                            let bounds = Bounds::centered(
                                None,
                                size(px(DEFAULT_WINDOW_WIDTH_PX), px(DEFAULT_WINDOW_HEIGHT_PX)),
                                cx,
                            );
                            (None, WindowBounds::Windowed(bounds))
                        });
                    let proj = project_dir.clone();
                    cx.open_window(
                        WindowOptions {
                            display_id,
                            window_bounds: Some(window_bounds),
                            titlebar: Some(ui::theme::titlebar_options()),
                            window_background: ui::theme::window_background_appearance(),
                            focus: true,
                            ..Default::default()
                        },
                        move |window, cx| {
                            ui::theme::VivaTheme::sync_from_window(window, cx);
                            ui::theme::VivaTheme::observe_window_appearance(window, cx).detach();
                            let view = cx.new(|cx| {
                                VivaWorkbench::new_for_main_window(proj, start_empty, window, cx)
                            });
                            cx.set_global(ActiveMainWorkbench(view.downgrade()));
                            let fh = view.read(cx).focus_handle(cx);
                            let root = cx.new(|cx| gpui_component::Root::new(view, window, cx));
                            window.focus(&fh, cx);
                            root
                        },
                    )
                    .detach_and_log_err(cx);
                    cx.activate(true);
                });
            ExitCode::SUCCESS
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_version_and_smoke_test_flags() {
        assert_eq!(
            parse_cli_args(["viva-app".into(), "--version".into()]),
            CliAction::Version
        );
        assert_eq!(
            parse_cli_args(["viva-app".into(), "-V".into()]),
            CliAction::Version
        );
        assert_eq!(
            parse_cli_args(["viva-app".into(), "--smoke-test".into()]),
            CliAction::SmokeTest
        );
        assert_eq!(
            parse_cli_args(["viva-app".into(), "gallery".into()]),
            CliAction::Gallery
        );
        assert_eq!(
            parse_cli_args(["viva-app".into(), "/tmp/my-proj".into()]),
            CliAction::LaunchGui {
                project_dir: PathBuf::from("/tmp/my-proj"),
                start_empty: false,
            }
        );
        assert_eq!(
            parse_cli_args(["viva-app".into(), "--empty".into(), "/tmp/my-proj".into()]),
            CliAction::LaunchGui {
                project_dir: PathBuf::from("/tmp/my-proj"),
                start_empty: true,
            }
        );
        assert_eq!(
            parse_cli_args(["viva-app".into(), "/tmp/my-proj".into(), "--empty".into()]),
            CliAction::LaunchGui {
                project_dir: PathBuf::from("/tmp/my-proj"),
                start_empty: true,
            }
        );
    }

    #[test]
    fn default_project_dir_uses_application_support_for_app_bundle_and_root_cwd() {
        let home = Path::new("/Users/tester");
        let expected_app_support =
            PathBuf::from("/Users/tester/Library/Application Support/Viva/workspace");

        // LaunchServices .app bundle launch (cwd=/, exe inside Viva.app/Contents/MacOS)
        assert_eq!(
            resolve_default_project_dir_with(
                Some(Path::new("/")),
                Some(Path::new("/Applications/Viva.app/Contents/MacOS/viva-app")),
                Some(home),
            ),
            expected_app_support
        );

        // Bundled .app launched from any directory still avoids polluting repo/cwd
        assert_eq!(
            resolve_default_project_dir_with(
                Some(Path::new("/Users/tester/viva")),
                Some(Path::new(
                    "/Users/tester/viva/target/release/Viva.app/Contents/MacOS/viva-app"
                )),
                Some(home),
            ),
            expected_app_support
        );

        // Raw CLI launch at read-only root falls back safely to Application Support
        assert_eq!(
            resolve_default_project_dir_with(
                Some(Path::new("/")),
                Some(Path::new("/usr/local/bin/viva-app")),
                Some(home),
            ),
            expected_app_support
        );

        // Regular CLI launch inside a writable workspace keeps cwd/viva-workspace
        assert_eq!(
            resolve_default_project_dir_with(
                Some(Path::new("/Users/tester/work")),
                Some(Path::new("/Users/tester/viva/target/release/viva-app")),
                Some(home),
            ),
            PathBuf::from("/Users/tester/work/viva-workspace")
        );
    }
}
