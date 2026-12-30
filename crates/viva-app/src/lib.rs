//! `viva-app` — Viva Native macOS Video Workbench powered by Rust + GPUI 0.3.0 + Apple CoreAI.

mod browser_view;
mod chat_composer;
mod inspector_view;
mod timeline_view;
mod transcript_view;
pub mod ui;
mod workbench;

rust_i18n::i18n!("locales", fallback = "en");

use gpui::{
    App, Bounds, Focusable, KeyBinding, Menu, MenuItem, OsAction, SystemMenuType, WindowBounds,
    WindowOptions, actions, prelude::*, px, size,
};
use gpui_platform::application;
use std::path::PathBuf;
use std::process::ExitCode;
use workbench::{VivaWorkbench, run_smoke_test};

actions!(
    viva_app,
    [
        QuitApp,
        UndoEdit,
        RedoEdit,
        TogglePlay,
        SplitClip,
        DeleteClip,
        ToggleSafeZones,
        ExportMp4,
        ImportMedia,
        AddMarker,
        ZoomInTimeline,
        ZoomOutTimeline,
        FocusEffectSearch,
        OpenCommandPalette,
    ]
);

pub fn build_macos_menus() -> Vec<Menu> {
    vec![
        Menu {
            name: "Viva".into(),
            items: vec![
                MenuItem::os_submenu("服务", SystemMenuType::Services),
                MenuItem::separator(),
                MenuItem::action("退出 Viva", QuitApp),
            ],
            disabled: false,
        },
        Menu {
            name: "文件".into(),
            items: vec![
                MenuItem::action("导入本地素材...", ImportMedia),
                MenuItem::separator(),
                MenuItem::action("导出 MP4 (硬件加速)", ExportMp4),
            ],
            disabled: false,
        },
        Menu {
            name: "编辑".into(),
            items: vec![
                MenuItem::os_action("撤销", UndoEdit, OsAction::Undo),
                MenuItem::os_action("重做", RedoEdit, OsAction::Redo),
                MenuItem::separator(),
                MenuItem::action("分割选中片段", SplitClip),
                MenuItem::action("波纹删除选中片段", DeleteClip),
                MenuItem::separator(),
                MenuItem::action("在播放头添加标记", AddMarker),
                MenuItem::action("搜索特效库", FocusEffectSearch),
            ],
            disabled: false,
        },
        Menu {
            name: "视图".into(),
            items: vec![
                MenuItem::action("播放 / 暂停", TogglePlay),
                MenuItem::separator(),
                MenuItem::action("切换安全区参考线", ToggleSafeZones),
                MenuItem::separator(),
                MenuItem::action("放大时间线", ZoomInTimeline),
                MenuItem::action("缩小时间线", ZoomOutTimeline),
            ],
            disabled: false,
        },
    ]
}

pub fn build_macos_keybindings() -> Vec<KeyBinding> {
    vec![
        KeyBinding::new("cmd-q", QuitApp, None),
        KeyBinding::new("cmd-k", OpenCommandPalette, None),
        KeyBinding::new("cmd-z", UndoEdit, Some("!ChatComposer && !EffectSearch")),
        KeyBinding::new(
            "cmd-shift-z",
            RedoEdit,
            Some("!ChatComposer && !EffectSearch"),
        ),
        KeyBinding::new("cmd-y", RedoEdit, Some("!ChatComposer && !EffectSearch")),
        KeyBinding::new("cmd-i", ImportMedia, None),
        KeyBinding::new("cmd-e", ExportMp4, None),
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
    ]
}

const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, PartialEq, Eq)]
enum CliAction {
    Version,
    SmokeTest,
    Help,
    Gallery,
    LaunchGui { project_dir: PathBuf },
}

fn parse_cli_args<I>(args: I) -> CliAction
where
    I: IntoIterator<Item = String>,
{
    let mut project_dir: Option<PathBuf> = None;
    for arg in args.into_iter().skip(1) {
        match arg.as_str() {
            "--version" | "-V" => return CliAction::Version,
            "--smoke-test" => return CliAction::SmokeTest,
            "--help" | "-h" => return CliAction::Help,
            "gallery" if project_dir.is_none() => return CliAction::Gallery,
            other if !other.starts_with('-') && project_dir.is_none() => {
                project_dir = Some(PathBuf::from(other));
            }
            _ => {}
        }
    }
    let resolved = project_dir.unwrap_or_else(|| {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join("demo-project")
    });
    CliAction::LaunchGui {
        project_dir: resolved,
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
         \t    --smoke-test   Run headless workspace/compositor/catalog/BGRA verification and print JSON\n\
         \t-h, --help         Print this help message"
    );
}

/// Main entry point invoked by `src/main.rs`.
pub fn run_main() -> ExitCode {
    match parse_cli_args(std::env::args()) {
        CliAction::Version => {
            println!("viva-app {APP_VERSION}");
            ExitCode::SUCCESS
        }
        CliAction::Help => {
            print_help();
            ExitCode::SUCCESS
        }
        CliAction::Gallery => ui::gallery::run(),
        CliAction::SmokeTest => match run_smoke_test() {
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
        },
        CliAction::LaunchGui { project_dir } => {
            application()
                .with_assets(gpui_kit_assets::Assets)
                .run(move |cx: &mut App| {
                    gpui_component::init(cx);
                    ui::theme::VivaTheme::init(cx);
                    cx.on_action(|_: &QuitApp, cx| {
                        let _ = viva_apple_sys::audio_player_stop();
                        cx.quit();
                    });
                    cx.bind_keys(build_macos_keybindings());
                    cx.set_menus(build_macos_menus());

                    let bounds = Bounds::centered(None, size(px(1440.0), px(900.0)), cx);
                    let proj = project_dir.clone();
                    cx.open_window(
                        WindowOptions {
                            window_bounds: Some(WindowBounds::Windowed(bounds)),
                            focus: true,
                            ..Default::default()
                        },
                        move |window, cx| {
                            let view = cx.new(|cx| VivaWorkbench::new(proj, cx));
                            let fh = view.read(cx).focus_handle(cx);
                            window.focus(&fh, cx);
                            view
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
            }
        );
    }
}
