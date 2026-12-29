//! `viva-app` — Viva Native macOS Video Workbench powered by Rust + GPUI 0.3.0 + Apple CoreAI.

mod chat_composer;
mod inspector_view;
mod timeline_view;
mod workbench;

use gpui::{App, Bounds, Focusable, WindowBounds, WindowOptions, prelude::*, px, size};
use gpui_platform::application;
use std::path::PathBuf;
use std::process::ExitCode;
use workbench::{VivaWorkbench, run_smoke_test};

const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, PartialEq, Eq)]
enum CliAction {
    Version,
    SmokeTest,
    Help,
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
         \tviva-app [OPTIONS] [PROJECT_DIR]\n\n\
         OPTIONS:\n\
         \t-V, --version      Print version and exit\n\
         \t    --smoke-test   Run headless workspace/compositor/catalog/BGRA verification and print JSON\n\
         \t-h, --help         Print this help message"
    );
}

fn main() -> ExitCode {
    match parse_cli_args(std::env::args()) {
        CliAction::Version => {
            println!("viva-app {APP_VERSION}");
            ExitCode::SUCCESS
        }
        CliAction::Help => {
            print_help();
            ExitCode::SUCCESS
        }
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
            application().run(move |cx: &mut App| {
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
            parse_cli_args(["viva-app".into(), "/tmp/my-proj".into()]),
            CliAction::LaunchGui {
                project_dir: PathBuf::from("/tmp/my-proj"),
            }
        );
    }
}
