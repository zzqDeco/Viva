//! `viva-app` — Viva Native macOS Video Workbench powered by Rust + GPUI 0.3.0 + Apple CoreAI.

mod workbench;

use gpui::{App, Bounds, WindowBounds, WindowOptions, prelude::*, px, size};
use gpui_platform::application;
use std::path::PathBuf;
use workbench::VivaWorkbench;

fn main() {
    let project_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join("demo-project")
        });

    application().run(move |cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1440.0), px(900.0)), cx);
        let proj = project_dir.clone();
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                focus: true,
                ..Default::default()
            },
            move |_, cx| cx.new(|cx| VivaWorkbench::new(proj, cx)),
        )
        .detach_and_log_err(cx);
        cx.activate(true);
    });
}
