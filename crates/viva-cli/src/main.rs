//! `viva` — Command-Line Interface & Embedded MCP Server for Viva macOS Video Workbench.

mod bench_and_bundle;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use viva_acp::{
    AcpStudioClient, VivaMcpDispatcher, discover_acp_agents, load_media_map, run_mcp_stdio_server,
};
use viva_apple_sys::{probe_media_file, query_coreai_hardware_status};
use viva_coreai::{CoreAiExecutionRequest, CoreAiRuntime, global_model_catalog};
use viva_effects::{CameraLogPreset, global_catalog};
use viva_render::contact_sheet::{PlatformSafeZone, make_contact_sheet_with_root};
use viva_render::{
    CompositorOptions, ExportFormat, RouteCCompositor, export_sequence, resolve_media_path,
    review_timeline_output_with_root, save_frame_png,
};
use viva_timeline::{
    ALL_SUPPORTED_FC_CODES, ClipKind, DiagnosticSeverity, ProjectWorkspace, TimelineDiagnostic,
    TimelineDocument, validate_raw_timeline_html,
};

#[derive(Parser)]
#[command(
    name = "viva",
    version = env!("CARGO_PKG_VERSION"),
    about = "Viva — Pure Rust + GPUI + Apple CoreAI Video Workbench"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Show Apple Silicon Metal, CoreAI, FoundationModels, MediaIntelligence, Vision, Speech & MetalFX status
    Doctor,
    /// Initialize or inspect a Viva Timeline-as-HTML v2 project folder
    Init {
        #[arg(default_value = ".")]
        project: PathBuf,
        #[arg(long, default_value = "Viva Studio Project")]
        title: String,
    },
    /// Run compiler-grade FC1xxx/FC2xxx lint & validation checks on a project directory or HTML timeline file
    Validate {
        /// Project directory or direct `.html` timeline file path (defaults to `.`)
        #[arg(value_name = "PATH")]
        target: Option<PathBuf>,
        /// Project directory or direct `.html` timeline file path (alternative `--project` flag)
        #[arg(long = "project", value_name = "PATH", conflicts_with = "target")]
        project: Option<PathBuf>,
    },
    /// Search or describe all 328 built-in AE-grade builtin.*@1 effects & transitions
    Effects {
        #[arg(default_value = "")]
        query: String,
        #[arg(long)]
        describe: Option<String>,
    },
    /// List or execute any of the 46 Apple native CoreAI models & runtime capabilities
    Models {
        #[arg(long)]
        run: Option<String>,
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        prompt: Option<String>,
    },
    /// Render a Route-C composited PNG frame and run automated review_output QA
    Review {
        #[arg(long, default_value = ".")]
        project: PathBuf,
        #[arg(long, default_value_t = 1.5)]
        time_sec: f64,
        #[arg(long)]
        preview_out: Option<PathBuf>,
    },
    /// Render a multi-frame timestamped contact sheet with platform safe-zone guides (douyin/xiaohongshu/tiktok/youtube/bilibili)
    ContactSheet {
        #[arg(long, default_value = ".")]
        project: PathBuf,
        #[arg(long, default_value = "bilibili")]
        platform: String,
        #[arg(long, default_value_t = 3)]
        cols: u32,
        #[arg(long, default_value_t = 3)]
        rows: u32,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Export or import an immutable Git PACK v2 project snapshot (.pack)
    Pack {
        #[arg(long, default_value = ".")]
        project: PathBuf,
        #[arg(long)]
        export: Option<PathBuf>,
        #[arg(long)]
        import: Option<PathBuf>,
        #[arg(long, default_value = "Viva Git PACK v2 checkpoint")]
        message: String,
    },
    /// Export the active timeline to mp4, mov, wav, png, srt, vtt, fcpxml, otio, xml (Premiere), or jianying
    Export {
        #[arg(long, default_value = ".")]
        project: PathBuf,
        #[arg(long)]
        format: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Discover installed ACP coding agents and optionally probe their ACP v1 handshake
    Acp {
        #[arg(long)]
        probe: bool,
    },
    /// Run Viva's embedded MCP stdio server (automatically attached to ACP sessions)
    Mcp {
        #[arg(long, default_value = ".")]
        project: PathBuf,
    },
    /// Run quantitative Apple Silicon hardware performance & REA parity benchmarks
    Bench {
        /// Assert measured metrics against perf-budgets.json and exit non-zero on regression
        #[arg(long)]
        check: bool,
        /// Path to performance budget JSON (defaults to embedded/workspace perf-budgets.json)
        #[arg(long)]
        budgets: Option<PathBuf>,
        /// Optional file path to write the full JSON benchmark + budget report
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Package a Hardened-Runtime signed macOS Viva.app bundle (containing viva-app + viva sidecar)
    Bundle {
        #[arg(long, default_value = "target/release/Viva.app")]
        output: PathBuf,
        #[arg(long, default_value = "-")]
        sign_identity: String,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let log_mode = if matches!(cli.command, Commands::Mcp { .. }) {
        viva_acp::VivaLogMode::McpServer
    } else {
        viva_acp::VivaLogMode::Cli
    };
    viva_acp::init_viva_telemetry(log_mode);
    viva_acp::install_panic_crash_hook("viva-cli");
    tracing::debug!(mode = ?log_mode, "viva-cli command started");
    match cli.command {
        Commands::Doctor => {
            let hw = query_coreai_hardware_status()?;
            let model_cat = global_model_catalog();
            let out = serde_json::json!({
                "version": env!("CARGO_PKG_VERSION"),
                "hardware": hw,
                "registered_builtin_effects": global_catalog().len(),
                "registered_camera_log_presets": CameraLogPreset::ALL.len(),
                "supported_fc_diagnostic_codes": ALL_SUPPORTED_FC_CODES.len(),
                "primary_native_operators": model_cat.primary_operators().len(),
                "registered_coreai_models": model_cat.len(),
                "registered_mcp_tools": VivaMcpDispatcher::list_tools().len(),
                "detected_acp_agents": discover_acp_agents(),
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Commands::Init { project, title } => {
            let ws = ProjectWorkspace::init_or_open(&project, &title)?;
            let doc = ws.load_active_timeline()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "project_root": ws.root,
                    "active_timeline": ws.active_timeline_path(),
                    "bundle_hash": doc.seal_bundle_hash(),
                    "tracks": doc.tracks.len(),
                    "duration_sec": doc.duration
                }))?
            );
        }
        Commands::Validate { target, project } => {
            let project = target.or(project).unwrap_or_else(|| PathBuf::from("."));
            run_validate(project)?;
        }
        Commands::Effects { query, describe } => {
            let cat = global_catalog();
            if let Some(id) = describe {
                let m = cat
                    .get(&id)
                    .ok_or_else(|| anyhow::anyhow!("Effect '{id}' not found"))?;
                println!("{}", serde_json::to_string_pretty(m)?);
            } else {
                let hits = cat.search(&query);
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "total_catalog": cat.len(),
                        "matched": hits.len(),
                        "items": hits.into_iter().take(50).collect::<Vec<_>>()
                    }))?
                );
            }
        }
        Commands::Models {
            run,
            input,
            output,
            prompt,
        } => {
            if let Some(model_id) = run {
                let res = CoreAiRuntime::execute(&CoreAiExecutionRequest {
                    model_id,
                    input_path: input,
                    output_path: output,
                    text_prompt: prompt,
                    language: Some("zh-CN".into()),
                    custom_coreai_bundle: None,
                })?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                let cat = global_model_catalog();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "primary_operator_count": cat.primary_operators().len(),
                        "primary_operators": cat.primary_operators(),
                        "legacy_compatible_count": cat.len(),
                    }))?
                );
            }
        }
        Commands::Review {
            project,
            time_sec,
            preview_out,
        } => {
            let ws = ProjectWorkspace::init_or_open(&project, "Viva")?;
            let doc = ws.load_active_timeline()?;
            let comp = RouteCCompositor::new();
            let png_path = preview_out.unwrap_or_else(|| ws.root.join("outputs/preview.png"));
            let frame = comp.render_frame(
                &doc,
                time_sec,
                &CompositorOptions {
                    width: 1280,
                    height: 720,
                    show_safe_zones: true,
                    project_root: Some(ws.root.clone()),
                },
            );
            save_frame_png(&frame, &png_path)?;
            let qa = review_timeline_output_with_root(&comp, &doc, 2.0, Some(&ws.root));
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "preview_png": png_path,
                    "qa": qa
                }))?
            );
        }
        Commands::ContactSheet {
            project,
            platform,
            cols,
            rows,
            out,
        } => {
            let ws = ProjectWorkspace::init_or_open(&project, "Viva")?;
            let doc = ws.load_active_timeline()?;
            let sz = PlatformSafeZone::parse(&platform)
                .ok_or_else(|| anyhow::anyhow!("Unknown safe-zone platform '{platform}'"))?;
            let out_png = out.unwrap_or_else(|| ws.root.join("outputs/contact-sheet.png"));
            let comp = RouteCCompositor::new();
            let report = make_contact_sheet_with_root(
                &comp,
                &doc,
                cols,
                rows,
                sz,
                &out_png,
                Some(&ws.root),
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Pack {
            project,
            export,
            import,
            message,
        } => {
            let ws = ProjectWorkspace::init_or_open(&project, "Viva")?;
            if let Some(out_pack) = export {
                let summary = ws.export_git_pack_file(&out_pack, &message)?;
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else if let Some(in_pack) = import {
                let bytes = std::fs::read(&in_pack)?;
                let report = ws.import_git_pack(&bytes)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                anyhow::bail!("Supply either --export <path.pack> or --import <path.pack>");
            }
        }
        Commands::Export {
            project,
            format,
            out,
        } => {
            let ws = ProjectWorkspace::init_or_open(&project, "Viva")?;
            let doc = ws.load_active_timeline()?;
            let fmt = ExportFormat::parse(&format)
                .ok_or_else(|| anyhow::anyhow!("Unknown format '{format}'"))?;
            let comp = RouteCCompositor::new();
            let outcome = export_sequence(&comp, &doc, fmt, &out, Some(&ws.root))?;
            println!("{}", serde_json::to_string_pretty(&outcome)?);
        }
        Commands::Acp { probe } => {
            let agents = discover_acp_agents();
            let mut rows = Vec::new();
            for a in agents {
                let handshake = if probe {
                    let c = AcpStudioClient::new(a.clone(), None);
                    c.probe_handshake().await.ok()
                } else {
                    None
                };
                rows.push(serde_json::json!({
                    "agent": a,
                    "acp_handshake": handshake
                }));
            }
            println!("{}", serde_json::to_string_pretty(&rows)?);
        }
        Commands::Mcp { project } => {
            run_mcp_stdio_server(&project)?;
        }
        Commands::Bench {
            check,
            budgets,
            output,
        } => {
            let outcome = bench_and_bundle::run_benchmark_command(
                check,
                budgets.as_deref(),
                output.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&outcome.report)?);
            if let Some(summary) = outcome.stderr_summary {
                eprintln!("{summary}");
            }
            if check
                && let Some(eval) = outcome.evaluation
                && !eval.passed
            {
                let regressed = eval
                    .failures
                    .iter()
                    .map(|f| {
                        let op = match f.kind {
                            bench_and_bundle::BudgetLimitKind::Max => "<=",
                            bench_and_bundle::BudgetLimitKind::Min => ">=",
                        };
                        format!(
                            "{} (actual {:.2}, required {} {:.2})",
                            f.metric, f.actual, op, f.limit
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                anyhow::bail!(
                    "Performance budget check failed ({}/{} metrics regressed): {}",
                    eval.failures.len(),
                    eval.checks.len(),
                    regressed
                );
            }
        }
        Commands::Bundle {
            output,
            sign_identity,
        } => {
            let report = bench_and_bundle::build_macos_app_bundle(&output, &sign_identity)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}

fn non_empty_path(path: &Path) -> PathBuf {
    if path.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        path.to_path_buf()
    }
}

fn infer_workspace_root(html_path: &Path) -> PathBuf {
    let abs = if html_path.is_absolute() {
        html_path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(html_path)
    } else {
        html_path.to_path_buf()
    };
    let mut normalized = PathBuf::new();
    for comp in abs.components() {
        if comp != Component::CurDir {
            normalized.push(comp.as_os_str());
        }
    }
    let parent = normalized.parent().unwrap_or_else(|| Path::new("."));
    if parent.file_name().is_some_and(|n| n == "timelines")
        && let Some(grandparent) = parent.parent()
        && grandparent.file_name().is_some_and(|n| n == "source")
        && let Some(root) = grandparent.parent()
    {
        return non_empty_path(root);
    }
    if parent.file_name().is_some_and(|n| n == "source")
        && let Some(root) = parent.parent()
    {
        return non_empty_path(root);
    }
    non_empty_path(parent)
}

fn collect_asset_durations(workspace_root: &Path, doc: &TimelineDocument) -> HashMap<String, f64> {
    let mut asset_durations = HashMap::new();
    let media_map = load_media_map(workspace_root);
    for asset in media_map.assets.values() {
        if asset.duration_sec.is_finite() && asset.duration_sec > 0.0 {
            asset_durations.insert(asset.media_path.clone(), asset.duration_sec);
            asset_durations.insert(format!("asset:{}", asset.asset_id), asset.duration_sec);
            if let Some(stripped) = asset.media_path.strip_prefix("@project/") {
                asset_durations.insert(stripped.to_string(), asset.duration_sec);
            }
        }
    }

    for track in &doc.tracks {
        for clip in &track.clips {
            let src = match &clip.kind {
                ClipKind::Video { src, .. } | ClipKind::Audio { src, .. } => src,
                _ => continue,
            };
            if asset_durations.contains_key(src)
                || src
                    .strip_prefix("@project/")
                    .is_some_and(|stripped| asset_durations.contains_key(stripped))
            {
                continue;
            }
            let disk_path = resolve_media_path(src, Some(workspace_root))
                .filter(|p| p.is_file())
                .or_else(|| {
                    if !src.starts_with("@project/")
                        && !src.starts_with("@external/")
                        && !Path::new(src).is_absolute()
                    {
                        let in_source = workspace_root.join("source").join(src);
                        if in_source.is_file() {
                            return Some(in_source);
                        }
                    }
                    None
                });
            if let Some(disk) = disk_path
                && let Ok(info) = probe_media_file(&disk)
                && info.duration_sec.is_finite()
                && info.duration_sec > 0.0
            {
                asset_durations.insert(src.clone(), info.duration_sec);
                if let Some(stripped) = src.strip_prefix("@project/") {
                    asset_durations
                        .entry(stripped.to_string())
                        .or_insert(info.duration_sec);
                }
            }
        }
    }

    asset_durations
}

fn dedup_diagnostics(diags: &mut Vec<TimelineDiagnostic>) {
    let mut seen = HashSet::new();
    diags.retain(|d| seen.insert((d.code.clone(), d.target_id.clone(), d.message.clone())));
}

fn run_validate(project: PathBuf) -> Result<()> {
    let (raw_html, workspace_root) = if project.is_file()
        || project
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("html"))
    {
        let raw_html = std::fs::read_to_string(&project)?;
        let workspace_root = infer_workspace_root(&project);
        (raw_html, workspace_root)
    } else {
        let ws = if project.join("source/flova.html").is_file() {
            ProjectWorkspace { root: project }
        } else {
            match ProjectWorkspace::init_or_open(&project, "Viva") {
                Ok(ws) => ws,
                Err(err) if err.to_string().contains("FC1008") => {
                    ProjectWorkspace { root: project }
                }
                Err(err) => return Err(err),
            }
        };
        let html_path = ws.active_timeline_path();
        let raw_html = std::fs::read_to_string(&html_path)?;
        (raw_html, ws.root)
    };

    let mut diags = validate_raw_timeline_html(&raw_html);
    match TimelineDocument::from_html(&raw_html) {
        Ok(doc) => {
            let asset_durations = collect_asset_durations(&workspace_root, &doc);
            let cat = global_catalog();
            diags.extend(doc.validate_in_workspace_with_media_durations(
                &workspace_root,
                &asset_durations,
                |id| cat.contains(id),
            ));
            dedup_diagnostics(&mut diags);
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "bundle_hash": doc.seal_bundle_hash(),
                    "diagnostics": diags
                }))?
            );
        }
        Err(err) if err.to_string().contains("FC1008") => {
            diags.push(TimelineDiagnostic {
                code: "FC1008".into(),
                severity: DiagnosticSeverity::Error,
                message: err.to_string(),
                target_id: None,
            });
            dedup_diagnostics(&mut diags);
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "bundle_hash": "",
                    "diagnostics": diags
                }))?
            );
        }
        Err(err) => return Err(err),
    }
    Ok(())
}
