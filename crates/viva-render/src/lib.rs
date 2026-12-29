//! `viva-render` — Route-C Hybrid Compositor, VideoToolbox Hardware Exporter, `review_output` QA,
//! and Editable NLE Interchange (`FCPXML 1.11`, `OpenTimelineIO`, `Jianying Pro`).

pub mod compositor;
pub mod interchange;
pub mod qa;

pub use compositor::{CompositorOptions, RouteCCompositor, save_frame_png};
pub use interchange::{ExportFormat, ExportOutcome, export_sequence};
pub use qa::{QaIssue, QaReport, TileDiffRegion, compare_frames_tile_diff, review_timeline_output};
