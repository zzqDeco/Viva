//! `viva-render` — Route-C Hybrid Compositor, Real Video Frame Decoder, Multi-Track 48kHz Audio
//! Mixer & EBU R128 QA, Contact-Sheet / Determinism Verifier, VideoToolbox Hardware Exporter,
//! `review_output` QA, and Editable NLE Interchange (`FCPXML 1.11`, `Premiere Pro xmeml v5`,
//! `OpenTimelineIO`, `Jianying Pro`).

pub mod audio_mixer;
pub mod captions;
pub mod compositor;
pub mod contact_sheet;
pub mod interchange;
pub mod qa;
pub mod video_decoder;

pub use audio_mixer::{
    AudioMixResult, AudioQaMetrics, MIX_SAMPLE_RATE, SilenceInterval, decode_audio_to_48k_stereo,
    measure_audio_qa, mix_timeline_audio, mix_timeline_audio_window, render_timeline_audio_wav,
    render_timeline_audio_window_wav, write_wav_pcm16_stereo,
};
pub use captions::{
    CaptionAnimation, CaptionConfig, CaptionPosition, is_builtin_caption_src, is_caption_clip,
    is_caption_track, parse_caption_config, parse_css_color, render_adr095_caption,
    render_adr095_caption_with_duration,
};
pub use compositor::{CompositorOptions, RouteCCompositor, save_frame_png};
pub use contact_sheet::{
    ContactSheetReport, DeterminismMismatch, DeterminismReport, PlatformSafeZone, SafeZoneMargins,
    make_contact_sheet, make_contact_sheet_with_root, verify_component_determinism,
    verify_component_determinism_with_root,
};
pub use interchange::{
    AlphaExportMode, ExportConfiguredOutcome, ExportFormat, ExportFpsPreset, ExportJobConfig,
    ExportOutcome, ExportProgress, ExportResolutionPreset, ExportVideoCodec, export_audio_wav,
    export_premiere_xml, export_premiere_xml_with_root, export_sequence,
    export_sequence_configured, export_sequence_with_options, export_subtitles,
    export_transparent_mov, premultiply_rgba_in_place, render_premiere_xmeml,
};
pub use qa::{
    QaIssue, QaReport, TileDiffRegion, compare_frames_tile_diff, review_timeline_output,
    review_timeline_output_with_root,
};
pub use video_decoder::{
    DEFAULT_VIDEO_CACHE_CAPACITY, VideoCacheStats, VideoFrameDecoder, compute_video_source_time,
    integrate_speed_curve, is_video_file, resolve_media_path,
};
