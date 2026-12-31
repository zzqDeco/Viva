//! Command palette and shared searchable catalog (owned by `palette`).
//!
//! Exports:
//! - Pure headless catalog (`CatalogEntry`, `CatalogKind`, `CatalogTrigger`, `ProjectContext`,
//!   `search_commands`, `search_mentions`) shared with the chat composer's `@` and `/` popups.
//! - Pure state machine (`PaletteState`, `PaletteFilter`, `PaletteAction`).
//! - GPUI ⌘K overlay renderer (`render_command_palette_overlay`) and Lucide icon mapping.

pub mod catalog;
pub mod fuzzy;
pub mod icon;
pub mod state;
pub mod view;
pub mod workbench_ext;

pub use catalog::{
    AppActionId, CatalogEntry, CatalogIcon, CatalogKind, CatalogLocale, CatalogPayload,
    CatalogTrigger, PaletteFilter, ProjectAssetRef, ProjectClipRef, ProjectContext,
    ProjectMarkerRef, ProjectTranscriptRef, ScoredCatalogEntry, SlashCommandId, StaticCatalog,
    format_time_short, parse_time_query, search_commands, search_mentions,
};
pub use fuzzy::{FuzzyMatch, fuzzy_match, fuzzy_match_entry};
pub use icon::to_lucide_icon;
pub use state::{PaletteAction, PaletteState};
pub use view::{
    PaletteCallbacks, filter_label, kind_badge_label, render_command_palette_overlay,
    result_count_label,
};
