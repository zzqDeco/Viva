//! Mapping from headless [`CatalogIcon`] keys to bundled Lucide icons (`gpui_kit_assets::IconName`).

use super::catalog::CatalogIcon;
use gpui_kit_assets::IconName;

/// Maps a semantic [`CatalogIcon`] to its Lucide [`IconName`].
pub const fn to_lucide_icon(icon: CatalogIcon) -> IconName {
    match icon {
        CatalogIcon::Command => IconName::Command,
        CatalogIcon::Play => IconName::Play,
        CatalogIcon::Undo => IconName::Undo2,
        CatalogIcon::Redo => IconName::Redo2,
        CatalogIcon::Scissors => IconName::Scissors,
        CatalogIcon::Trash => IconName::Trash,
        CatalogIcon::Grid => IconName::Grid3x3,
        CatalogIcon::Download => IconName::Download,
        CatalogIcon::Upload => IconName::Upload,
        CatalogIcon::Flag => IconName::Flag,
        CatalogIcon::ZoomIn => IconName::ZoomIn,
        CatalogIcon::ZoomOut => IconName::ZoomOut,
        CatalogIcon::Search => IconName::Search,
        CatalogIcon::Sparkles => IconName::Sparkles,
        CatalogIcon::Wand => IconName::WandSparkles,
        CatalogIcon::Sliders => IconName::SlidersHorizontal,
        CatalogIcon::Palette => IconName::Palette,
        CatalogIcon::Film => IconName::Film,
        CatalogIcon::FileVideo => IconName::FileVideoCamera,
        CatalogIcon::FileAudio => IconName::FileMusic,
        CatalogIcon::FileText => IconName::FileText,
        CatalogIcon::Image => IconName::Image,
        CatalogIcon::Type => IconName::Type,
        CatalogIcon::Clock => IconName::Clock,
        CatalogIcon::Cpu => IconName::Cpu,
        CatalogIcon::Mic => IconName::Mic,
        CatalogIcon::AudioLines => IconName::AudioLines,
        CatalogIcon::ScanText => IconName::ScanText,
        CatalogIcon::UserRound => IconName::UserRound,
        CatalogIcon::Layers => IconName::Layers,
        CatalogIcon::ArrowLeftRight => IconName::ArrowLeftRight,
        CatalogIcon::MessageSquare => IconName::MessageSquare,
        CatalogIcon::Terminal => IconName::Terminal,
        CatalogIcon::Power => IconName::Power,
    }
}
