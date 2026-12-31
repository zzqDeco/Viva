//! Shared UI primitive library for Viva (styled strictly via `ui::theme` tokens).

use gpui::{App, ClickEvent, Window};
use std::rc::Rc;

pub(crate) type ClickHandler = Rc<dyn Fn(&ClickEvent, &mut Window, &mut App)>;
pub(crate) type VoidHandler = Rc<dyn Fn(&mut Window, &mut App)>;
pub(crate) type ToggleHandler = Rc<dyn Fn(bool, &mut Window, &mut App)>;
pub(crate) type IndexHandler = Rc<dyn Fn(usize, &mut Window, &mut App)>;

pub mod badge;
pub mod button;
pub mod change_card;
pub mod icon;
pub mod kbd;
pub mod modal;
pub mod panel_header;
pub mod section;
pub mod segmented_control;
pub mod states;
pub mod task_progress;
pub mod toast;

pub use badge::{Badge, BadgeVariant, Chip, ContextChip};
pub use button::{Button, ButtonSize, ButtonVariant, IconButton};
pub use change_card::ChangeCardView;
pub use icon::{Icon, IconName, IconNamed, IconSize};
pub use kbd::Kbd;
pub use modal::Modal;
pub use panel_header::PanelHeader;
pub use section::Section;
pub use segmented_control::{
    SegmentItem, SegmentedControl, next_enabled_segment_index, wrap_segment_index,
};
pub use states::{EmptyState, ErrorState};
pub use task_progress::{TaskProgress, TaskProgressMode};
pub use toast::{
    ToastCard, ToastKind, build_toast, dismiss_toast, push_toast, push_toast_titled,
    push_toast_with_action, toast_error, toast_info, toast_success, toast_warning,
};
