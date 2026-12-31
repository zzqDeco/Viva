//! Showcase section for every reusable primitive in `crate::ui::components`.

use crate::ui::components::{
    Badge, Button, ButtonSize, ButtonVariant, ChangeCardView, Chip, ContextChip, EmptyState,
    ErrorState, Icon, IconButton, IconName, IconSize, Kbd, Modal, PanelHeader, Section,
    SegmentItem, SegmentedControl, TaskProgress, ToastCard, ToastKind, toast_error, toast_info,
    toast_success, toast_warning,
};
use crate::ui::gallery::GalleryView;
use crate::ui::gallery::tokens_section::gallery_card;
use crate::ui::theme::VivaTheme;
use gpui::{
    AnyElement, Context, FontWeight, IntoElement, ParentElement, SharedString, Styled, div,
};
use rust_i18n::t;

/// Interactive state held by `GalleryView` for live primitive demos.
#[derive(Debug, Clone)]
pub struct ComponentDemoState {
    pub segment_index: usize,
    pub section_open: bool,
    pub chip_selected: bool,
    pub context_chip_visible: bool,
    pub change_card_selected: bool,
    pub change_card_restored: bool,
}

impl Default for ComponentDemoState {
    fn default() -> Self {
        Self {
            segment_index: 0,
            section_open: true,
            chip_selected: true,
            context_chip_visible: true,
            change_card_selected: true,
            change_card_restored: false,
        }
    }
}

fn sub_label(theme: &VivaTheme, label: String) -> impl IntoElement {
    div()
        .text_size(theme.typography.caption)
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(theme.colors.text.tertiary)
        .child(SharedString::from(label))
}

fn col_header(theme: &VivaTheme, label: String) -> impl IntoElement {
    div()
        .text_size(theme.typography.caption)
        .font_weight(FontWeight::MEDIUM)
        .text_color(theme.colors.text.secondary)
        .child(SharedString::from(label))
}

/// Render the full showcase of `crate::ui::components` primitives across interaction states.
pub(crate) fn render_components_section(
    theme: &VivaTheme,
    demo: &ComponentDemoState,
    cx: &mut Context<GalleryView>,
) -> AnyElement {
    let body = div()
        .flex()
        .flex_col()
        .gap(theme.spacing.md)
        .child(build_components_top(theme, demo, cx))
        .child(build_components_bottom(theme, demo, cx));

    gallery_card(
        theme,
        t!("gallery.section.components").into_owned(),
        t!("gallery.section.components_desc").into_owned(),
        body,
    )
    .into_any_element()
}

/// Top half of the shared primitives showcase (used for unclipped multi-band snapshots).
pub(crate) fn render_components_top_section(
    theme: &VivaTheme,
    demo: &ComponentDemoState,
    cx: &mut Context<GalleryView>,
) -> AnyElement {
    gallery_card(
        theme,
        t!("gallery.section.components").into_owned(),
        t!("gallery.section.components_desc").into_owned(),
        build_components_top(theme, demo, cx),
    )
    .into_any_element()
}

/// Bottom half of the shared primitives showcase (used for unclipped multi-band snapshots).
pub(crate) fn render_components_bottom_section(
    theme: &VivaTheme,
    demo: &ComponentDemoState,
    cx: &mut Context<GalleryView>,
) -> AnyElement {
    gallery_card(
        theme,
        t!("gallery.section.components").into_owned(),
        t!("gallery.section.components_desc").into_owned(),
        build_components_bottom(theme, demo, cx),
    )
    .into_any_element()
}

fn build_components_top(
    theme: &VivaTheme,
    demo: &ComponentDemoState,
    cx: &mut Context<GalleryView>,
) -> AnyElement {
    let state_labels = [
        t!("gallery.section.state_default").into_owned(),
        t!("gallery.section.state_hover").into_owned(),
        t!("gallery.section.state_pressed").into_owned(),
        t!("gallery.section.state_focus").into_owned(),
        t!("gallery.section.state_disabled").into_owned(),
        t!("gallery.section.state_selected").into_owned(),
        t!("gallery.section.state_loading").into_owned(),
    ];

    let mut legend = div().flex().flex_wrap().gap(theme.spacing.xs);
    for state in state_labels {
        legend = legend.child(Badge::new(state).outline());
    }

    // 1. Button matrix: variants × states (default / selected / disabled / loading) + sm/md
    let variants = [
        (
            "primary",
            t!("gallery.section.variant_primary").into_owned(),
            ButtonVariant::Primary,
        ),
        (
            "secondary",
            t!("gallery.section.variant_secondary").into_owned(),
            ButtonVariant::Secondary,
        ),
        (
            "ghost",
            t!("gallery.section.variant_ghost").into_owned(),
            ButtonVariant::Ghost,
        ),
        (
            "danger",
            t!("gallery.section.variant_danger").into_owned(),
            ButtonVariant::Danger,
        ),
    ];

    let mut button_rows = div().flex().flex_col().gap(theme.spacing.sm);
    button_rows = button_rows.child(
        div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme.spacing.sm)
            .child(div().w(theme.spacing.xxl * 4.0))
            .child(div().w(theme.spacing.xxl * 4.0).child(col_header(
                theme,
                t!("gallery.section.state_default").into_owned(),
            )))
            .child(div().w(theme.spacing.xxl * 4.0).child(col_header(
                theme,
                t!("gallery.section.state_selected").into_owned(),
            )))
            .child(div().w(theme.spacing.xxl * 4.0).child(col_header(
                theme,
                t!("gallery.section.state_disabled").into_owned(),
            )))
            .child(div().w(theme.spacing.xxl * 4.0).child(col_header(
                theme,
                t!("gallery.section.state_loading").into_owned(),
            )))
            .child(col_header(
                theme,
                t!("gallery.section.size_sm").into_owned(),
            )),
    );

    let entity_for_ctx = cx.entity().clone();
    let entity_for_seg = cx.entity().clone();
    let entity_for_sec = cx.entity().clone();

    for (slug, label, variant) in variants {
        let row_label = label.clone();
        let label_default = label.clone();
        let label_sel = label.clone();
        let label_dis = label.clone();
        let label_load = label.clone();
        let label_sm = label;

        button_rows = button_rows.child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme.spacing.sm)
                .child(
                    div()
                        .w(theme.spacing.xxl * 4.0)
                        .text_size(theme.typography.label)
                        .text_color(theme.colors.text.secondary)
                        .child(SharedString::from(row_label)),
                )
                .child(
                    div().w(theme.spacing.xxl * 4.0).child(
                        Button::new(SharedString::from(format!("gal-btn-def-{slug}")))
                            .variant(variant)
                            .size(ButtonSize::Md)
                            .icon(IconName::Play)
                            .label(label_default),
                    ),
                )
                .child(
                    div().w(theme.spacing.xxl * 4.0).child(
                        Button::new(SharedString::from(format!("gal-btn-sel-{slug}")))
                            .variant(variant)
                            .size(ButtonSize::Md)
                            .selected(true)
                            .label(label_sel),
                    ),
                )
                .child(
                    div().w(theme.spacing.xxl * 4.0).child(
                        Button::new(SharedString::from(format!("gal-btn-dis-{slug}")))
                            .variant(variant)
                            .size(ButtonSize::Md)
                            .disabled(true)
                            .label(label_dis),
                    ),
                )
                .child(
                    div().w(theme.spacing.xxl * 4.0).child(
                        Button::new(SharedString::from(format!("gal-btn-load-{slug}")))
                            .variant(variant)
                            .size(ButtonSize::Md)
                            .loading(true)
                            .label(label_load),
                    ),
                )
                .child(
                    Button::new(SharedString::from(format!("gal-btn-sm-{slug}")))
                        .variant(variant)
                        .size(ButtonSize::Sm)
                        .label(label_sm),
                ),
        );
    }

    // 2. IconButton states
    let icon_buttons = div()
        .flex()
        .flex_wrap()
        .items_center()
        .gap(theme.spacing.sm)
        .child(
            IconButton::new("gal-ib-def", IconName::Play)
                .tooltip(t!("gallery.section.state_default").into_owned()),
        )
        .child(
            IconButton::new("gal-ib-sel", IconName::Pause)
                .selected(true)
                .tooltip(t!("gallery.section.state_selected").into_owned()),
        )
        .child(
            IconButton::new("gal-ib-dis", IconName::Settings)
                .disabled(true)
                .tooltip(t!("gallery.section.state_disabled").into_owned()),
        )
        .child(
            IconButton::new("gal-ib-load", IconName::RefreshCw)
                .loading(true)
                .tooltip(t!("gallery.section.state_loading").into_owned()),
        )
        .child(
            IconButton::new("gal-ib-sm", IconName::Search)
                .sm()
                .tooltip(t!("common.action.search").into_owned()),
        )
        .child(
            IconButton::new("gal-ib-rail", IconName::Folder)
                .rail()
                .selected(true)
                .tooltip(t!("gallery.section.demo_panel_title").into_owned()),
        );

    // 3. Badges, Chip, ContextChip
    let badges_row = div()
        .flex()
        .flex_wrap()
        .items_center()
        .gap(theme.spacing.xs)
        .child(Badge::new(t!("gallery.section.badge_neutral").into_owned()))
        .child(
            Badge::new(t!("gallery.section.badge_accent").into_owned())
                .accent()
                .dot(true),
        )
        .child(
            Badge::new(t!("gallery.section.badge_info").into_owned())
                .info()
                .icon(IconName::Info),
        )
        .child(
            Badge::new(t!("gallery.section.badge_success").into_owned())
                .success()
                .icon(IconName::Check),
        )
        .child(
            Badge::new(t!("gallery.section.badge_warning").into_owned())
                .warning()
                .icon(IconName::TriangleAlert),
        )
        .child(
            Badge::new(t!("gallery.section.badge_danger").into_owned())
                .danger()
                .icon(IconName::CircleAlert),
        )
        .child(Badge::new(t!("gallery.section.badge_outline").into_owned()).outline());

    let chip_selected = demo.chip_selected;
    let chips_row = div()
        .flex()
        .flex_wrap()
        .items_center()
        .gap(theme.spacing.sm)
        .child(
            Chip::new(
                "gal-chip-live",
                t!("gallery.section.demo_chip_filter").into_owned(),
            )
            .icon(IconName::Eye)
            .selected(chip_selected)
            .on_click(cx.listener(|this, _, _, cx| {
                this.demo.chip_selected = !this.demo.chip_selected;
                cx.notify();
            })),
        )
        .child(
            Chip::new(
                "gal-chip-disabled",
                t!("gallery.section.state_disabled").into_owned(),
            )
            .disabled(true),
        )
        .child(if demo.context_chip_visible {
            ContextChip::new(
                "gal-ctx-chip",
                IconName::PanelLeft,
                t!("gallery.section.demo_chip_context").into_owned(),
            )
            .on_remove(move |_, app| {
                entity_for_ctx.update(app, |this, cx| {
                    this.demo.context_chip_visible = false;
                    cx.notify();
                });
            })
            .into_any_element()
        } else {
            Button::new("gal-ctx-chip-restore")
                .sm()
                .ghost()
                .icon(IconName::Plus)
                .label(t!("gallery.section.demo_chip_restored").into_owned())
                .on_click(cx.listener(|this, _, _, cx| {
                    this.demo.context_chip_visible = true;
                    cx.notify();
                }))
                .into_any_element()
        });

    // 4. SegmentedControl
    let seg_row = div()
        .flex()
        .flex_wrap()
        .items_center()
        .gap(theme.spacing.md)
        .child(
            SegmentedControl::new(
                "gal-segmented",
                vec![
                    SegmentItem::new(t!("gallery.section.demo_timeline").into_owned())
                        .icon(IconName::PanelLeft),
                    SegmentItem::new(t!("gallery.section.demo_transcript").into_owned())
                        .icon(IconName::Info),
                ],
            )
            .selected(demo.segment_index)
            .on_change(move |idx, _, app| {
                entity_for_seg.update(app, |this, cx| {
                    this.demo.segment_index = idx;
                    cx.notify();
                });
            }),
        );

    // 5. PanelHeader & Section
    let panel_card = div()
        .flex()
        .flex_col()
        .rounded(theme.radii.md)
        .border_1()
        .border_color(theme.colors.border.subtle)
        .bg(theme.colors.bg.window)
        .overflow_hidden()
        .child(
            PanelHeader::new(t!("gallery.section.demo_panel_title").into_owned())
                .subtitle(t!("gallery.section.demo_panel_subtitle").into_owned())
                .icon(IconName::Settings)
                .action(
                    IconButton::new("gal-ph-action", IconName::Plus)
                        .sm()
                        .tooltip(t!("common.action.apply").into_owned()),
                ),
        )
        .child(
            Section::new(
                "gal-demo-section",
                t!("gallery.section.demo_section_title").into_owned(),
            )
            .icon(IconName::Palette)
            .meta(t!("gallery.section.demo_section_meta").into_owned())
            .open(demo.section_open)
            .on_toggle(move |open, _, app| {
                entity_for_sec.update(app, |this, cx| {
                    this.demo.section_open = open;
                    cx.notify();
                });
            })
            .child(
                div()
                    .text_size(theme.typography.label)
                    .text_color(theme.colors.text.secondary)
                    .child(SharedString::from(
                        t!("gallery.section.demo_section_body").into_owned(),
                    )),
            ),
        );

    // 6. Kbd & Icon sizes
    let kbd_and_icons = div()
        .flex()
        .flex_wrap()
        .items_center()
        .gap(theme.spacing.md)
        .child(Kbd::new("⌘K"))
        .child(Kbd::new("⇧⌘Z"))
        .child(Kbd::new("Esc"))
        .child(
            Icon::new(IconName::Palette)
                .size(IconSize::Sm)
                .color(theme.colors.text.primary),
        )
        .child(
            Icon::new(IconName::Palette)
                .size(IconSize::Md)
                .color(theme.colors.accent_text),
        )
        .child(
            Icon::new(IconName::Palette)
                .size(IconSize::Lg)
                .color(theme.colors.text.primary),
        );

    // Pair compact controls horizontally so the showcase stays dense and scannable.
    let compact_controls_row = div()
        .flex()
        .gap(theme.spacing.lg)
        .child(
            div()
                .flex_1()
                .flex()
                .flex_col()
                .gap(theme.spacing.xs)
                .child(sub_label(
                    theme,
                    t!("gallery.section.comp_icon_buttons").into_owned(),
                ))
                .child(icon_buttons),
        )
        .child(
            div()
                .flex_1()
                .flex()
                .flex_col()
                .gap(theme.spacing.xs)
                .child(sub_label(
                    theme,
                    t!("gallery.section.comp_segmented").into_owned(),
                ))
                .child(seg_row),
        )
        .child(
            div()
                .flex_1()
                .flex()
                .flex_col()
                .gap(theme.spacing.xs)
                .child(sub_label(
                    theme,
                    t!("gallery.section.comp_kbd_icons").into_owned(),
                ))
                .child(kbd_and_icons),
        );

    div()
        .flex()
        .flex_col()
        .gap(theme.spacing.sm)
        .child(legend)
        .child(sub_label(
            theme,
            t!("gallery.section.comp_buttons").into_owned(),
        ))
        .child(button_rows)
        .child(compact_controls_row)
        .child(sub_label(
            theme,
            t!("gallery.section.comp_badges_chips").into_owned(),
        ))
        .child(badges_row)
        .child(chips_row)
        .child(sub_label(
            theme,
            t!("gallery.section.comp_header_section").into_owned(),
        ))
        .child(panel_card)
        .into_any_element()
}

fn build_components_bottom(
    theme: &VivaTheme,
    demo: &ComponentDemoState,
    cx: &mut Context<GalleryView>,
) -> AnyElement {
    let entity_for_cc_sel = cx.entity().clone();
    let entity_for_cc_res = cx.entity().clone();

    // 7. TaskProgress (determinate + indeterminate)
    let progress_row = div()
        .flex()
        .gap(theme.spacing.md)
        .child(
            div().flex_1().child(
                TaskProgress::new(
                    "gal-prog-det",
                    t!("gallery.section.demo_progress_det").into_owned(),
                )
                .detail(t!("gallery.section.demo_progress_det_detail").into_owned())
                .progress(0.64)
                .on_cancel(|_, window, cx| {
                    toast_info(
                        t!("gallery.section.demo_toast_msg_error").into_owned(),
                        window,
                        cx,
                    );
                }),
            ),
        )
        .child(
            div().flex_1().child(
                TaskProgress::new(
                    "gal-prog-ind",
                    t!("gallery.section.demo_progress_ind").into_owned(),
                )
                .indeterminate()
                .on_cancel(|_, window, cx| {
                    toast_warning(
                        t!("gallery.section.demo_toast_msg_warning").into_owned(),
                        window,
                        cx,
                    );
                }),
            ),
        );

    // 8. EmptyState & ErrorState
    let states_row = div()
        .flex()
        .gap(theme.spacing.md)
        .child(
            div()
                .flex_1()
                .rounded(theme.radii.md)
                .border_1()
                .border_color(theme.colors.border.subtle)
                .bg(theme.colors.bg.window)
                .child(
                    EmptyState::new(t!("gallery.section.demo_empty_title").into_owned())
                        .icon(IconName::Inbox)
                        .description(t!("gallery.section.demo_empty_desc").into_owned())
                        .compact(true)
                        .action(
                            Button::new("gal-empty-cta")
                                .primary()
                                .sm()
                                .icon(IconName::Plus)
                                .label(t!("common.action.import").into_owned()),
                        ),
                ),
        )
        .child(
            div()
                .flex_1()
                .rounded(theme.radii.md)
                .border_1()
                .border_color(theme.colors.border.subtle)
                .bg(theme.colors.bg.window)
                .child(
                    ErrorState::new(
                        "gal-error-demo",
                        t!("gallery.section.demo_error_msg").into_owned(),
                    )
                    .title(t!("gallery.section.demo_error_title").into_owned())
                    .details(t!("gallery.section.demo_error_details").into_owned())
                    .compact(true)
                    .on_retry(|_, window, cx| {
                        toast_success(
                            t!("gallery.section.demo_toast_msg_success").into_owned(),
                            window,
                            cx,
                        );
                    }),
                ),
        );

    // 9. Inline Toast preview cards + interactive triggers
    let toast_previews = div()
        .flex()
        .gap(theme.spacing.sm)
        .child(ToastCard::new(
            ToastKind::Info,
            t!("gallery.section.demo_toast_msg_info").into_owned(),
        ))
        .child(ToastCard::new(
            ToastKind::Success,
            t!("gallery.section.demo_toast_msg_success").into_owned(),
        ))
        .child(ToastCard::new(
            ToastKind::Warning,
            t!("gallery.section.demo_toast_msg_warning").into_owned(),
        ))
        .child(ToastCard::new(
            ToastKind::Error,
            t!("gallery.section.demo_toast_msg_error").into_owned(),
        ));

    let toast_triggers = div()
        .flex()
        .flex_wrap()
        .gap(theme.spacing.sm)
        .child(
            Button::new("gal-toast-info")
                .secondary()
                .sm()
                .label(t!("gallery.section.demo_toast_info").into_owned())
                .on_click(|_, window, cx| {
                    toast_info(
                        t!("gallery.section.demo_toast_msg_info").into_owned(),
                        window,
                        cx,
                    );
                }),
        )
        .child(
            Button::new("gal-toast-success")
                .secondary()
                .sm()
                .label(t!("gallery.section.demo_toast_success").into_owned())
                .on_click(|_, window, cx| {
                    toast_success(
                        t!("gallery.section.demo_toast_msg_success").into_owned(),
                        window,
                        cx,
                    );
                }),
        )
        .child(
            Button::new("gal-toast-warning")
                .secondary()
                .sm()
                .label(t!("gallery.section.demo_toast_warning").into_owned())
                .on_click(|_, window, cx| {
                    toast_warning(
                        t!("gallery.section.demo_toast_msg_warning").into_owned(),
                        window,
                        cx,
                    );
                }),
        )
        .child(
            Button::new("gal-toast-error")
                .danger()
                .sm()
                .label(t!("gallery.section.demo_toast_error").into_owned())
                .on_click(|_, window, cx| {
                    toast_error(
                        t!("gallery.section.demo_toast_msg_error").into_owned(),
                        window,
                        cx,
                    );
                }),
        );

    let toast_section = div()
        .flex()
        .flex_col()
        .gap(theme.spacing.sm)
        .child(toast_previews)
        .child(toast_triggers);

    // 10. ChangeCardView (active highlighted + restored)
    let change_cards_row = div()
        .flex()
        .gap(theme.spacing.md)
        .child(
            div().flex_1().min_w_0().child(
                ChangeCardView::new(
                    "gal-change-card-active",
                    t!("gallery.section.demo_change_title_active").into_owned(),
                )
                .subtitle(t!("gallery.section.demo_change_sub_active").into_owned())
                .counts(2, 1, 3)
                .highlighted(demo.change_card_selected)
                .restored(demo.change_card_restored)
                .on_select(move |_, _, app| {
                    entity_for_cc_sel.update(app, |this, cx| {
                        this.demo.change_card_selected = !this.demo.change_card_selected;
                        cx.notify();
                    });
                })
                .on_restore(move |_, window, app| {
                    entity_for_cc_res.update(app, |this, cx| {
                        this.demo.change_card_restored = true;
                        cx.notify();
                    });
                    toast_info(
                        t!("gallery.section.demo_toast_msg_info").into_owned(),
                        window,
                        app,
                    );
                }),
            ),
        )
        .child(
            div().flex_1().min_w_0().child(
                ChangeCardView::new(
                    "gal-change-card-restored",
                    t!("gallery.section.demo_change_title_restored").into_owned(),
                )
                .subtitle(t!("gallery.section.demo_change_sub_restored").into_owned())
                .counts(1, 0, 1)
                .restored(true),
            ),
        );

    // 11. Modal (standard + danger inline preview cards)
    let modals_row = div()
        .flex()
        .gap(theme.spacing.md)
        .child(
            div().flex_1().min_w_0().child(
                Modal::new(
                    "gal-modal-standard",
                    t!("gallery.section.demo_modal_title").into_owned(),
                )
                .description(t!("gallery.section.demo_modal_desc").into_owned())
                .confirm_label(t!("gallery.section.demo_modal_confirm").into_owned())
                .inline(true)
                .on_confirm(|_, window, cx| {
                    toast_success(
                        t!("gallery.section.demo_toast_msg_success").into_owned(),
                        window,
                        cx,
                    );
                }),
            ),
        )
        .child(
            div().flex_1().min_w_0().child(
                Modal::new(
                    "gal-modal-danger",
                    t!("gallery.section.demo_modal_danger_title").into_owned(),
                )
                .description(t!("gallery.section.demo_modal_danger_desc").into_owned())
                .confirm_label(t!("gallery.section.demo_modal_danger_confirm").into_owned())
                .danger(true)
                .inline(true)
                .on_confirm(|_, window, cx| {
                    toast_warning(
                        t!("gallery.section.demo_toast_msg_warning").into_owned(),
                        window,
                        cx,
                    );
                }),
            ),
        );

    div()
        .flex()
        .flex_col()
        .gap(theme.spacing.sm)
        .child(sub_label(
            theme,
            t!("gallery.section.comp_progress").into_owned(),
        ))
        .child(progress_row)
        .child(sub_label(
            theme,
            t!("gallery.section.comp_states").into_owned(),
        ))
        .child(states_row)
        .child(sub_label(
            theme,
            t!("gallery.section.comp_toast").into_owned(),
        ))
        .child(toast_section)
        .child(sub_label(
            theme,
            t!("gallery.section.comp_change_cards").into_owned(),
        ))
        .child(change_cards_row)
        .child(sub_label(
            theme,
            t!("gallery.section.comp_modals").into_owned(),
        ))
        .child(modals_row)
        .into_any_element()
}
