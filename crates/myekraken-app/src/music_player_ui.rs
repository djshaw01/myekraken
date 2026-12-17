use eframe::egui::{
    self, Align, Color32, CornerRadius, Layout, Pos2, Rect, Response, Sense, Stroke, Ui, Vec2,
};
use myekraken_audio::{PlaylistPlaybackStatus, PlaylistPlayerState};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MusicPlayerAction {
    OpenPlaylist,
    TogglePlayPause,
    SkipBackward,
    SkipForward,
    ToggleShuffle,
}

#[derive(Clone, Copy)]
enum TransportIcon {
    SkipBackward,
    Play,
    Pause,
    SkipForward,
    Shuffle,
}

/// Renders the floating M3U Music Player overlay styled to match MyeKraken's translucent
/// dark glass panels (`inspector_panel` / `diagnostics_hud`).
pub fn draw_music_player_panel(
    ctx: &egui::Context,
    rect: Rect,
    state: &PlaylistPlayerState,
) -> Option<MusicPlayerAction> {
    let mut action = None;
    let width: f32 = 320.0;
    let margin: f32 = 16.0;
    let bottom_clearance: f32 = 54.0;

    egui::Area::new(egui::Id::new("music_player_panel"))
        .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(margin, -bottom_clearance))
        .show(ctx, |ui| {
            egui::Frame::window(ui.style())
                .fill(Color32::from_rgba_unmultiplied(20, 22, 30, 232))
                .stroke(Stroke::new(
                    1.0,
                    Color32::from_rgba_unmultiplied(255, 255, 255, 30),
                ))
                .corner_radius(CornerRadius::same(12))
                .inner_margin(egui::Margin::same(12))
                .show(ui, |ui| {
                    ui.set_width((width - 24.0).min((rect.width() - margin * 2.0 - 24.0).max(220.0)));

                    // Header: Title + Open M3U
                    ui.horizontal(|ui| {
                        ui.strong("Music Player");
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .button("Open M3U")
                                .on_hover_text("Load an .m3u or .m3u8 playlist (MP3, OGG, FLAC, M4A)")
                                .clicked()
                            {
                                action = Some(MusicPlayerAction::OpenPlaylist);
                            }
                        });
                    });

                    ui.add_space(4.0);

                    // Current track title & counter
                    let track_label = state
                        .current_track()
                        .map(|t| t.display_name.as_str())
                        .unwrap_or("No playlist loaded");
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(track_label)
                                .size(13.5)
                                .color(Color32::from_gray(235)),
                        )
                        .truncate(),
                    );

                    ui.horizontal(|ui| {
                        let counter = if state.is_empty() {
                            "Track 0 / 0".to_string()
                        } else {
                            format!("Track {} / {}", state.current_pos + 1, state.tracks.len())
                        };
                        ui.small(egui::RichText::new(counter).weak());

                        if let Some(pl_name) = &state.playlist_name {
                            ui.small(egui::RichText::new(format!("• {pl_name}")).weak());
                        }
                    });

                    ui.add_space(8.0);

                    // Transport Controls
                    ui.vertical_centered(|ui| {
                        let btn_size = Vec2::new(40.0, 32.0);
                        let spacing: f32 = 8.0;
                        let total_w = btn_size.x * 4.0 + spacing * 3.0;
                        ui.allocate_ui_with_layout(
                            Vec2::new(total_w, btn_size.y),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                ui.spacing_mut().item_spacing.x = spacing;
                                let has_tracks = !state.is_empty();

                                ui.add_enabled_ui(has_tracks, |ui| {
                                    if transport_button(
                                        ui,
                                        TransportIcon::SkipBackward,
                                        btn_size,
                                        false,
                                        "Skip Backward",
                                    )
                                    .clicked()
                                    {
                                        action = Some(MusicPlayerAction::SkipBackward);
                                    }

                                    let is_playing =
                                        state.status == PlaylistPlaybackStatus::Playing;
                                    let play_icon = if is_playing {
                                        TransportIcon::Pause
                                    } else {
                                        TransportIcon::Play
                                    };
                                    let play_tip = if is_playing { "Pause" } else { "Play" };
                                    if transport_button(
                                        ui,
                                        play_icon,
                                        btn_size,
                                        is_playing,
                                        play_tip,
                                    )
                                    .clicked()
                                    {
                                        action = Some(MusicPlayerAction::TogglePlayPause);
                                    }

                                    if transport_button(
                                        ui,
                                        TransportIcon::SkipForward,
                                        btn_size,
                                        false,
                                        "Skip Forward",
                                    )
                                    .clicked()
                                    {
                                        action = Some(MusicPlayerAction::SkipForward);
                                    }
                                });

                                if transport_button(
                                    ui,
                                    TransportIcon::Shuffle,
                                    btn_size,
                                    state.shuffle,
                                    if state.shuffle {
                                        "Shuffle: On"
                                    } else {
                                        "Shuffle: Off"
                                    },
                                )
                                .clicked()
                                {
                                    action = Some(MusicPlayerAction::ToggleShuffle);
                                }
                            },
                        );
                    });

                    if let Some(err) = &state.error_message {
                        ui.add_space(4.0);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(err)
                                    .small()
                                    .color(Color32::from_rgb(240, 80, 80)),
                            )
                            .truncate(),
                        );
                    }
                });
        });

    action
}

fn transport_button(
    ui: &mut Ui,
    icon: TransportIcon,
    size: Vec2,
    active: bool,
    tooltip: &str,
) -> Response {
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());

    if ui.is_rect_visible(rect) {
        let visuals = ui.style().interact_selectable(&response, active);
        let bg_fill = if active {
            Color32::from_rgb(26, 130, 220)
        } else {
            visuals.bg_fill
        };
        let fg_color = if active {
            Color32::WHITE
        } else {
            visuals.fg_stroke.color
        };

        let painter = ui.painter();
        painter.rect(
            rect,
            CornerRadius::same(6),
            bg_fill,
            visuals.bg_stroke,
            egui::StrokeKind::Inside,
        );

        let icon_rect = rect.shrink2(Vec2::new(12.0, 8.0));
        draw_transport_icon(painter, icon_rect, icon, fg_color);
    }

    response.on_hover_text(tooltip)
}

fn draw_transport_icon(painter: &egui::Painter, r: Rect, icon: TransportIcon, color: Color32) {
    let stroke = Stroke::new(1.8, color);
    match icon {
        TransportIcon::Play => {
            let pts = vec![
                Pos2::new(r.left() + r.width() * 0.15, r.top()),
                Pos2::new(r.right(), r.center().y),
                Pos2::new(r.left() + r.width() * 0.15, r.bottom()),
            ];
            painter.add(egui::Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        TransportIcon::Pause => {
            let bar_w = r.width() * 0.28;
            let left_bar = Rect::from_min_max(
                Pos2::new(r.left() + r.width() * 0.12, r.top()),
                Pos2::new(r.left() + r.width() * 0.12 + bar_w, r.bottom()),
            );
            let right_bar = Rect::from_min_max(
                Pos2::new(r.right() - r.width() * 0.12 - bar_w, r.top()),
                Pos2::new(r.right() - r.width() * 0.12, r.bottom()),
            );
            painter.rect_filled(left_bar, CornerRadius::same(1), color);
            painter.rect_filled(right_bar, CornerRadius::same(1), color);
        }
        TransportIcon::SkipForward => {
            let bar_x = r.right() - r.width() * 0.14;
            let tri = vec![
                Pos2::new(r.left(), r.top()),
                Pos2::new(bar_x - 2.0, r.center().y),
                Pos2::new(r.left(), r.bottom()),
            ];
            painter.add(egui::Shape::convex_polygon(tri, color, Stroke::NONE));
            let bar = Rect::from_min_max(
                Pos2::new(bar_x, r.top()),
                Pos2::new(r.right(), r.bottom()),
            );
            painter.rect_filled(bar, CornerRadius::same(1), color);
        }
        TransportIcon::SkipBackward => {
            let bar_x = r.left() + r.width() * 0.14;
            let bar = Rect::from_min_max(
                Pos2::new(r.left(), r.top()),
                Pos2::new(bar_x, r.bottom()),
            );
            painter.rect_filled(bar, CornerRadius::same(1), color);
            let tri = vec![
                Pos2::new(r.right(), r.top()),
                Pos2::new(bar_x + 2.0, r.center().y),
                Pos2::new(r.right(), r.bottom()),
            ];
            painter.add(egui::Shape::convex_polygon(tri, color, Stroke::NONE));
        }
        TransportIcon::Shuffle => {
            let top_y = r.top() + r.height() * 0.2;
            let bot_y = r.bottom() - r.height() * 0.2;
            let mid_l = r.left() + r.width() * 0.3;
            let mid_r = r.right() - r.width() * 0.3;

            painter.line_segment([Pos2::new(r.left(), bot_y), Pos2::new(mid_l, bot_y)], stroke);
            painter.line_segment([Pos2::new(mid_l, bot_y), Pos2::new(mid_r, top_y)], stroke);
            painter.line_segment([Pos2::new(mid_r, top_y), Pos2::new(r.right(), top_y)], stroke);

            painter.line_segment([Pos2::new(r.left(), top_y), Pos2::new(mid_l, top_y)], stroke);
            painter.line_segment([Pos2::new(mid_l, top_y), Pos2::new(mid_r, bot_y)], stroke);
            painter.line_segment([Pos2::new(mid_r, bot_y), Pos2::new(r.right(), bot_y)], stroke);

            let ah: f32 = 3.0;
            painter.line_segment(
                [Pos2::new(r.right() - ah, top_y - ah), Pos2::new(r.right(), top_y)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(r.right() - ah, top_y + ah), Pos2::new(r.right(), top_y)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(r.right() - ah, bot_y - ah), Pos2::new(r.right(), bot_y)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(r.right() - ah, bot_y + ah), Pos2::new(r.right(), bot_y)],
                stroke,
            );
        }
    }
}
