mod music_player_ui;

use eframe::egui;
use music_player_ui::{MusicPlayerAction, draw_music_player_panel};
use myekraken_audio::{
    AppStatus, AudioCoordinator, AudioSourceDescriptor, DiscoveredSources,
    PlaylistPlaybackStatus, PlaylistPlayerState, SavedFileStore, discover_sources, parse_m3u,
    request_screen_capture_permission,
};
use std::sync::atomic::{AtomicBool, Ordering};
use myekraken_core::{
    AudioAnalyzer, AudioAnalyzerMetrics, AudioFeatureFrame, AutomaticSelectionController,
    ColorTable, DisplayTransform, FeedbackEffect, Palette, PresetField, PresetRandomizer,
    PresetStore, RealtimeAudioHub, RenderConfiguration, SplitMix64, TranslationMap,
    VisualParameters, VisualPreset, WaveEffect,
};
use myekraken_render::{RendererMetrics, WgpuVisualizerRenderer};
use std::sync::Arc;
use std::time::Instant;

const MUSIC_PLAYER_IDLE_HIDE_SECS: f32 = 20.0;

fn main() -> eframe::Result {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("MyeKraken")
        .with_inner_size([1280.0, 800.0])
        .with_min_inner_size([960.0, 640.0]);
    if let Ok(icon) = eframe::icon_data::from_png_bytes(include_bytes!(
        "../../../packaging/macos/Assets.xcassets/AppIcon.appiconset/icon_256x256@2x.png"
    )) {
        viewport = viewport.with_icon(icon);
    }

    let mut wgpu_options = eframe::egui_wgpu::WgpuConfiguration::default();
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(ref mut create_new) = wgpu_options.wgpu_setup {
        let base_desc = Arc::clone(&create_new.device_descriptor);
        create_new.device_descriptor = Arc::new(move |adapter| {
            let mut desc = base_desc(adapter);
            if WgpuVisualizerRenderer::adapter_supports_r16f_storage(adapter) {
                desc.required_features |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
            }
            desc
        });
    }

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        ..Default::default()
    };

    eframe::run_native(
        "MyeKraken",
        options,
        Box::new(|cc| {
            configure_visuals(&cc.egui_ctx);
            let render_state = cc
                .wgpu_render_state
                .as_ref()
                .expect("wgpu render state required");
            Ok(Box::new(MyeKrakenApp::new(render_state)))
        }),
    )
}

fn configure_visuals(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_corner_radius = egui::CornerRadius::same(12);
    visuals.widgets.noninteractive.corner_radius = egui::CornerRadius::same(6);
    visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(6);
    visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(6);
    visuals.widgets.active.corner_radius = egui::CornerRadius::same(6);
    visuals.panel_fill = egui::Color32::from_rgba_unmultiplied(18, 20, 26, 224);
    visuals.window_fill = egui::Color32::from_rgba_unmultiplied(18, 20, 26, 224);
    visuals.selection.bg_fill = egui::Color32::from_rgb(26, 130, 220);
    ctx.set_theme(egui::ThemePreference::Dark);
    ctx.set_visuals_of(egui::Theme::Dark, visuals);
}

struct MyeKrakenApp {
    audio_hub: Arc<RealtimeAudioHub>,
    analyzer: AudioAnalyzer,
    coordinator: AudioCoordinator,
    file_store: SavedFileStore,
    discovered: DiscoveredSources,
    selected_source: Option<AudioSourceDescriptor>,

    preset_store: PresetStore,
    selected_preset: VisualPreset,
    auto_controller: AutomaticSelectionController,
    rng: SplitMix64,
    silence_gap_secs: f32,
    change_on_new_song: bool,
    is_locked: bool,

    visualizer: WgpuVisualizerRenderer,
    canvas_tex_id: egui::TextureId,
    gpu_info: String,

    inspector_visible: bool,
    advanced_visible: bool,
    diagnostics_visible: bool,
    music_player_visible: bool,
    buttons_visible: bool,

    playlist_state: PlaylistPlayerState,
    playlist_paused: Arc<AtomicBool>,
    playlist_finished: Arc<AtomicBool>,
    is_fullscreen: bool,
    was_focused: bool,

    last_frame_time: Instant,
    last_diag_poll: Instant,
    last_user_activity: Instant,
    latest_features: AudioFeatureFrame,
    analyzer_metrics: AudioAnalyzerMetrics,
    renderer_metrics: RendererMetrics,
    toast_msg: Option<(String, Instant)>,
    /// Render configuration derived from `selected_preset`; rebuilt only when the preset
    /// changes instead of regenerating the 256-entry palette and table every frame.
    cached_render_config: Option<(VisualPreset, RenderConfiguration)>,
}

impl MyeKrakenApp {
    fn new(render_state: &eframe::egui_wgpu::RenderState) -> Self {
        let audio_hub = Arc::new(RealtimeAudioHub::default_hub());
        let analyzer = AudioAnalyzer::new(Some(Arc::clone(&audio_hub) as _));
        let file_store = SavedFileStore::load(SavedFileStore::default_path());
        let discovered = discover_sources(&file_store);

        let preset_store = PresetStore::new(PresetStore::default_directory());
        let selected_preset = preset_store
            .presets()
            .first()
            .cloned()
            .unwrap_or_else(VisualPreset::fallback);

        let visualizer = WgpuVisualizerRenderer::new(
            &render_state.device,
            &render_state.queue,
            1280,
            800,
            selected_preset.retro_grid,
        );
        let canvas_tex_id = render_state.renderer.write().register_native_texture(
            &render_state.device,
            visualizer.present_view(),
            wgpu::FilterMode::Nearest,
        );
        let adapter_info = render_state.adapter.get_info();
        let dev_kind = match adapter_info.device_type {
            wgpu::DeviceType::DiscreteGpu => "Discrete",
            wgpu::DeviceType::IntegratedGpu => "Integrated",
            wgpu::DeviceType::VirtualGpu => "Virtual",
            wgpu::DeviceType::Cpu => "CPU",
            wgpu::DeviceType::Other => "Other",
        };
        let gpu_info = format!(
            "{} ({:?}, {})",
            adapter_info.name, adapter_info.backend, dev_kind
        );

        let now = Instant::now();
        let initial_source = discovered.preferred_system_audio();
        let rng = SplitMix64::from_entropy();
        let mut app = Self {
            audio_hub,
            analyzer,
            coordinator: AudioCoordinator::new(),
            file_store,
            discovered,
            selected_source: initial_source,
            preset_store,
            selected_preset,
            auto_controller: AutomaticSelectionController::default(),
            rng,
            silence_gap_secs: AutomaticSelectionController::DEFAULT_SILENCE_THRESHOLD_SECS,
            change_on_new_song: false,
            is_locked: false,
            visualizer,
            canvas_tex_id,
            gpu_info,
            inspector_visible: false,
            advanced_visible: false,
            diagnostics_visible: false,
            music_player_visible: true,
            buttons_visible: false,
            playlist_state: PlaylistPlayerState::new(),
            playlist_paused: Arc::new(AtomicBool::new(false)),
            playlist_finished: Arc::new(AtomicBool::new(false)),
            is_fullscreen: false,
            was_focused: true,
            last_frame_time: now,
            last_diag_poll: now,
            last_user_activity: now,
            latest_features: AudioFeatureFrame::zero(),
            analyzer_metrics: AudioAnalyzerMetrics::default(),
            renderer_metrics: RendererMetrics::default(),
            toast_msg: None,
            cached_render_config: None,
        };
        if app.selected_source.is_some() {
            app.start_selected_source();
        }
        app
    }

    fn render_configuration_for<'a>(
        cache: &'a mut Option<(VisualPreset, RenderConfiguration)>,
        selected_preset: &VisualPreset,
    ) -> &'a RenderConfiguration {
        if let Some((preset, _)) = cache.as_ref() {
            if preset != selected_preset {
                *cache = None;
            }
        }
        &cache
            .get_or_insert_with(|| {
                (
                    selected_preset.clone(),
                    selected_preset.render_configuration(),
                )
            })
            .1
    }

    fn toast(&mut self, msg: impl Into<String>) {
        self.toast_msg = Some((msg.into(), Instant::now()));
    }

    fn refresh_sources(&mut self) {
        self.discovered = discover_sources(&self.file_store);
    }

    fn start_selected_source(&mut self) {
        let Some(desc) = self.selected_source.clone() else {
            return;
        };
        self.playlist_state.stop();
        self.playlist_paused.store(false, Ordering::Release);
        self.playlist_finished.store(false, Ordering::Release);
        let status = self.coordinator.select(desc, Arc::clone(&self.audio_hub));
        if status == AppStatus::Running {
            self.analyzer.start();
        } else {
            self.analyzer.stop();
        }
    }

    fn stop_audio(&mut self) {
        self.playlist_state.stop();
        self.playlist_paused.store(false, Ordering::Release);
        self.playlist_finished.store(false, Ordering::Release);
        self.analyzer.stop();
        self.coordinator.stop(self.audio_hub.as_ref());
        self.analyzer
            .reset(self.audio_hub.current_discontinuity_sequence());
        self.auto_controller.reset();
        self.latest_features = AudioFeatureFrame::zero();
        self.analyzer_metrics = self.analyzer.latest_metrics();
    }

    fn toggle_audio(&mut self) {
        if matches!(
            self.coordinator.status(),
            AppStatus::Running | AppStatus::RequestingPermission
        ) {
            self.stop_audio();
            self.toast("Audio stopped");
        } else {
            if self.selected_source.is_none() {
                self.refresh_sources();
                self.selected_source = self.discovered.preferred_system_audio();
            }
            if let Some(src) = &self.selected_source {
                let name = src.display_name();
                self.start_selected_source();
                if self.coordinator.status() == AppStatus::Running {
                    self.toast(format!("Audio started: {name}"));
                }
            } else {
                self.toast("No audio source available");
            }
        }
    }

    fn import_audio_file(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Audio", &["wav", "mp3", "flac", "m4a", "aac", "ogg", "aiff"])
            .pick_file()
        {
            let desc = self.file_store.register(path);
            self.refresh_sources();
            self.selected_source = Some(desc);
            self.start_selected_source();
        }
    }

    fn open_m3u_playlist(&mut self) {
        let picked = rfd::FileDialog::new()
            .add_filter("M3U Playlists", &["m3u", "m3u8"])
            .pick_file();
        self.last_user_activity = Instant::now();
        if let Some(path) = picked {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string());
            match parse_m3u(&path) {
                Ok(tracks) if tracks.is_empty() => {
                    self.playlist_state.load_playlist(name, Vec::new());
                    self.playlist_state.error_message =
                        Some("No supported audio files (.mp3/.ogg/.flac/.m4a) found.".into());
                    self.toast("Playlist contained no supported audio files");
                }
                Ok(tracks) => {
                    let count = tracks.len();
                    self.playlist_state.load_playlist(name, tracks);
                    self.play_current_playlist_track();
                    self.toast(format!("Loaded playlist ({count} tracks)"));
                }
                Err(err) => {
                    self.playlist_state.error_message = Some(format!("Failed to load M3U: {err}"));
                    self.toast(format!("Failed to load M3U: {err}"));
                }
            }
        }
    }

    fn play_current_playlist_track(&mut self) {
        let Some(track) = self.playlist_state.current_track().cloned() else {
            return;
        };
        self.playlist_paused.store(false, Ordering::Release);
        self.playlist_finished.store(false, Ordering::Release);

        let status = self.coordinator.select_playlist_track(
            &track.path,
            &track.display_name,
            Arc::clone(&self.audio_hub),
            Arc::clone(&self.playlist_paused),
            Arc::clone(&self.playlist_finished),
        );
        self.selected_source = self.coordinator.selected().cloned();
        match status {
            AppStatus::Running => {
                self.analyzer.start();
                self.playlist_state.status = PlaylistPlaybackStatus::Playing;
                self.playlist_state.error_message = None;
            }
            AppStatus::Failed(msg) => {
                self.analyzer.stop();
                self.playlist_state.status = PlaylistPlaybackStatus::Stopped;
                self.playlist_state.error_message = Some(msg.clone());
                self.toast(msg);
            }
            _ => {}
        }
    }

    fn handle_music_player_action(&mut self, action: MusicPlayerAction) {
        match action {
            MusicPlayerAction::OpenPlaylist => self.open_m3u_playlist(),
            MusicPlayerAction::TogglePlayPause => match self.playlist_state.status {
                PlaylistPlaybackStatus::Playing => {
                    self.playlist_paused.store(true, Ordering::Release);
                    self.playlist_state.status = PlaylistPlaybackStatus::Paused;
                }
                PlaylistPlaybackStatus::Paused => {
                    self.playlist_paused.store(false, Ordering::Release);
                    self.playlist_state.status = PlaylistPlaybackStatus::Playing;
                }
                PlaylistPlaybackStatus::Stopped => {
                    self.play_current_playlist_track();
                }
            },
            MusicPlayerAction::SkipForward => {
                if self.playlist_state.next_track().is_some() {
                    self.play_current_playlist_track();
                }
            }
            MusicPlayerAction::SkipBackward => {
                if self.playlist_state.prev_track().is_some() {
                    self.play_current_playlist_track();
                }
            }
            MusicPlayerAction::ToggleShuffle => {
                self.playlist_state.toggle_shuffle();
            }
        }
    }

    fn randomize_preset(&mut self) {
        let seed = self.rng.next_u64();
        self.selected_preset = PresetRandomizer::mutate(&self.selected_preset, seed);
    }

    fn toggle_lock(&mut self) {
        self.is_locked = !self.is_locked;
        if !self.is_locked {
            self.randomize_preset();
        }
    }

    fn toggle_field_lock(&mut self, field: PresetField) {
        if !self.selected_preset.locked_fields.remove(&field) {
            self.selected_preset.locked_fields.insert(field);
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let mut toggle_fullscreen = false;
        ctx.input(|i| {
            // Modifier shortcuts (Cmd on macOS, Ctrl on Windows/Linux — egui maps
            // `modifiers.command` to Cmd on macOS and Ctrl on Windows/Linux).
            let cmd_only = i.modifiers.command && !i.modifiers.alt && !i.modifiers.shift;
            if cmd_only && i.key_pressed(egui::Key::I) {
                self.inspector_visible = !self.inspector_visible;
            }
            if cmd_only && i.key_pressed(egui::Key::D) {
                self.diagnostics_visible = !self.diagnostics_visible;
            }
            if cmd_only && i.key_pressed(egui::Key::M) {
                self.music_player_visible = !self.music_player_visible;
                if self.music_player_visible {
                    self.last_user_activity = Instant::now();
                }
            }
            if cmd_only && i.key_pressed(egui::Key::Comma) {
                self.advanced_visible = !self.advanced_visible;
                if self.advanced_visible {
                    self.inspector_visible = true;
                }
            }
            if cmd_only && i.key_pressed(egui::Key::Num1) {
                self.toggle_audio();
            }
            if cmd_only && i.key_pressed(egui::Key::R) {
                self.randomize_preset();
                self.toast("Randomized preset");
            }
            if (cmd_only && i.key_pressed(egui::Key::F)) || i.key_pressed(egui::Key::F11) {
                toggle_fullscreen = true;
            }

            // Single-key Cthugha canvas controls
            if !i.modifiers.command && !i.modifiers.ctrl && !i.modifiers.alt {
                if i.key_pressed(egui::Key::W) {
                    self.selected_preset.wave_effect = self.selected_preset.wave_effect.next();
                    self.toast(format!("Wave: {}", self.selected_preset.wave_effect.label()));
                }
                if i.key_pressed(egui::Key::F) {
                    self.selected_preset.feedback_effect =
                        self.selected_preset.feedback_effect.next();
                    self.toast(format!(
                        "Feedback: {}",
                        self.selected_preset.feedback_effect.label()
                    ));
                }
                if i.key_pressed(egui::Key::P) {
                    self.selected_preset.palette = self.selected_preset.palette.next();
                    self.toast(format!("Palette: {}", self.selected_preset.palette.label()));
                }
                if i.key_pressed(egui::Key::T) {
                    self.selected_preset.color_table = self.selected_preset.color_table.next();
                    self.toast(format!(
                        "Table: {}",
                        self.selected_preset.color_table.label()
                    ));
                }
                if i.key_pressed(egui::Key::D) {
                    self.selected_preset.display_transform =
                        self.selected_preset.display_transform.next();
                    self.toast(format!(
                        "Display: {}",
                        self.selected_preset.display_transform.label()
                    ));
                }
                if i.key_pressed(egui::Key::S) {
                    self.selected_preset.palette_modulation =
                        !self.selected_preset.palette_modulation;
                    self.toast(format!(
                        "Palette Modulation: {}",
                        if self.selected_preset.palette_modulation {
                            "On"
                        } else {
                            "Off"
                        }
                    ));
                }
                if i.key_pressed(egui::Key::O) {
                    self.selected_preset.overwrite_seeding =
                        !self.selected_preset.overwrite_seeding;
                    self.toast(format!(
                        "Classic Overwrite: {}",
                        if self.selected_preset.overwrite_seeding {
                            "On"
                        } else {
                            "Off"
                        }
                    ));
                }
                if i.key_pressed(egui::Key::C) {
                    self.selected_preset.retro_grid = !self.selected_preset.retro_grid;
                    self.toast(format!(
                        "Classic 320×200 Grid: {}",
                        if self.selected_preset.retro_grid {
                            "On"
                        } else {
                            "Off"
                        }
                    ));
                }
                if i.key_pressed(egui::Key::B) {
                    self.buttons_visible = !self.buttons_visible;
                    self.toast(if self.buttons_visible {
                        "Buttons: Shown"
                    } else {
                        "Buttons: Hidden"
                    });
                }
                if i.key_pressed(egui::Key::L) {
                    self.toggle_lock();
                }
                if i.key_pressed(egui::Key::Space) {
                    self.randomize_preset();
                }
                for event in &i.events {
                    if let egui::Event::Text(text) = event {
                        if text == "!" {
                            self.selected_preset.translation_map =
                                self.selected_preset.translation_map.next();
                            self.toast(format!(
                                "Translation: {}",
                                self.selected_preset.translation_map.label()
                            ));
                        }
                    }
                }
            }
        });
        if toggle_fullscreen {
            self.is_fullscreen = !self.is_fullscreen;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.is_fullscreen));
        }
    }

    fn draw_diagnostics_hud(&self, ctx: &egui::Context) {
        let f = &self.latest_features;
        let am = &self.analyzer_metrics;
        let rm = &self.renderer_metrics;

        egui::Area::new(egui::Id::new("diagnostics_hud"))
            .fixed_pos(egui::pos2(16.0, 16.0))
            .show(ctx, |ui| {
                egui::Frame::window(ui.style())
                    .fill(egui::Color32::from_rgba_unmultiplied(16, 18, 26, 212))
                    .stroke(egui::Stroke::new(
                        1.0,
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 28),
                    ))
                    .corner_radius(egui::CornerRadius::same(10))
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width(268.0);
                        ui.horizontal(|ui| {
                            ui.strong("Diagnostics");
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let fps_text = if rm.fps < 10.0 {
                                        format!("{:.1} FPS", rm.fps)
                                    } else {
                                        format!("{:.0} FPS", rm.fps)
                                    };
                                    ui.monospace(fps_text);
                                },
                            );
                        });
                        let src_name = self
                            .selected_source
                            .as_ref()
                            .map(|s| s.display_name())
                            .unwrap_or_else(|| "None".into());
                        ui.small(format!("Source: {src_name}"));
                        ui.horizontal(|ui| {
                            ui.monospace(format!("Seq {}", f.sequence));
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.monospace(format!("RMS {:.2}  Peak {:.2}", f.rms, f.peak));
                                },
                            );
                        });

                        draw_spectrum_bars(ui, &f.bands, 268.0, 34.0);

                        ui.small(
                            egui::RichText::new(format!(
                                "B {:.2}  M {:.2}  T {:.2}  F {:.2}  Beat {:.2}",
                                f.bass, f.mid, f.treble, f.flux, f.transient
                            ))
                            .monospace(),
                        );
                        ui.horizontal(|ui| {
                            ui.small(
                                egui::RichText::new(format!(
                                    "Latency {:.1} ms",
                                    am.latency_seconds * 1000.0
                                ))
                                .monospace(),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.small(
                                        egui::RichText::new(format!(
                                            "Rate {:.0} Hz",
                                            am.sample_rate
                                        ))
                                        .monospace(),
                                    );
                                },
                            );
                        });
                        ui.small(
                            egui::RichText::new(format!(
                                "Drops {}  Discont {}  Backlog {}",
                                am.dropped_samples, am.discontinuity_sequence, am.backlog_samples
                            ))
                            .monospace(),
                        );
                        ui.horizontal(|ui| {
                            ui.small(
                                egui::RichText::new(format!(
                                    "Canvas {}×{} (Sim {}×{})",
                                    rm.drawable_width, rm.drawable_height, rm.sim_width, rm.sim_height
                                ))
                                .monospace(),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.small(
                                        egui::RichText::new(format!("F {}", rm.frame)).monospace(),
                                    );
                                },
                            );
                        });
                        ui.small(
                            egui::RichText::new(format!("GPU: {}", self.gpu_info)).monospace(),
                        );
                    });
            });
    }

    fn draw_bottom_bar(&mut self, ctx: &egui::Context, rect: egui::Rect) {
        let mut want_fullscreen = false;
        #[cfg(target_os = "macos")]
        let (inspector_hint, diag_hint, player_hint, fs_hint) = ("⌘I", "⌘D", "⌘M", "⌘F / F11");
        #[cfg(not(target_os = "macos"))]
        let (inspector_hint, diag_hint, player_hint, fs_hint) =
            ("Ctrl+I", "Ctrl+D", "Ctrl+M", "Ctrl+F / F11");

        egui::Area::new(egui::Id::new("bottom_controls"))
            .fixed_pos(egui::pos2(16.0, rect.bottom() - 42.0))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .button(if self.inspector_visible {
                            "Hide Inspector"
                        } else {
                            "Show Inspector"
                        })
                        .on_hover_text(format!("Toggle Inspector ({inspector_hint})"))
                        .clicked()
                    {
                        self.inspector_visible = !self.inspector_visible;
                    }
                    if ui
                        .button(if self.diagnostics_visible {
                            "Hide Diagnostics"
                        } else {
                            "Diagnostics"
                        })
                        .on_hover_text(format!("Toggle diagnostics overlay ({diag_hint})"))
                        .clicked()
                    {
                        self.diagnostics_visible = !self.diagnostics_visible;
                    }
                    if ui
                        .button(if self.music_player_visible {
                            "Hide Player"
                        } else {
                            "Music Player"
                        })
                        .on_hover_text(format!("Toggle M3U Music Player overlay ({player_hint})"))
                        .clicked()
                    {
                        self.music_player_visible = !self.music_player_visible;
                        if self.music_player_visible {
                            self.last_user_activity = Instant::now();
                        }
                    }
                    if ui
                        .button("Full Screen")
                        .on_hover_text(format!("Toggle full screen ({fs_hint})"))
                        .clicked()
                    {
                        want_fullscreen = true;
                    }
                });
            });
        if want_fullscreen {
            self.is_fullscreen = !self.is_fullscreen;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.is_fullscreen));
        }
    }

    fn draw_inspector(&mut self, ctx: &egui::Context, rect: egui::Rect) {
        let width = 344.0;
        let margin = 16.0;
        let mut want_fullscreen = false;

        egui::Area::new(egui::Id::new("inspector_panel"))
            .fixed_pos(egui::pos2(rect.right() - width - margin, margin))
            .show(ctx, |ui| {
                egui::Frame::window(ui.style())
                    .fill(egui::Color32::from_rgba_unmultiplied(20, 22, 30, 232))
                    .stroke(egui::Stroke::new(
                        1.0,
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 30),
                    ))
                    .corner_radius(egui::CornerRadius::same(12))
                    .inner_margin(egui::Margin::same(14))
                    .show(ui, |ui| {
                        ui.set_width(width - 28.0);
                        ui.set_max_height((rect.height() - margin * 2.0 - 28.0).max(200.0));

                        egui::ScrollArea::vertical()
                            .id_salt("inspector_scroll")
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                // Header
                                ui.horizontal(|ui| {
                                    ui.vertical(|ui| {
                                        ui.heading("MyeKraken");
                                        let status = self.coordinator.status();
                                        let (st_text, st_col) = match &status {
                                            AppStatus::Idle => ("Idle".to_string(), egui::Color32::GRAY),
                                            AppStatus::RequestingPermission => (
                                                "Requesting permission…".to_string(),
                                                egui::Color32::from_rgb(245, 165, 35),
                                            ),
                                            AppStatus::Running => (
                                                "Running".to_string(),
                                                egui::Color32::from_rgb(70, 215, 105),
                                            ),
                                            AppStatus::Failed(msg) => (
                                                msg.clone(),
                                                egui::Color32::from_rgb(240, 80, 80),
                                            ),
                                        };
                                        ui.horizontal(|ui| {
                                            let (dot, _) = ui.allocate_exact_size(
                                                egui::vec2(8.0, 8.0),
                                                egui::Sense::hover(),
                                            );
                                            ui.painter().circle_filled(dot.center(), 4.0, st_col);
                                            ui.colored_label(st_col, st_text);
                                        });
                                    });
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .button("⛶")
                                                .on_hover_text("Toggle Full Screen")
                                                .clicked()
                                            {
                                                want_fullscreen = true;
                                            }
                                        },
                                    );
                                });
                                ui.separator();

                                // Audio Source
                                ui.strong("Audio Source");
                                ui.add_space(4.0);
                                let selected_label = self
                                    .selected_source
                                    .as_ref()
                                    .map(|s| s.display_name())
                                    .unwrap_or_else(|| "Select audio source…".into());
                                egui::ComboBox::from_id_salt("audio_source")
                                    .width(ui.available_width())
                                    .selected_text(selected_label)
                                    .show_ui(ui, |ui| {
                                        if !self.discovered.inputs.is_empty() {
                                            ui.small(egui::RichText::new("Input Devices").weak());
                                            for item in &self.discovered.inputs {
                                                let active =
                                                    self.selected_source.as_ref() == Some(item);
                                                if ui
                                                    .selectable_label(active, item.display_name())
                                                    .clicked()
                                                {
                                                    self.selected_source = Some(item.clone());
                                                }
                                            }
                                        }
                                        if !self.discovered.system.is_empty() {
                                            ui.separator();
                                            ui.small(egui::RichText::new("System Audio").weak());
                                            for item in &self.discovered.system {
                                                let active =
                                                    self.selected_source.as_ref() == Some(item);
                                                if ui
                                                    .selectable_label(active, item.display_name())
                                                    .clicked()
                                                {
                                                    self.selected_source = Some(item.clone());
                                                }
                                            }
                                        }
                                        if !self.discovered.applications.is_empty() {
                                            ui.separator();
                                            ui.small(egui::RichText::new("Applications").weak());
                                            for item in &self.discovered.applications {
                                                let active =
                                                    self.selected_source.as_ref() == Some(item);
                                                if ui
                                                    .selectable_label(active, item.display_name())
                                                    .clicked()
                                                {
                                                    self.selected_source = Some(item.clone());
                                                }
                                            }
                                        }
                                        if !self.discovered.files.is_empty() {
                                            ui.separator();
                                            ui.small(egui::RichText::new("Audio Files").weak());
                                            for item in &self.discovered.files {
                                                let active =
                                                    self.selected_source.as_ref() == Some(item);
                                                if ui
                                                    .selectable_label(active, item.display_name())
                                                    .clicked()
                                                {
                                                    self.selected_source = Some(item.clone());
                                                }
                                            }
                                        }
                                    });
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    #[cfg(target_os = "macos")]
                                    let audio_toggle_hint = "⌘1";
                                    #[cfg(not(target_os = "macos"))]
                                    let audio_toggle_hint = "Ctrl+1";

                                    let is_running = self.coordinator.status() == AppStatus::Running;
                                    if ui
                                        .add_enabled(
                                            self.selected_source.is_some(),
                                            egui::Button::new(if is_running {
                                                "Restart"
                                            } else {
                                                "Start"
                                            }),
                                        )
                                        .on_hover_text(format!(
                                            "Start or restart audio capture (Toggle Start/Stop: {audio_toggle_hint})"
                                        ))
                                        .clicked()
                                    {
                                        self.start_selected_source();
                                    }
                                    if ui
                                        .add_enabled(
                                            self.coordinator.status() != AppStatus::Idle,
                                            egui::Button::new("Stop"),
                                        )
                                        .on_hover_text(format!(
                                            "Stop audio capture (Toggle Start/Stop: {audio_toggle_hint})"
                                        ))
                                        .clicked()
                                    {
                                        self.stop_audio();
                                    }
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .button("+ File")
                                                .on_hover_text("Choose Audio File…")
                                                .clicked()
                                            {
                                                self.import_audio_file();
                                            }
                                            if ui
                                                .button("↻")
                                                .on_hover_text("Refresh Audio Sources")
                                                .clicked()
                                            {
                                                self.refresh_sources();
                                                self.toast("Refreshed audio sources");
                                            }
                                        },
                                    );
                                });

                                if !self.discovered.screen_capture_authorized {
                                    ui.add_space(4.0);
                                    ui.horizontal(|ui| {
                                        if ui.small_button("Enable System Audio…").clicked() {
                                            let _ = request_screen_capture_permission();
                                            self.refresh_sources();
                                        }
                                        #[cfg(target_os = "macos")]
                                        if ui.small_button("Settings").clicked() {
                                            let _ = std::process::Command::new("open")
                                                .arg("x-apple.systemsettings:com.apple.preference.security?Privacy_ScreenCapture")
                                                .spawn();
                                        }
                                    });
                                    ui.small(
                                        egui::RichText::new(
                                            "Grant Screen & System Audio Recording, then relaunch or refresh sources.",
                                        )
                                        .weak(),
                                    );
                                }
                                ui.separator();

                                // Presets
                                ui.strong("Presets");
                                ui.add_space(4.0);
                                let mut picked_preset: Option<VisualPreset> = None;
                                egui::ComboBox::from_id_salt("preset_picker")
                                    .width(ui.available_width())
                                    .selected_text(&self.selected_preset.name)
                                    .show_ui(ui, |ui| {
                                        for preset in self.preset_store.presets() {
                                            let active = preset.id == self.selected_preset.id;
                                            if ui.selectable_label(active, &preset.name).clicked() {
                                                picked_preset = Some(preset.clone());
                                            }
                                        }
                                    });
                                if let Some(next) = picked_preset {
                                    self.selected_preset = next;
                                }
                                if !self.preset_store.is_built_in(&self.selected_preset) {
                                    ui.add_space(4.0);
                                    ui.text_edit_singleline(&mut self.selected_preset.name);
                                }
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    if ui.small_button("Save").clicked() {
                                        self.selected_preset =
                                            self.preset_store.save(self.selected_preset.clone());
                                        self.toast(format!("Saved: {}", self.selected_preset.name));
                                    }
                                    if ui.small_button("Duplicate").clicked() {
                                        self.selected_preset =
                                            self.preset_store.duplicate(&self.selected_preset);
                                        self.toast(format!(
                                            "Duplicated: {}",
                                            self.selected_preset.name
                                        ));
                                    }
                                    let can_del =
                                        !self.preset_store.is_built_in(&self.selected_preset);
                                    if ui
                                        .add_enabled(can_del, egui::Button::new("Delete").small())
                                        .clicked()
                                    {
                                        self.preset_store.delete(&self.selected_preset);
                                        self.selected_preset = self
                                            .preset_store
                                            .presets()
                                            .first()
                                            .cloned()
                                            .unwrap_or_else(VisualPreset::fallback);
                                    }
                                });
                                ui.separator();

                                // Auto-Selection
                                ui.strong("Auto-Selection");
                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    let prev_new_song = self.change_on_new_song;
                                    ui.checkbox(
                                        &mut self.change_on_new_song,
                                        "Change on New Song",
                                    )
                                    .on_hover_text(
                                        "Watches for silence between tracks, then automatically randomizes unlocked main effects when the next song begins. Adjust Silence Gap in Advanced Parameters.",
                                    );
                                    if !prev_new_song && self.change_on_new_song {
                                        self.auto_controller.reset();
                                    }
                                    let prev_lock = self.is_locked;
                                    ui.checkbox(&mut self.is_locked, "Lock").on_hover_text(
                                        "Lock prevents Change on New Song from switching effects; unlocking triggers a fresh random look.",
                                    );
                                    if prev_lock && !self.is_locked {
                                        self.randomize_preset();
                                    }
                                });
                                if ui
                                    .add_sized(
                                        [ui.available_width(), 24.0],
                                        egui::Button::new("Randomize"),
                                    )
                                    .clicked()
                                {
                                    self.randomize_preset();
                                }
                                ui.separator();

                                // Effects
                                ui.strong("Effects");
                                ui.add_space(4.0);
                                let mut lock_toggle: Option<PresetField> = None;

                                enum_combo_row(
                                    ui,
                                    "Wave",
                                    "Audio-reactive shape seeded into the heat field each frame (waveforms, spikes, lightning, fireflies, fireworks, or expanding rings).",
                                    PresetField::WaveEffect,
                                    WaveEffect::ALL,
                                    &mut self.selected_preset.wave_effect,
                                    |e| e.label(),
                                    self.selected_preset
                                        .locked_fields
                                        .contains(&PresetField::WaveEffect),
                                    &mut lock_toggle,
                                );
                                enum_combo_row(
                                    ui,
                                    "Feedback",
                                    "How the persistent heat field moves, curls, diffuses, and cools between frames to create flames, ripples, oil sheen, or chrome trails.",
                                    PresetField::FeedbackEffect,
                                    FeedbackEffect::ALL,
                                    &mut self.selected_preset.feedback_effect,
                                    |e| e.label(),
                                    self.selected_preset
                                        .locked_fields
                                        .contains(&PresetField::FeedbackEffect),
                                    &mut lock_toggle,
                                );
                                enum_combo_row(
                                    ui,
                                    "Translation",
                                    "Optional spatial warp applied before feedback to swirl, zoom, orbit, tunnel, or ripple the field around the attractor center.",
                                    PresetField::TranslationMap,
                                    TranslationMap::ALL,
                                    &mut self.selected_preset.translation_map,
                                    |e| e.label(),
                                    self.selected_preset
                                        .locked_fields
                                        .contains(&PresetField::TranslationMap),
                                    &mut lock_toggle,
                                );
                                enum_combo_row(
                                    ui,
                                    "Display",
                                    "Symmetry and orientation fold applied at presentation (up/down flips, horizontal or vertical splits, and 4-way or 8-fold kaleidoscopes).",
                                    PresetField::DisplayTransform,
                                    DisplayTransform::ALL,
                                    &mut self.selected_preset.display_transform,
                                    |e| e.label(),
                                    self.selected_preset
                                        .locked_fields
                                        .contains(&PresetField::DisplayTransform),
                                    &mut lock_toggle,
                                );
                                enum_combo_row(
                                    ui,
                                    "Table",
                                    "Seed-time intensity curve that remaps incoming wave brightness before compositing (e.g., inverting peaks to carve dark cores or pulsing harmonic bands).",
                                    PresetField::ColorTable,
                                    ColorTable::ALL,
                                    &mut self.selected_preset.color_table,
                                    |e| e.label(),
                                    self.selected_preset
                                        .locked_fields
                                        .contains(&PresetField::ColorTable),
                                    &mut lock_toggle,
                                );
                                enum_combo_row(
                                    ui,
                                    "Palette",
                                    "256-step color gradient mapping heat intensity from pure black (0) to peak energy (1).",
                                    PresetField::Palette,
                                    Palette::ALL,
                                    &mut self.selected_preset.palette,
                                    |e| e.label(),
                                    self.selected_preset
                                        .locked_fields
                                        .contains(&PresetField::Palette),
                                    &mut lock_toggle,
                                );

                                ui.horizontal(|ui| {
                                    ui.checkbox(
                                        &mut self.selected_preset.palette_modulation,
                                        "Palette Modulation",
                                    )
                                    .on_hover_text(
                                        "Continuously shifts palette colors in time with audio flux, mids, and treble while keeping the black background locked.",
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let is_locked = self
                                                .selected_preset
                                                .locked_fields
                                                .contains(&PresetField::PaletteModulation);
                                            if lock_icon_button(ui, is_locked) {
                                                lock_toggle = Some(PresetField::PaletteModulation);
                                            }
                                        },
                                    );
                                });
                                ui.checkbox(
                                    &mut self.selected_preset.overwrite_seeding,
                                    "Classic Overwrite",
                                )
                                .on_hover_text(
                                    "Overwrite retained pixels with table-mapped wave values so waves can carve dark spikes into bright flames.",
                                );
                                ui.checkbox(
                                    &mut self.selected_preset.retro_grid,
                                    "Classic 320×200 Grid",
                                )
                                .on_hover_text(
                                    "Run the feedback buffer on a crisp retro pixel grid with nearest-neighbor sampling and temporal dithering.",
                                );

                                if let Some(field) = lock_toggle {
                                    self.toggle_field_lock(field);
                                }

                                ui.separator();
                                #[cfg(target_os = "macos")]
                                let adv_hint = "⌘,";
                                #[cfg(not(target_os = "macos"))]
                                let adv_hint = "Ctrl+,";
                                if ui
                                    .add_sized(
                                        [ui.available_width(), 24.0],
                                        egui::Button::new("Advanced")
                                            .selected(self.advanced_visible),
                                    )
                                    .on_hover_text(format!(
                                        "Show or hide the Advanced Parameters tuning panel ({adv_hint})."
                                    ))
                                    .clicked()
                                {
                                    self.advanced_visible = !self.advanced_visible;
                                }

                                ui.separator();
                                ui.label(
                                    egui::RichText::new(
                                        "Canvas keys: w wave · f feedback · ! translate · p palette · t table · d display · s palette mod · o overwrite · c grid · b buttons · L lock · Space random",
                                    )
                                    .size(10.0)
                                    .color(egui::Color32::from_gray(195)),
                                );
                            });
                    });
            });

        if want_fullscreen {
            self.is_fullscreen = !self.is_fullscreen;
            ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(self.is_fullscreen));
        }
    }

    fn draw_advanced_panel(&mut self, ctx: &egui::Context, rect: egui::Rect) {
        let main_width = 344.0;
        let adv_width = 280.0;
        let margin = 16.0;
        let gap = 12.0;
        let x = (rect.right() - main_width - margin - gap - adv_width).max(margin);

        egui::Area::new(egui::Id::new("advanced_panel"))
            .fixed_pos(egui::pos2(x, margin))
            .show(ctx, |ui| {
                egui::Frame::window(ui.style())
                    .fill(egui::Color32::from_rgba_unmultiplied(20, 22, 30, 232))
                    .stroke(egui::Stroke::new(
                        1.0,
                        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 30),
                    ))
                    .corner_radius(egui::CornerRadius::same(12))
                    .inner_margin(egui::Margin::same(14))
                    .show(ui, |ui| {
                        ui.set_width(adv_width - 28.0);
                        ui.set_max_height((rect.height() - margin * 2.0 - 28.0).max(200.0));

                        egui::ScrollArea::vertical()
                            .id_salt("advanced_scroll")
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.strong("Advanced Parameters");
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .small_button("✕")
                                                .on_hover_text("Close Advanced Parameters")
                                                .clicked()
                                            {
                                                self.advanced_visible = false;
                                            }
                                        },
                                    );
                                });
                                ui.separator();

                                let params = &mut self.selected_preset.parameters;
                                param_slider(
                                    ui,
                                    "Animation Speed",
                                    &mut params.speed,
                                    |v| format!("{:.2}×", VisualParameters::speed_multiplier_for(v)),
                                    "Scales simulation speed (0.10×–2.00×) while compensating decay and diffusion so slow flames keep their height.",
                                );
                                param_slider(
                                    ui,
                                    "Audio Influence",
                                    &mut params.audio_influence,
                                    |v| format!("{:.0}%", v * 100.0),
                                    "Controls how strongly live audio drives wave amplitude, warp surges, and motion (0% calm ambient, 100% full dynamic range).",
                                );
                                param_slider(
                                    ui,
                                    "Intensity",
                                    &mut params.intensity,
                                    |v| format!("{v:.2}"),
                                    "Brightness gain applied when seeding audio waves into the heat field.",
                                );
                                param_slider(
                                    ui,
                                    "Warp",
                                    &mut params.warp,
                                    |v| format!("{v:.2}"),
                                    "Strength of feedback flow velocity and spatial translation distortion.",
                                );
                                param_slider(
                                    ui,
                                    "Rotation",
                                    &mut params.rotation,
                                    |v| format!("{v:.2}"),
                                    "Rotates seeded waves around the attractor center and sets drift direction for directional feedback (such as Flame Side).",
                                );
                                param_slider(
                                    ui,
                                    "Diffusion",
                                    &mut params.diffusion,
                                    |v| format!("{v:.2}"),
                                    "How much each pixel blends with neighbors during feedback—higher values produce softer, smokier plumes.",
                                );
                                param_slider(
                                    ui,
                                    "Decay",
                                    &mut params.decay,
                                    |v| format!("{v:.2}"),
                                    "How long trails persist between frames—higher values keep flames and ripples alive longer.",
                                );
                                param_slider(
                                    ui,
                                    "Symmetry",
                                    &mut params.symmetry,
                                    |v| format!("{v:.2}"),
                                    "Blends seeded wave coordinates toward 4-way mirror symmetry before compositing into the field.",
                                );

                                ui.separator();
                                ui.horizontal(|ui| {
                                    ui.strong("Attractor Center");
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let is_centered = (params.center_x - 0.5).abs() < 0.001
                                                && (params.center_y - 0.5).abs() < 0.001;
                                            if ui
                                                .add_enabled(
                                                    !is_centered,
                                                    egui::Button::new("Reset").small(),
                                                )
                                                .clicked()
                                            {
                                                params.center_x = 0.5;
                                                params.center_y = 0.5;
                                            }
                                        },
                                    );
                                });
                                param_slider(
                                    ui,
                                    "Center X",
                                    &mut params.center_x,
                                    |v| format!("{:+.2}", v - 0.5),
                                    "Horizontal position of the attractor center used for translation warps and wave rotation.",
                                );
                                param_slider(
                                    ui,
                                    "Center Y",
                                    &mut params.center_y,
                                    |v| format!("{:+.2}", v - 0.5),
                                    "Vertical position of the attractor center used for translation warps and wave rotation.",
                                );

                                ui.separator();
                                ui.horizontal(|ui| {
                                    ui.strong("Display Gamma");
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let is_default_gamma =
                                                (params.gamma - 1.0).abs() < 0.005;
                                            if ui
                                                .add_enabled(
                                                    !is_default_gamma,
                                                    egui::Button::new("Reset").small(),
                                                )
                                                .clicked()
                                            {
                                                params.gamma = 1.0;
                                            }
                                        },
                                    );
                                });
                                ranged_slider(
                                    ui,
                                    "Gamma",
                                    &mut params.gamma,
                                    0.40..=2.20,
                                    |v| format!("{v:.2}"),
                                    "Output RGB gamma curve (< 1.0 brighter luminous lift, 1.00 neutral, > 1.0 deeper contrast).",
                                );

                                ui.separator();
                                ui.horizontal(|ui| {
                                    ui.strong("Track Transition");
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let default_gap = AutomaticSelectionController::DEFAULT_SILENCE_THRESHOLD_SECS;
                                            let is_default_gap =
                                                (self.silence_gap_secs - default_gap).abs() < 0.05;
                                            if ui
                                                .add_enabled(
                                                    !is_default_gap,
                                                    egui::Button::new("Reset").small(),
                                                )
                                                .clicked()
                                            {
                                                self.silence_gap_secs = default_gap;
                                            }
                                        },
                                    );
                                });
                                ranged_slider(
                                    ui,
                                    "Silence Gap",
                                    &mut self.silence_gap_secs,
                                    0.5..=5.0,
                                    |v| format!("{v:.1} s"),
                                    "Minimum silence duration between songs before arming a visual change for the next track (default 2.0 s).",
                                );

                                ui.separator();
                                ui.small(
                                    egui::RichText::new(
                                        "Advanced tuning parameters are preserved when randomizing.",
                                    )
                                    .weak(),
                                );
                            });
                    });
            });
    }
}

impl eframe::App for MyeKrakenApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        // Refresh sources when app regains focus (e.g. returning from macOS System Settings).
        let is_focused = ctx.input(|i| i.focused);
        if is_focused && !self.was_focused {
            self.refresh_sources();
            if self.selected_source.is_none() && self.coordinator.status() == AppStatus::Idle {
                if let Some(sys) = self.discovered.preferred_system_audio() {
                    self.selected_source = Some(sys);
                    self.start_selected_source();
                }
            }
        }
        self.was_focused = is_focused;

        // Poll async audio source errors.
        if let Some(err) = self.coordinator.poll_events() {
            self.analyzer.stop();
            self.playlist_state.stop();
            self.toast(err);
        }

        // Auto-advance M3U playlist when the current track finishes.
        if self.playlist_finished.swap(false, Ordering::AcqRel)
            && self.playlist_state.status == PlaylistPlaybackStatus::Playing
        {
            if self.playlist_state.next_track().is_some() {
                self.play_current_playlist_track();
            } else {
                self.playlist_state.stop();
            }
        }

        // Poll analyzer features & metrics at ~15 Hz while running.
        let now = Instant::now();
        let dt = (now - self.last_frame_time).as_secs_f32();
        self.last_frame_time = now;

        // Track mouse movement, pointer clicks/scrolls, or key presses for music player auto-hide.
        let user_active = ctx.input(|i| {
            i.pointer.delta().length_sq() > 0.0
                || i.pointer.any_pressed()
                || i.pointer.any_down()
                || i.raw_scroll_delta.length_sq() > 0.0
                || i.events.iter().any(|ev| {
                    matches!(
                        ev,
                        egui::Event::PointerMoved(_)
                            | egui::Event::PointerButton { pressed: true, .. }
                            | egui::Event::Key { pressed: true, .. }
                            | egui::Event::Text(_)
                    )
                })
        });
        if user_active {
            self.last_user_activity = now;
        }

        if self.coordinator.status() == AppStatus::Running
            && now.duration_since(self.last_diag_poll).as_millis() >= 66
        {
            self.last_diag_poll = now;
            self.latest_features = self.analyzer.snapshots.copy();
            self.analyzer_metrics = self.analyzer.latest_metrics();
        }

        self.handle_shortcuts(ctx);

        // Step live GPU visualizer via wgpu compute shaders.
        let full_rect = ctx.screen_rect();
        let ppp = ctx.pixels_per_point();
        let phys_w = (full_rect.width() * ppp).round() as u32;
        let phys_h = (full_rect.height() * ppp).round() as u32;

        if phys_w > 0 && phys_h > 0 {
            if let Some(render_state) = frame.wgpu_render_state() {
                let features = self.analyzer.snapshots.copy();
                let waveform = self.audio_hub.waveforms.copy();
                let config = Self::render_configuration_for(
                    &mut self.cached_render_config,
                    &self.selected_preset,
                );

                let resized = self.visualizer.ensure_size(
                    &render_state.device,
                    &render_state.queue,
                    phys_w,
                    phys_h,
                    config.retro_grid,
                );
                let recreated = self.visualizer.render_frame(
                    &render_state.device,
                    &render_state.queue,
                    config,
                    &features,
                    &waveform,
                    dt,
                );
                if resized || recreated {
                    render_state.renderer.write().update_egui_texture_from_wgpu_texture(
                        &render_state.device,
                        self.visualizer.present_view(),
                        wgpu::FilterMode::Nearest,
                        self.canvas_tex_id,
                    );
                }
                self.renderer_metrics = self.visualizer.metrics();

                if self.change_on_new_song
                    && self.auto_controller.update(
                        dt,
                        &features,
                        self.is_locked,
                        self.silence_gap_secs,
                    )
                {
                    self.randomize_preset();
                    self.toast("New song — randomized effects");
                }
            }
        }

        // Paint live wgpu visualizer full-bleed behind floating egui chrome.
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                ui.painter().image(
                    self.canvas_tex_id,
                    full_rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
            });

        if self.diagnostics_visible {
            self.draw_diagnostics_hud(ctx);
        }
        if self.buttons_visible {
            self.draw_bottom_bar(ctx, full_rect);
        }
        let player_idle_hidden =
            now.duration_since(self.last_user_activity).as_secs_f32() >= MUSIC_PLAYER_IDLE_HIDE_SECS;
        if self.music_player_visible && !player_idle_hidden {
            if let Some(action) = draw_music_player_panel(ctx, full_rect, &self.playlist_state) {
                self.last_user_activity = Instant::now();
                self.handle_music_player_action(action);
            }
        }
        if self.inspector_visible {
            self.draw_inspector(ctx, full_rect);
            if self.advanced_visible {
                self.draw_advanced_panel(ctx, full_rect);
            }
        }

        if let Some((msg, when)) = &self.toast_msg {
            if when.elapsed().as_secs_f32() < 2.0 {
                egui::Area::new(egui::Id::new("toast"))
                    .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 16.0))
                    .interactable(false)
                    .show(ctx, |ui| {
                        egui::Frame::window(ui.style())
                            .fill(egui::Color32::from_rgba_unmultiplied(18, 22, 32, 220))
                            .corner_radius(egui::CornerRadius::same(8))
                            .inner_margin(egui::Margin::symmetric(14, 7))
                            .show(ui, |ui| {
                                ui.add(
                                    egui::Label::new(egui::RichText::new(msg).size(13.0))
                                        .extend(),
                                );
                            });
                    });
            }
        }

        ctx.request_repaint();
    }
}

fn lock_icon_button(ui: &mut egui::Ui, is_locked: bool) -> bool {
    let label = if is_locked { "🔒" } else { "🔓" };
    let text = if is_locked {
        egui::RichText::new(label).color(egui::Color32::from_rgb(255, 165, 50))
    } else {
        egui::RichText::new(label).weak()
    };
    let hint = if is_locked {
        "Locked — click to allow Randomize to change this setting."
    } else {
        "Unlocked — click to lock this setting during Randomize."
    };
    ui.add(egui::Button::new(text).frame(false))
        .on_hover_text(hint)
        .clicked()
}

#[allow(clippy::too_many_arguments)]
fn enum_combo_row<T: Copy + PartialEq>(
    ui: &mut egui::Ui,
    title: &str,
    tooltip: &str,
    field: PresetField,
    all: &[T],
    selected: &mut T,
    label_fn: impl Fn(T) -> &'static str,
    is_locked: bool,
    lock_toggle: &mut Option<PresetField>,
) {
    ui.horizontal(|ui| {
        ui.label(title).on_hover_text(tooltip);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if lock_icon_button(ui, is_locked) {
                *lock_toggle = Some(field);
            }
            egui::ComboBox::from_id_salt(title)
                .width(178.0)
                .selected_text(label_fn(*selected))
                .show_ui(ui, |ui| {
                    for &item in all {
                        ui.selectable_value(selected, item, label_fn(item));
                    }
                })
                .response
                .on_hover_text(tooltip);
        });
    });
}

fn param_slider(
    ui: &mut egui::Ui,
    title: &str,
    value: &mut f32,
    format: impl Fn(f32) -> String,
    tooltip: &str,
) {
    ranged_slider(ui, title, value, 0.0..=1.0, format, tooltip);
}

fn ranged_slider(
    ui: &mut egui::Ui,
    title: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    format: impl Fn(f32) -> String,
    tooltip: &str,
) {
    let formatted = format(*value);
    ui.horizontal(|ui| {
        ui.small(title).on_hover_text(tooltip);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.small(egui::RichText::new(&formatted).monospace().weak());
        });
    });
    ui.spacing_mut().slider_width = ui.available_width() - 4.0;
    ui.add(egui::Slider::new(value, range).show_value(false))
        .on_hover_text(tooltip);
}

fn draw_spectrum_bars(ui: &mut egui::Ui, bands: &[f32; 32], width: f32, height: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(
        rect,
        6.0,
        egui::Color32::from_rgba_unmultiplied(0, 0, 0, 120),
    );
    let inner = rect.shrink(4.0);
    let spacing = 1.5;
    let bw = (inner.width() - spacing * 31.0) / 32.0;
    for (i, &lvl_raw) in bands.iter().enumerate() {
        let lvl = lvl_raw.clamp(0.0, 1.0);
        let bh = (lvl * inner.height()).max(2.0);
        let x = inner.left() + (i as f32) * (bw + spacing);
        let r = egui::Rect::from_min_size(egui::pos2(x, inner.bottom() - bh), egui::vec2(bw, bh));
        let hue = 0.08 + 0.55 * (i as f32 / 32.0);
        let col = hsv_to_color32(hue, 0.85, 0.45 + 0.55 * lvl);
        p.rect_filled(r, 1.0, col);
    }
}

fn hsv_to_color32(h: f32, s: f32, v: f32) -> egui::Color32 {
    let h = h.rem_euclid(1.0) * 6.0;
    let c = v * s;
    let x = c * (1.0 - ((h % 2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    egui::Color32::from_rgb(
        ((r + m) * 255.0) as u8,
        ((g + m) * 255.0) as u8,
        ((b + m) * 255.0) as u8,
    )
}
