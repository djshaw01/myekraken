use myekraken_core::{
    AudioFeatureFrame, RenderConfiguration, SHADER_FLAG_PALETTE_BAKED, ShaderRenderUniforms,
    ShaderWaveState, ShaderWaveformBuffer, StereoWaveformFrame, TranslationMap, WaveEffect,
    WaveSimulationState,
};

pub const VISUALIZER_WGSL: &str = include_str!("visualizer.wgsl");

/// Pixel budget for the non-retro simulation field (2560x1600, so the default 1280x800
/// window on a 2x Retina display stays native). Every effect samples the field in UV space
/// against the fixed 320x200 virtual grid and `present_kernel` upsamples it with the linear
/// sampler, so very large drawables (4K/5K/6K full screen) simulate at a capped resolution
/// instead of running compute passes on up to ~20 M texels per frame.
pub const MAX_SIMULATION_PIXELS: u64 = 2560 * 1600;

/// Whether a wave effect (by shader id) seeds in `wave_tiled_kernel`. Lissajous, Lightning
/// and Pyro scan many primitives per pixel, so they cull primitives per 8x8 tile in
/// workgroup memory; every other effect uses the barrier-free `wave_kernel`.
pub fn wave_uses_tiled_kernel(wave_shader_id: u32) -> bool {
    [
        WaveEffect::Lissajous,
        WaveEffect::Lightning,
        WaveEffect::Pyro,
    ]
    .iter()
    .any(|w| w.shader_id() == wave_shader_id)
}

/// WGSL entry point that seeds a wave effect (by shader id).
pub fn wave_entry_point(wave_shader_id: u32) -> &'static str {
    if wave_uses_tiled_kernel(wave_shader_id) {
        "wave_tiled_kernel"
    } else {
        "wave_kernel"
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RendererMetrics {
    pub fps: f64,
    pub drawable_width: u32,
    pub drawable_height: u32,
    pub sim_width: u32,
    pub sim_height: u32,
    pub frame: u64,
    pub waveform_sequence: u64,
}

struct SimBindGroups {
    /// Direct ping-pong `[0 -> 1, 1 -> 0]` (used by fused feedback+wave when `TranslationMap::None`).
    ping_pong: [wgpu::BindGroup; 2],
    /// Indexed by source texture: `[0 -> scratch(2), 1 -> scratch(2)]` (used by translate pass).
    to_scratch: [wgpu::BindGroup; 2],
    /// Indexed by `retained_out`: `[scratch(2) -> 0, scratch(2) -> 1]` (used by fused pass after translate).
    from_scratch: [wgpu::BindGroup; 2],
}

pub struct WgpuVisualizerRenderer {
    translate_pipeline: wgpu::ComputePipeline,
    wave_fused_pipeline: wgpu::ComputePipeline,
    wave_tiled_fused_pipeline: wgpu::ComputePipeline,
    present_pipeline: wgpu::ComputePipeline,

    common_bgl: wgpu::BindGroupLayout,
    scalar_io_bgl: wgpu::BindGroupLayout,
    wave_extra_bgl: wgpu::BindGroupLayout,
    present_io_bgl: wgpu::BindGroupLayout,

    /// `[0]` binds `linear_sampler` to `field_sampler` (smooth); `[1]` binds `nearest_sampler` (retro).
    common_bgs: [wgpu::BindGroup; 2],
    wave_extra_bg: wgpu::BindGroup,

    uniform_buf: wgpu::Buffer,
    waveform_buf: wgpu::Buffer,
    table_buf: wgpu::Buffer,
    wave_state_buf: wgpu::Buffer,
    palette_buf: wgpu::Buffer,

    sim_format: wgpu::TextureFormat,
    sim_textures: [wgpu::Texture; 3],
    sim_views: [wgpu::TextureView; 3],
    sim_bgs: SimBindGroups,
    present_texture: wgpu::Texture,
    present_view: wgpu::TextureView,
    present_bgs: [wgpu::BindGroup; 2],

    drawable_size: (u32, u32),
    sim_size: (u32, u32),
    current_retro_grid: bool,
    retained_index: usize,
    frame: u64,
    simulation_time: f64,
    waveform_peak_envelope: f32,
    wave_sim: WaveSimulationState,
    metrics: RendererMetrics,
    /// Last CPU-baked linear palette (and gamma bits) written to GPU; re-uploaded only on change.
    uploaded_palette_key: Option<([[f32; 4]; 256], u32)>,
    uploaded_table: Option<[f32; 256]>,
}

impl WgpuVisualizerRenderer {
    /// Checks whether `adapter` supports 16-bit single-channel `R16Float` storage + filterable
    /// textures (4x less simulation DRAM bandwidth than `Rgba16Float`).
    pub fn adapter_supports_r16f_storage(adapter: &wgpu::Adapter) -> bool {
        if !adapter
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
        {
            return false;
        }
        let feats = adapter.get_texture_format_features(wgpu::TextureFormat::R16Float);
        feats.allowed_usages.contains(
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
        ) && feats
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::FILTERABLE)
    }

    pub fn simulation_dimensions(width: u32, height: u32, retro_grid: bool) -> (u32, u32) {
        let w = width.max(1);
        let h = height.max(1);
        if !retro_grid {
            let pixels = (w as u64) * (h as u64);
            if pixels <= MAX_SIMULATION_PIXELS {
                return (w, h);
            }
            let scale = ((MAX_SIMULATION_PIXELS as f64) / (pixels as f64)).sqrt();
            let sim_w = ((w as f64) * scale).floor().max(1.0) as u32;
            let sim_h = ((h as f64) * scale).floor().max(1.0) as u32;
            return (sim_w, sim_h);
        }
        let aspect = (h as f64) / (w as f64);
        let sim_w = 400u32;
        let sim_h = ((sim_w as f64) * aspect).round().clamp(180.0, 320.0) as u32;
        (sim_w, sim_h)
    }

    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        retro_grid: bool,
    ) -> Self {
        let sim_format = if device
            .features()
            .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
        {
            wgpu::TextureFormat::R16Float
        } else {
            wgpu::TextureFormat::Rgba16Float
        };
        Self::new_with_sim_format(device, queue, width, height, retro_grid, sim_format)
    }

    pub fn new_with_sim_format(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        retro_grid: bool,
        sim_format: wgpu::TextureFormat,
    ) -> Self {
        let resolved_sim_format = if sim_format == wgpu::TextureFormat::R16Float
            && device
                .features()
                .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
        {
            wgpu::TextureFormat::R16Float
        } else {
            wgpu::TextureFormat::Rgba16Float
        };

        let wgsl_src: std::borrow::Cow<'static, str> =
            if resolved_sim_format == wgpu::TextureFormat::R16Float {
                std::borrow::Cow::Owned(VISUALIZER_WGSL.replace(
                    "output_scalar_tex: texture_storage_2d<rgba16float, write>",
                    "output_scalar_tex: texture_storage_2d<r16float, write>",
                ))
            } else {
                std::borrow::Cow::Borrowed(VISUALIZER_WGSL)
            };

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("myekraken_visualizer_wgsl"),
            source: wgpu::ShaderSource::Wgsl(wgsl_src),
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let common_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("common_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });

        let scalar_io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scalar_io_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: resolved_sim_format,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let wave_extra_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wave_extra_bgl"),
            entries: &[
                storage_read_entry(0),
                storage_read_entry(1),
                storage_read_entry(2),
            ],
        });

        let present_io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present_io_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                storage_read_entry(3),
            ],
        });

        let scalar_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scalar_pipeline_layout"),
            bind_group_layouts: &[&common_bgl, &scalar_io_bgl],
            push_constant_ranges: &[],
        });
        let wave_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wave_pipeline_layout"),
            bind_group_layouts: &[&common_bgl, &scalar_io_bgl, &wave_extra_bgl],
            push_constant_ranges: &[],
        });
        let present_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("present_pipeline_layout"),
            bind_group_layouts: &[&common_bgl, &present_io_bgl],
            push_constant_ranges: &[],
        });

        let translate_pipeline = make_pipeline(device, &shader, &scalar_layout, "translate_kernel");
        let wave_fused_pipeline =
            make_pipeline(device, &shader, &wave_layout, "wave_fused_kernel");
        let wave_tiled_fused_pipeline =
            make_pipeline(device, &shader, &wave_layout, "wave_tiled_fused_kernel");
        let present_pipeline = make_pipeline(device, &shader, &present_layout, "present_kernel");

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniform_buf"),
            size: std::mem::size_of::<ShaderRenderUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let waveform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("waveform_buf"),
            size: std::mem::size_of::<ShaderWaveformBuffer>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let table_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("table_buf"),
            size: (256 * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let wave_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wave_state_buf"),
            size: std::mem::size_of::<ShaderWaveState>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let palette_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("palette_buf"),
            size: (256 * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mk_common_bg = |label: &str, field_samp: &wgpu::Sampler| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &common_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(field_samp),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&nearest_sampler),
                    },
                ],
            })
        };
        let common_bgs = [
            mk_common_bg("common_bg_linear", &linear_sampler),
            mk_common_bg("common_bg_nearest", &nearest_sampler),
        ];

        let wave_extra_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("wave_extra_bg"),
            layout: &wave_extra_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: waveform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wave_state_buf.as_entire_binding(),
                },
            ],
        });

        let dw = width.max(1);
        let dh = height.max(1);
        let sim_size = Self::simulation_dimensions(dw, dh, retro_grid);
        let (sim_textures, sim_views) =
            create_sim_textures(device, sim_size.0, sim_size.1, resolved_sim_format);
        let (present_texture, present_view) = create_present_texture(device, dw, dh);
        let sim_bgs = build_sim_bind_groups(device, &scalar_io_bgl, &sim_views);
        let present_bgs = build_present_bind_groups(
            device,
            &present_io_bgl,
            &sim_views,
            &present_view,
            &palette_buf,
        );

        let renderer = Self {
            translate_pipeline,
            wave_fused_pipeline,
            wave_tiled_fused_pipeline,
            present_pipeline,
            common_bgl,
            scalar_io_bgl,
            wave_extra_bgl,
            present_io_bgl,
            common_bgs,
            wave_extra_bg,
            uniform_buf,
            waveform_buf,
            table_buf,
            wave_state_buf,
            palette_buf,
            sim_format: resolved_sim_format,
            sim_textures,
            sim_views,
            sim_bgs,
            present_texture,
            present_view,
            present_bgs,
            drawable_size: (dw, dh),
            sim_size,
            current_retro_grid: retro_grid,
            retained_index: 0,
            frame: 0,
            simulation_time: 0.0,
            waveform_peak_envelope: 0.12,
            wave_sim: WaveSimulationState::new(),
            metrics: RendererMetrics {
                drawable_width: dw,
                drawable_height: dh,
                sim_width: sim_size.0,
                sim_height: sim_size.1,
                ..Default::default()
            },
            uploaded_palette_key: None,
            uploaded_table: None,
        };
        renderer.clear_sim_textures(queue);
        renderer
    }

    pub fn sim_format(&self) -> wgpu::TextureFormat {
        self.sim_format
    }

    /// Returns the two ping-pong simulation views (`[0]`, `[1]`) for direct fused fragment presentation.
    pub fn sim_view(&self, idx: usize) -> &wgpu::TextureView {
        &self.sim_views[idx & 1]
    }

    /// Returns a linear `Rgba16Float` view of the present texture so `egui-wgpu`'s
    /// `gamma_from_linear_rgba` fragment shader reproduces exact sRGB palette colors
    /// across Metal, Direct3D 12, and Vulkan without `view_formats` format-casting.
    pub fn present_view(&self) -> &wgpu::TextureView {
        &self.present_view
    }

    pub fn present_texture(&self) -> &wgpu::Texture {
        &self.present_texture
    }

    pub fn metrics(&self) -> RendererMetrics {
        self.metrics
    }

    /// Resizes drawable/simulation textures if needed. Returns `true` when `present_view` changed.
    pub fn ensure_size(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        retro_grid: bool,
    ) -> bool {
        let (present_recreated, _sim_recreated) =
            self.ensure_size_detailed(device, queue, width, height, retro_grid);
        present_recreated
    }

    /// Resizes drawable/simulation textures if needed. Returns `(present_recreated, sim_recreated)`.
    pub fn ensure_size_detailed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        retro_grid: bool,
    ) -> (bool, bool) {
        let dw = width.max(1);
        let dh = height.max(1);
        let target_sim = Self::simulation_dimensions(dw, dh, retro_grid);
        let need_present_resize = (dw, dh) != self.drawable_size;
        let need_sim_resize = target_sim != self.sim_size || retro_grid != self.current_retro_grid;

        // Wait for any in-flight GPU / software-WARP work referencing the old textures
        // before dropping and recreating them (prevents use-after-free faults in d3d10warp.dll
        // during rapid window drags or retro-grid toggles).
        if need_present_resize || need_sim_resize {
            device.poll(wgpu::Maintain::Wait);
        }

        let mut present_recreated = false;
        let mut sim_recreated = false;
        if need_present_resize {
            let (tex, view) = create_present_texture(device, dw, dh);
            self.present_texture = tex;
            self.present_view = view;
            self.drawable_size = (dw, dh);
            present_recreated = true;
        }
        if need_sim_resize {
            let (textures, views) =
                create_sim_textures(device, target_sim.0, target_sim.1, self.sim_format);
            self.sim_textures = textures;
            self.sim_views = views;
            self.sim_bgs = build_sim_bind_groups(device, &self.scalar_io_bgl, &self.sim_views);
            self.sim_size = target_sim;
            self.current_retro_grid = retro_grid;
            self.retained_index = 0;
            self.clear_sim_textures(queue);
            sim_recreated = true;
        }
        if need_present_resize || need_sim_resize {
            self.present_bgs = build_present_bind_groups(
                device,
                &self.present_io_bgl,
                &self.sim_views,
                &self.present_view,
                &self.palette_buf,
            );
        }
        self.metrics.drawable_width = dw;
        self.metrics.drawable_height = dh;
        self.metrics.sim_width = self.sim_size.0;
        self.metrics.sim_height = self.sim_size.1;
        (present_recreated, sim_recreated)
    }

    /// Encodes only the simulation passes (`translate` if enabled + fused `feedback+wave`) into
    /// `encoder`, skipping `present_kernel` so mobile/TV callers can fuse palette lookup and
    /// display transform directly into the swapchain fragment pass in a single `queue.submit()`.
    ///
    /// Returns `(sim_recreated, output_sim_index, palette_shift)`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_sim_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &RenderConfiguration,
        retro_grid: bool,
        features: &AudioFeatureFrame,
        waveform: &StereoWaveformFrame,
        raw_dt: f32,
    ) -> (bool, usize, u32) {
        let (_present_recreated, sim_recreated) = self.ensure_size_detailed(
            device,
            queue,
            self.drawable_size.0,
            self.drawable_size.1,
            retro_grid,
        );
        let (out_idx, palette_shift) = self.encode_sim_passes(
            encoder,
            queue,
            config,
            retro_grid,
            features,
            waveform,
            raw_dt,
            false,
        );
        (sim_recreated, out_idx, palette_shift)
    }

    /// Executes the full Cthugha compute pipeline (fused feedback+wave + CPU-baked palette present)
    /// and submits it to `queue`.
    pub fn render_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &RenderConfiguration,
        features: &AudioFeatureFrame,
        waveform: &StereoWaveformFrame,
        raw_dt: f32,
    ) -> bool {
        let (present_recreated, _sim_recreated) = self.ensure_size_detailed(
            device,
            queue,
            self.drawable_size.0,
            self.drawable_size.1,
            config.retro_grid,
        );

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("myekraken_frame_encoder"),
        });

        let (retained_out, _palette_shift) = self.encode_sim_passes(
            &mut encoder,
            queue,
            config,
            config.retro_grid,
            features,
            waveform,
            raw_dt,
            true,
        );

        let (dw, dh) = self.drawable_size;
        let common_bg = &self.common_bgs[usize::from(config.retro_grid)];
        dispatch_2d(
            &mut encoder,
            &self.present_pipeline,
            &[common_bg, &self.present_bgs[retained_out]],
            dw,
            dh,
        );

        queue.submit(Some(encoder.finish()));
        present_recreated
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_sim_passes(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        config: &RenderConfiguration,
        retro_grid: bool,
        features: &AudioFeatureFrame,
        waveform: &StereoWaveformFrame,
        raw_dt: f32,
        upload_baked_palette: bool,
    ) -> (usize, u32) {
        let clamped_dt = if raw_dt.is_finite() {
            raw_dt.clamp(1.0 / 240.0, 0.05)
        } else {
            1.0 / 60.0
        };
        let measured_dt = if raw_dt.is_finite() && raw_dt > 0.0 {
            raw_dt.clamp(1.0 / 1000.0, 10.0)
        } else {
            clamped_dt
        };
        let inst_fps = 1.0 / (measured_dt as f64);
        self.metrics.fps = if self.metrics.fps == 0.0 {
            inst_fps
        } else {
            self.metrics.fps * 0.85 + inst_fps * 0.15
        };

        let speed_mult = config.parameters.speed_multiplier();
        let scaled_dt = clamped_dt * speed_mult;
        self.simulation_time += (scaled_dt as f64) * 60.0;

        // Refresh-rate-compensated shader speed (matches 60 Hz reference pacing on 120/144/240 Hz displays).
        let effective_speed = speed_mult * (clamped_dt * 60.0);

        let normalized_wave = self.auto_gain_normalize(waveform, clamped_dt);
        self.wave_sim.step(
            self.frame,
            scaled_dt,
            &normalized_wave,
            features,
            &config.parameters,
        );

        let mut uniforms = ShaderRenderUniforms::from_config_f64(
            config,
            self.frame,
            self.drawable_size.0,
            self.drawable_size.1,
            features,
            waveform.sequence,
            Some(self.simulation_time),
            Some(effective_speed),
        );
        if retro_grid {
            uniforms.render_flags |= myekraken_core::SHADER_FLAG_RETRO_GRID;
        } else {
            uniforms.render_flags &= !myekraken_core::SHADER_FLAG_RETRO_GRID;
        }
        if upload_baked_palette {
            uniforms.render_flags |= SHADER_FLAG_PALETTE_BAKED;
        }

        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        queue.write_buffer(
            &self.waveform_buf,
            0,
            bytemuck::bytes_of(&normalized_wave.buffer),
        );
        if self.uploaded_table.as_ref() != Some(&config.intensity_table_values) {
            queue.write_buffer(
                &self.table_buf,
                0,
                bytemuck::cast_slice(&config.intensity_table_values),
            );
            self.uploaded_table = Some(config.intensity_table_values);
        }

        let mut wave_state = self.wave_sim.shader_state();
        wave_state.populate_precomp(&normalized_wave.buffer, &uniforms);
        queue.write_buffer(&self.wave_state_buf, 0, bytemuck::bytes_of(&wave_state));

        if upload_baked_palette {
            let raw_palette: [[f32; 4]; 256] = std::array::from_fn(|i| {
                let s = config.palette_stops[i];
                [s.red, s.green, s.blue, s.alpha]
            });
            let gamma = uniforms.gamma.clamp(0.25, 4.0);
            let key = (raw_palette, gamma.to_bits());
            if self.uploaded_palette_key.as_ref() != Some(&key) {
                let baked: [[f32; 4]; 256] = std::array::from_fn(|i| {
                    let c = raw_palette[i];
                    [
                        linear_from_srgb_channel(c[0].max(0.0).powf(gamma).clamp(0.0, 1.0)),
                        linear_from_srgb_channel(c[1].max(0.0).powf(gamma).clamp(0.0, 1.0)),
                        linear_from_srgb_channel(c[2].max(0.0).powf(gamma).clamp(0.0, 1.0)),
                        c[3],
                    ]
                });
                queue.write_buffer(&self.palette_buf, 0, bytemuck::cast_slice(&baked));
                self.uploaded_palette_key = Some(key);
            }
        }

        let retained_in = self.retained_index;
        let retained_out = self.retained_index ^ 1;
        let (sw, sh) = self.sim_size;
        let common_bg = &self.common_bgs[usize::from(retro_grid)];

        let wave_pipeline = if wave_uses_tiled_kernel(config.wave_effect.shader_id()) {
            &self.wave_tiled_fused_pipeline
        } else {
            &self.wave_fused_pipeline
        };

        if config.translation_map != TranslationMap::None {
            // 2-pass sim: translate (retained_in -> scratch) -> fused feedback+wave (scratch -> retained_out).
            dispatch_2d(
                encoder,
                &self.translate_pipeline,
                &[common_bg, &self.sim_bgs.to_scratch[retained_in]],
                sw,
                sh,
            );
            dispatch_2d(
                encoder,
                wave_pipeline,
                &[
                    common_bg,
                    &self.sim_bgs.from_scratch[retained_out],
                    &self.wave_extra_bg,
                ],
                sw,
                sh,
            );
        } else {
            // 1-pass sim: fused feedback+wave directly (retained_in -> retained_out).
            dispatch_2d(
                encoder,
                wave_pipeline,
                &[
                    common_bg,
                    &self.sim_bgs.ping_pong[retained_in],
                    &self.wave_extra_bg,
                ],
                sw,
                sh,
            );
        }

        self.retained_index = retained_out;
        self.frame = self.frame.wrapping_add(1);
        self.metrics.frame = self.frame;
        self.metrics.waveform_sequence = waveform.sequence;
        (retained_out, uniforms.palette_shift)
    }

    fn clear_sim_textures(&self, queue: &wgpu::Queue) {
        let (w, h) = self.sim_size;
        let bpp: u32 = if self.sim_format == wgpu::TextureFormat::R16Float {
            2
        } else {
            8
        };
        let zeros = vec![0u8; (w * h * bpp) as usize];
        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * bpp),
            rows_per_image: Some(h),
        };
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        for tex in &self.sim_textures {
            queue.write_texture(tex.as_image_copy(), &zeros, layout, extent);
        }
    }

    fn auto_gain_normalize(&mut self, waveform: &StereoWaveformFrame, dt: f32) -> StereoWaveformFrame {
        let mut frame_peak = 0.0_f32;
        for &s in &waveform.buffer.left {
            frame_peak = frame_peak.max(s.abs());
        }
        for &s in &waveform.buffer.right {
            frame_peak = frame_peak.max(s.abs());
        }
        let release = (-dt / 1.4).exp();
        let noise_gate = 0.0018_f32;
        if frame_peak >= noise_gate {
            self.waveform_peak_envelope = frame_peak.max(self.waveform_peak_envelope * release);
        } else {
            self.waveform_peak_envelope = 0.04_f32.max(self.waveform_peak_envelope * release);
            return StereoWaveformFrame {
                buffer: ShaderWaveformBuffer::default(),
                sample_rate: waveform.sample_rate,
                host_time: waveform.host_time,
                sequence: waveform.sequence,
                discontinuity_sequence: waveform.discontinuity_sequence,
            };
        }
        let gain = (0.86 / self.waveform_peak_envelope.max(0.04)).min(14.0);
        let mut out = *waveform;
        for s in &mut out.buffer.left {
            *s = (*s * gain).tanh();
        }
        for s in &mut out.buffer.right {
            *s = (*s * gain).tanh();
        }
        out
    }

    pub fn common_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.common_bgl
    }
    pub fn scalar_io_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.scalar_io_bgl
    }
    pub fn wave_extra_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.wave_extra_bgl
    }
    pub fn present_io_bgl(&self) -> &wgpu::BindGroupLayout {
        &self.present_io_bgl
    }
}

#[inline]
fn linear_from_srgb_channel(srgb: f32) -> f32 {
    if srgb < 0.04045 {
        srgb / 12.92
    } else {
        ((srgb + 0.055) / 1.055).powf(2.4)
    }
}

fn storage_read_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        },
        cache: None,
    })
}

fn create_sim_textures(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> ([wgpu::Texture; 3], [wgpu::TextureView; 3]) {
    let textures = std::array::from_fn(|i| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(match i {
                0 => "sim_tex_a",
                1 => "sim_tex_b",
                _ => "sim_tex_scratch",
            }),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    });
    let views = std::array::from_fn(|i| textures[i].create_view(&Default::default()));
    (textures, views)
}

fn create_present_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("present_rgba_tex"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("present_rgba_view"),
        ..Default::default()
    });
    (tex, view)
}

fn build_sim_bind_groups(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sim_views: &[wgpu::TextureView; 3],
) -> SimBindGroups {
    let mk = |in_idx: usize, out_idx: usize| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scalar_io_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&sim_views[in_idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&sim_views[out_idx]),
                },
            ],
        })
    };
    SimBindGroups {
        ping_pong: [mk(0, 1), mk(1, 0)],
        to_scratch: [mk(0, 2), mk(1, 2)],
        from_scratch: [mk(2, 0), mk(2, 1)],
    }
}

fn build_present_bind_groups(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sim_views: &[wgpu::TextureView; 3],
    present_view: &wgpu::TextureView,
    palette_buf: &wgpu::Buffer,
) -> [wgpu::BindGroup; 2] {
    std::array::from_fn(|idx| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("present_io_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&sim_views[idx]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(present_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: palette_buf.as_entire_binding(),
                },
            ],
        })
    })
}

fn dispatch_2d(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bind_groups: &[&wgpu::BindGroup],
    width: u32,
    height: u32,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(pipeline);
    for (idx, bg) in bind_groups.iter().enumerate() {
        pass.set_bind_group(idx as u32, *bg, &[]);
    }
    pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
}
