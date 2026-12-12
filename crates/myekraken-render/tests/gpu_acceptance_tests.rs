use half::f16;
use myekraken_core::*;
use myekraken_render::{VISUALIZER_WGSL, WgpuVisualizerRenderer, wave_uses_tiled_kernel};
use std::collections::{HashMap, HashSet};

struct GpuHarness {
    device: wgpu::Device,
    queue: wgpu::Queue,
    translate: wgpu::ComputePipeline,
    feedback: wgpu::ComputePipeline,
    wave: wgpu::ComputePipeline,
    wave_tiled: wgpu::ComputePipeline,
    present: wgpu::ComputePipeline,
    common_bgl: wgpu::BindGroupLayout,
    scalar_io_bgl: wgpu::BindGroupLayout,
    wave_extra_bgl: wgpu::BindGroupLayout,
    present_io_bgl: wgpu::BindGroupLayout,
    linear_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,
    width: u32,
    height: u32,
}

impl GpuHarness {
    fn new(width: u32, height: u32) -> Self {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .expect("GPU adapter required for headless wgpu tests");
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor::default(),
            None,
        ))
        .expect("Failed to open wgpu device");

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("test_wgsl"),
            source: wgpu::ShaderSource::Wgsl(VISUALIZER_WGSL.into()),
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let common_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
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
            label: None,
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
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let storage_ro = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let wave_extra_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[storage_ro(0), storage_ro(1), storage_ro(2)],
        });
        let present_io_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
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
                storage_ro(3),
            ],
        });

        let scalar_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&common_bgl, &scalar_io_bgl],
            push_constant_ranges: &[],
        });
        let wave_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&common_bgl, &scalar_io_bgl, &wave_extra_bgl],
            push_constant_ranges: &[],
        });
        let present_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&common_bgl, &present_io_bgl],
            push_constant_ranges: &[],
        });

        let mk = |layout: &wgpu::PipelineLayout, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        Self {
            translate: mk(&scalar_layout, "translate_kernel"),
            feedback: mk(&scalar_layout, "feedback_kernel"),
            wave: mk(&wave_layout, "wave_kernel"),
            wave_tiled: mk(&wave_layout, "wave_tiled_kernel"),
            present: mk(&present_layout, "present_kernel"),
            device,
            queue,
            common_bgl,
            scalar_io_bgl,
            wave_extra_bgl,
            present_io_bgl,
            linear_sampler,
            nearest_sampler,
            width,
            height,
        }
    }

    fn make_scalar_tex(&self, w: u32, h: u32, fill: Option<&[f32]>) -> wgpu::Texture {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        if let Some(vals) = fill {
            let mut packed = Vec::with_capacity((w * h * 4) as usize);
            for &v in vals {
                packed.push(f16::from_f32(v).to_bits());
                packed.push(0u16);
                packed.push(0u16);
                packed.push(f16::from_f32(1.0).to_bits());
            }
            self.queue.write_texture(
                tex.as_image_copy(),
                bytemuck::cast_slice(&packed),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 8),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
        tex
    }

    fn make_rgba_tex(&self) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    fn read_scalar(&self, tex: &wgpu::Texture) -> Vec<f32> {
        let w = tex.width();
        let h = tex.height();
        let unpadded = w * 8;
        let padded = unpadded.div_ceil(256) * 256;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(enc.finish()));
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        let mapped = slice.get_mapped_range();
        let mut out = Vec::with_capacity((w * h) as usize);
        for row in 0..h {
            let row_bytes = &mapped[(row * padded) as usize..((row * padded) + unpadded) as usize];
            let words: &[u16] = bytemuck::cast_slice(row_bytes);
            for x in 0..w as usize {
                out.push(f16::from_bits(words[x * 4]).to_f32());
            }
        }
        out
    }

    fn read_rgba(&self, tex: &wgpu::Texture) -> Vec<[f32; 4]> {
        fn srgb_from_linear(c: f32) -> f32 {
            let c = c.clamp(0.0, 1.0);
            if c < 0.0031308 {
                c * 12.92
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            }
        }
        let w = tex.width();
        let h = tex.height();
        let unpadded = w * 8;
        let padded = unpadded.div_ceil(256) * 256;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(enc.finish()));
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        let mapped = slice.get_mapped_range();
        let mut out = Vec::with_capacity((w * h) as usize);
        for row in 0..h {
            let row_bytes = &mapped[(row * padded) as usize..((row * padded) + unpadded) as usize];
            let words: &[u16] = bytemuck::cast_slice(row_bytes);
            for px in words.chunks_exact(4) {
                out.push([
                    srgb_from_linear(f16::from_bits(px[0]).to_f32()),
                    srgb_from_linear(f16::from_bits(px[1]).to_f32()),
                    srgb_from_linear(f16::from_bits(px[2]).to_f32()),
                    f16::from_bits(px[3]).to_f32(),
                ]);
            }
        }
        out
    }

    fn make_buf(&self, usage: wgpu::BufferUsages, bytes: &[u8]) -> wgpu::Buffer {
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buf, 0, bytes);
        buf
    }

    fn common_bg(&self, u: &ShaderRenderUniforms) -> wgpu::BindGroup {
        let derived = u.with_derived();
        let u_buf = self.make_buf(wgpu::BufferUsages::UNIFORM, bytemuck::bytes_of(&derived));
        let field_sampler = if (derived.render_flags & myekraken_core::SHADER_FLAG_RETRO_GRID) != 0
        {
            &self.nearest_sampler
        } else {
            &self.linear_sampler
        };
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.common_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(field_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                },
            ],
        })
    }

    fn dispatch_scalar(
        &self,
        pipe: &wgpu::ComputePipeline,
        u: &ShaderRenderUniforms,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
    ) {
        let cbg = self.common_bg(u);
        let iv = input.create_view(&Default::default());
        let ov = output.create_view(&Default::default());
        let io = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.scalar_io_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&iv),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ov),
                },
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &cbg, &[]);
            pass.set_bind_group(1, &io, &[]);
            pass.dispatch_workgroups(output.width().div_ceil(8), output.height().div_ceil(8), 1);
        }
        self.queue.submit(Some(enc.finish()));
    }

    fn dispatch_wave(
        &self,
        u: &ShaderRenderUniforms,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        wf: &ShaderWaveformBuffer,
        table: &[f32; 256],
        state: &ShaderWaveState,
    ) {
        let cbg = self.common_bg(u);
        let iv = input.create_view(&Default::default());
        let ov = output.create_view(&Default::default());
        let io = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.scalar_io_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&iv),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ov),
                },
            ],
        });
        let derived = u.with_derived();
        let mut precomp_state = *state;
        precomp_state.populate_precomp(wf, &derived);
        let wf_b = self.make_buf(wgpu::BufferUsages::STORAGE, bytemuck::bytes_of(wf));
        let tb_b = self.make_buf(wgpu::BufferUsages::STORAGE, bytemuck::cast_slice(table));
        let st_b = self.make_buf(
            wgpu::BufferUsages::STORAGE,
            bytemuck::bytes_of(&precomp_state),
        );
        let extra = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.wave_extra_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wf_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tb_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: st_b.as_entire_binding(),
                },
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let pipeline = if wave_uses_tiled_kernel(u.wave_id) {
                &self.wave_tiled
            } else {
                &self.wave
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &cbg, &[]);
            pass.set_bind_group(1, &io, &[]);
            pass.set_bind_group(2, &extra, &[]);
            pass.dispatch_workgroups(output.width().div_ceil(8), output.height().div_ceil(8), 1);
        }
        self.queue.submit(Some(enc.finish()));
    }

    fn dispatch_present(
        &self,
        u: &ShaderRenderUniforms,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        palette: Palette,
    ) {
        let cbg = self.common_bg(u);
        let iv = input.create_view(&Default::default());
        let ov = output.create_view(&Default::default());
        let stops = PaletteLibrary::stops(palette);
        let rgba: [[f32; 4]; 256] =
            std::array::from_fn(|i| [stops[i].red, stops[i].green, stops[i].blue, stops[i].alpha]);
        let pal_b = self.make_buf(wgpu::BufferUsages::STORAGE, bytemuck::cast_slice(&rgba));
        let io = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.present_io_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&iv),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&ov),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pal_b.as_entire_binding(),
                },
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.present);
            pass.set_bind_group(0, &cbg, &[]);
            pass.set_bind_group(1, &io, &[]);
            pass.dispatch_workgroups(output.width().div_ceil(8), output.height().div_ceil(8), 1);
        }
        self.queue.submit(Some(enc.finish()));
    }

    fn make_asymmetric_pattern(&self) -> Vec<f32> {
        let mut vals = vec![0.0_f32; (self.width * self.height) as usize];
        for y in 0..self.height {
            for x in 0..self.width {
                let u = x as f32 / (self.width - 1) as f32;
                let v = y as f32 / (self.height - 1) as f32;
                let dx = u - 0.37;
                let dy = v - 0.63;
                let blob = (-(dx * dx + dy * dy) * 28.0).exp();
                let stripe = 0.35 * (0.5 + 0.5 * (u * 11.0 + v * 5.0).sin());
                let grad = 0.25 * u + 0.15 * (1.0 - v);
                vals[(y * self.width + x) as usize] = (blob * 0.75 + stripe * 0.35 + grad).clamp(0.0, 1.0);
            }
        }
        vals
    }

    fn make_waveform(&self) -> StereoWaveformFrame {
        let mut wf = StereoWaveformFrame {
            sequence: 1,
            host_time: 1,
            ..Default::default()
        };
        for i in 0..SHADER_WAVEFORM_SAMPLES {
            let t = i as f32 / SHADER_WAVEFORM_SAMPLES as f32;
            wf.buffer.left[i] =
                (t * std::f32::consts::TAU * 2.0).sin() * 0.72 + (t * std::f32::consts::TAU * 7.0).sin() * 0.18;
            wf.buffer.right[i] =
                (t * std::f32::consts::TAU * 3.0).cos() * 0.68 - (t * std::f32::consts::TAU * 5.0).sin() * 0.20;
        }
        wf
    }

    fn default_uniforms(&self) -> ShaderRenderUniforms {
        ShaderRenderUniforms {
            frame_lo: 12,
            waveform_seq_lo: 1,
            viewport_width: self.width,
            viewport_height: self.height,
            wave_id: WaveEffect::Waveform.shader_id(),
            feedback_id: FeedbackEffect::FlameUp.shader_id(),
            translation_id: TranslationMap::None.shader_id(),
            display_id: DisplayTransform::Upwards.shader_id(),
            table_id: ColorTable::Identity.shader_id(),
            palette_id: Palette::Fire.shader_id(),
            palette_modulation: 0,
            render_flags: 0,
            intensity: 0.85,
            warp: 0.50,
            rotation: 0.50,
            diffusion: 0.35,
            decay: 0.90,
            symmetry: 0.0,
            rms: 0.55,
            peak: 0.72,
            bass: 0.60,
            mid: 0.52,
            treble: 0.48,
            flux: 0.50,
            transient: 0.68,
            center_x: 0.5,
            center_y: 0.5,
            audio_influence: 1.0,
            speed: 1.0,
            sim_time: 12.0,
            ..Default::default()
        }
    }
}

fn mad(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
        / a.len() as f32
}

fn mad_rgba(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| ((x[0] - y[0]).abs() + (x[1] - y[1]).abs() + (x[2] - y[2]).abs()) / 3.0)
        .sum::<f32>()
        / a.len() as f32
}

#[test]
fn all_10_feedback_effects_are_finite_and_pairwise_distinct() {
    let h = GpuHarness::new(64, 64);
    let seed = h.make_asymmetric_pattern();
    let mut outputs: HashMap<FeedbackEffect, Vec<f32>> = HashMap::new();

    for &mode in FeedbackEffect::ALL {
        let ping = h.make_scalar_tex(64, 64, Some(&seed));
        let pong = h.make_scalar_tex(64, 64, Some(&vec![0.0; 64 * 64]));
        let pair = [&ping, &pong];
        for frame in 0..8 {
            let mut u = h.default_uniforms();
            u.frame_lo = frame + 1;
            u.sim_time = (frame + 1) as f32;
            u.feedback_id = mode.shader_id();
            h.dispatch_scalar(&h.feedback, &u, pair[(frame & 1) as usize], pair[((frame & 1) ^ 1) as usize]);
        }
        let px = h.read_scalar(&ping);
        assert!(px.iter().all(|&v| v.is_finite() && (0.0..=1.001).contains(&v)));
        assert!(px.iter().sum::<f32>() > 0.1, "{mode:?} vanished");
        outputs.insert(mode, px);
    }

    for i in 0..FeedbackEffect::ALL.len() {
        for j in (i + 1)..FeedbackEffect::ALL.len() {
            let d = mad(&outputs[&FeedbackEffect::ALL[i]], &outputs[&FeedbackEffect::ALL[j]]);
            assert!(d > 0.002, "{:?} vs {:?} MAD={d}", FeedbackEffect::ALL[i], FeedbackEffect::ALL[j]);
        }
    }
}

#[test]
fn all_12_wave_effects_are_finite_non_empty_and_pairwise_distinct() {
    let h = GpuHarness::new(64, 64);
    let wf = h.make_waveform();
    let table = IntensityTableLibrary::values(ColorTable::Identity);
    let mut sim = WaveSimulationState::new();
    let features = AudioFeatureFrame {
        sequence: 10,
        host_time: 100,
        sample_rate: 48_000.0,
        bands: [0.0; 32],
        rms: 0.60,
        peak: 0.80,
        bass: 0.65,
        mid: 0.55,
        treble: 0.50,
        flux: 0.58,
        transient: 0.72,
    };
    let params = VisualParameters {
        intensity: 0.85,
        warp: 0.50,
        diffusion: 0.35,
        decay: 0.90,
        ..Default::default()
    };
    for f in 0..24 {
        sim.step(f, 1.0 / 60.0, &wf, &features, &params);
    }
    let state = sim.shader_state();
    let zero = h.make_scalar_tex(64, 64, Some(&vec![0.0; 64 * 64]));
    let out = h.make_scalar_tex(64, 64, None);
    let mut outputs: HashMap<WaveEffect, Vec<f32>> = HashMap::new();

    for &mode in WaveEffect::ALL {
        let mut u = h.default_uniforms();
        u.frame_lo = 24;
        u.sim_time = 24.0;
        u.wave_id = mode.shader_id();
        h.dispatch_wave(&u, &zero, &out, &wf.buffer, &table, &state);
        let px = h.read_scalar(&out);
        assert!(px.iter().all(|&v| v.is_finite() && (0.0..=1.001).contains(&v)));
        assert!(px.iter().sum::<f32>() > 1.0, "{mode:?} empty");
        outputs.insert(mode, px);
    }

    for i in 0..WaveEffect::ALL.len() {
        for j in (i + 1)..WaveEffect::ALL.len() {
            let d = mad(&outputs[&WaveEffect::ALL[i]], &outputs[&WaveEffect::ALL[j]]);
            assert!(d > 0.002, "{:?} vs {:?} MAD={d}", WaveEffect::ALL[i], WaveEffect::ALL[j]);
        }
    }
}

#[test]
fn all_7_translations_9_displays_6_tables_and_12_palettes_verified() {
    let h = GpuHarness::new(64, 64);
    let pattern = h.make_asymmetric_pattern();
    let src = h.make_scalar_tex(64, 64, Some(&pattern));
    let dst = h.make_scalar_tex(64, 64, None);

    // Translations
    let mut t_out = HashMap::new();
    for &mode in TranslationMap::ALL {
        let mut u = h.default_uniforms();
        u.frame_lo = 15;
        u.sim_time = 15.0;
        u.translation_id = mode.shader_id();
        h.dispatch_scalar(&h.translate, &u, &src, &dst);
        t_out.insert(mode, h.read_scalar(&dst));
    }
    assert!(mad(&t_out[&TranslationMap::None], &pattern) < 0.002);
    for i in 0..TranslationMap::ALL.len() {
        for j in (i + 1)..TranslationMap::ALL.len() {
            assert!(mad(&t_out[&TranslationMap::ALL[i]], &t_out[&TranslationMap::ALL[j]]) > 0.001);
        }
    }

    // Displays + mirror symmetry
    let rgba = h.make_rgba_tex();
    let mut d_out = HashMap::new();
    for &mode in DisplayTransform::ALL {
        let mut u = h.default_uniforms();
        u.display_id = mode.shader_id();
        h.dispatch_present(&u, &src, &rgba, Palette::Fire);
        d_out.insert(mode, h.read_rgba(&rgba));
    }
    for i in 0..DisplayTransform::ALL.len() {
        for j in (i + 1)..DisplayTransform::ALL.len() {
            assert!(mad_rgba(&d_out[&DisplayTransform::ALL[i]], &d_out[&DisplayTransform::ALL[j]]) > 0.003);
        }
    }
    for mode in [
        DisplayTransform::HorizontalSplitOut,
        DisplayTransform::HorizontalSplitIn,
        DisplayTransform::Kaleidoscope,
        DisplayTransform::Kaleidoscope90,
    ] {
        let img = &d_out[&mode];
        let mut err = 0.0;
        for y in 0..64 {
            for x in 0..32 {
                let l = img[y * 64 + x];
                let r = img[y * 64 + (63 - x)];
                err += ((l[0] - r[0]).abs() + (l[1] - r[1]).abs() + (l[2] - r[2]).abs()) / 3.0;
            }
        }
        assert!(err / (64.0 * 32.0) < 0.015, "{mode:?} horizontal mirror err");
    }
    for mode in [
        DisplayTransform::Kaleidoscope,
        DisplayTransform::Kaleidoscope90,
        DisplayTransform::VerticalSplitOut,
    ] {
        let img = &d_out[&mode];
        let mut err = 0.0;
        for y in 0..32 {
            for x in 0..64 {
                let t = img[y * 64 + x];
                let b = img[(63 - y) * 64 + x];
                err += ((t[0] - b[0]).abs() + (t[1] - b[1]).abs() + (t[2] - b[2]).abs()) / 3.0;
            }
        }
        assert!(err / (32.0 * 64.0) < 0.015, "{mode:?} vertical mirror err");
    }

    // Color tables keep unseeded background black & are distinct
    let wf = h.make_waveform();
    let state = WaveSimulationState::new().shader_state();
    let zero = h.make_scalar_tex(64, 64, Some(&vec![0.0; 64 * 64]));
    let mut c_out = HashMap::new();
    for &table in ColorTable::ALL {
        let mut u = h.default_uniforms();
        u.wave_id = WaveEffect::Spikes.shader_id();
        u.table_id = table.shader_id();
        let vals = IntensityTableLibrary::values(table);
        h.dispatch_wave(&u, &zero, &dst, &wf.buffer, &vals, &state);
        h.dispatch_present(&u, &dst, &rgba, Palette::Fire);
        let px = h.read_rgba(&rgba);
        assert!(px[0][0] < 0.01 && px[0][1] < 0.01 && px[0][2] < 0.01);
        c_out.insert(table, px);
    }
    for i in 0..ColorTable::ALL.len() {
        for j in (i + 1)..ColorTable::ALL.len() {
            assert!(mad_rgba(&c_out[&ColorTable::ALL[i]], &c_out[&ColorTable::ALL[j]]) > 0.001);
        }
    }

    // All 12 palettes: black index 0, smooth ramps on monotonic palettes, pairwise distinct, black-preserving modulation
    let banded: HashSet<Palette> = [Palette::Metallic, Palette::OilSlick].into_iter().collect();
    let mut ramp = vec![0.0_f32; 64 * 64];
    for y in 0..64 {
        for x in 0..64 {
            ramp[y * 64 + x] = if x < 4 { 0.0 } else { (x - 4) as f32 / 59.0 };
        }
    }
    let ramp_tex = h.make_scalar_tex(64, 64, Some(&ramp));
    let mut p_out = HashMap::new();
    for &pal in Palette::ALL {
        let stops = PaletteLibrary::stops(pal);
        assert_eq!(stops[0], RGBAStop::BLACK);
        if !banded.contains(&pal) {
            let mut max_step = 0.0_f32;
            for i in 0..255 {
                let dr = (stops[i + 1].red - stops[i].red).abs();
                let dg = (stops[i + 1].green - stops[i].green).abs();
                let db = (stops[i + 1].blue - stops[i].blue).abs();
                max_step = max_step.max(dr.max(dg.max(db)));
            }
            assert!(max_step < 0.08, "{pal:?} max_step={max_step}");
        }
        let u = h.default_uniforms();
        h.dispatch_present(&u, &ramp_tex, &rgba, pal);
        let px = h.read_rgba(&rgba);
        assert!(px[0][0] < 0.01 && px[0][1] < 0.01 && px[0][2] < 0.01);
        p_out.insert(pal, px);
    }
    for i in 0..Palette::ALL.len() {
        for j in (i + 1)..Palette::ALL.len() {
            assert!(mad_rgba(&p_out[&Palette::ALL[i]], &p_out[&Palette::ALL[j]]) > 0.02);
        }
    }
    let mut mod_u = h.default_uniforms();
    mod_u.frame_lo = 40;
    mod_u.sim_time = 40.0;
    mod_u.palette_modulation = 1;
    h.dispatch_present(&mod_u, &ramp_tex, &rgba, Palette::Fire);
    let mod_px = h.read_rgba(&rgba);
    assert!(mod_px[0][0] < 0.01 && mod_px[0][1] < 0.01 && mod_px[0][2] < 0.01);
    assert!(mad_rgba(&p_out[&Palette::Fire], &mod_px) > 0.02);
}

#[test]
fn classic_overwrite_retro_grid_advection_and_controls_verified() {
    let h = GpuHarness::new(64, 64);
    let wf = h.make_waveform();
    let inv = IntensityTableLibrary::values(ColorTable::Inverse);
    let state = WaveSimulationState::new().shader_state();
    let bright = h.make_scalar_tex(64, 64, Some(&vec![0.95; 64 * 64]));
    let add_out = h.make_scalar_tex(64, 64, None);
    let ov_out = h.make_scalar_tex(64, 64, None);

    let mut add_u = h.default_uniforms();
    add_u.wave_id = WaveEffect::Spikes.shader_id();
    let mut ov_u = add_u;
    ov_u.render_flags = SHADER_FLAG_OVERWRITE_SEED;
    h.dispatch_wave(&add_u, &bright, &add_out, &wf.buffer, &inv, &state);
    h.dispatch_wave(&ov_u, &bright, &ov_out, &wf.buffer, &inv, &state);
    let min_add = h.read_scalar(&add_out).into_iter().fold(1.0_f32, f32::min);
    let min_ov = h.read_scalar(&ov_out).into_iter().fold(1.0_f32, f32::min);
    assert!(min_add >= 0.94);
    assert!(min_ov < 0.70);

    // Retro nearest upscaling vs linear upscaling (16x16 -> 64x64)
    let mut low_vals = vec![0.0_f32; 16 * 16];
    for y in 0..16 {
        for x in 0..16 {
            low_vals[y * 16 + x] = if (x + y) % 2 == 0 { 0.95 } else { 0.10 };
        }
    }
    let low_tex = h.make_scalar_tex(16, 16, Some(&low_vals));
    let smooth_rgba = h.make_rgba_tex();
    let retro_rgba = h.make_rgba_tex();
    let u_smooth = h.default_uniforms();
    let mut u_retro = u_smooth;
    u_retro.render_flags = SHADER_FLAG_RETRO_GRID;
    h.dispatch_present(&u_smooth, &low_tex, &smooth_rgba, Palette::Metallic);
    h.dispatch_present(&u_retro, &low_tex, &retro_rgba, Palette::Metallic);
    assert!(mad_rgba(&h.read_rgba(&smooth_rgba), &h.read_rgba(&retro_rgba)) > 0.01);

    // Sub-texel retro-grid advection must rise (no stall)
    let mut band = vec![0.0_f32; 64 * 64];
    for y in 52..60 {
        for x in 0..64 {
            band[y * 64 + x] = 0.9;
        }
    }
    let ping = h.make_scalar_tex(64, 64, Some(&band));
    let pong = h.make_scalar_tex(64, 64, Some(&vec![0.0; 64 * 64]));
    let pair = [&ping, &pong];
    for f in 0..16 {
        let mut u = h.default_uniforms();
        u.frame_lo = f + 1;
        u.feedback_id = FeedbackEffect::OilShimmer.shader_id();
        u.render_flags = SHADER_FLAG_RETRO_GRID;
        u.audio_influence = 0.0;
        u.rms = 0.0;
        u.peak = 0.0;
        u.bass = 0.0;
        u.mid = 0.0;
        u.treble = 0.0;
        u.flux = 0.0;
        u.transient = 0.0;
        u.speed = 0.42;
        u.sim_time = (f + 1) as f32 * 0.42;
        h.dispatch_scalar(&h.feedback, &u, pair[(f & 1) as usize], pair[((f & 1) ^ 1) as usize]);
    }
    let risen = h.read_scalar(&ping);
    let mut upper_energy = 0.0_f32;
    for y in 40..52 {
        for x in 0..64 {
            upper_energy += risen[y * 64 + x];
        }
    }
    assert!(upper_energy > 1.0, "upper_energy={upper_energy}");

    // simulationDimensions
    assert_eq!(WgpuVisualizerRenderer::simulation_dimensions(2560, 1600, true), (400, 250));
    assert_eq!(WgpuVisualizerRenderer::simulation_dimensions(2560, 1600, false), (2560, 1600));
    // 5K full screen is capped to the simulation pixel budget, preserving aspect ratio.
    let (cap_w, cap_h) = WgpuVisualizerRenderer::simulation_dimensions(5120, 2880, false);
    assert!((cap_w as u64) * (cap_h as u64) <= myekraken_render::MAX_SIMULATION_PIXELS);
    assert!(cap_w >= 2690 && cap_h >= 1510, "cap=({cap_w},{cap_h})");
    assert!(((cap_w as f64 / cap_h as f64) - 16.0 / 9.0).abs() < 0.01);

    // Output RGB Gamma: preserves pure black, brightens midtones when < 1.0, darkens when > 1.0.
    let mut ramp = vec![0.0_f32; 64 * 64];
    for y in 0..64 {
        for x in 0..64 {
            ramp[y * 64 + x] = if x < 8 { 0.0 } else { (x as f32) / 63.0 };
        }
    }
    let ramp_tex = h.make_scalar_tex(64, 64, Some(&ramp));
    let out_base = h.make_rgba_tex();
    let out_bright = h.make_rgba_tex();
    let out_dark = h.make_rgba_tex();

    let u_base = h.default_uniforms();
    let mut u_bright = u_base;
    u_bright.gamma = 0.55;
    let mut u_dark = u_base;
    u_dark.gamma = 1.65;

    h.dispatch_present(&u_base, &ramp_tex, &out_base, Palette::BlueFire);
    h.dispatch_present(&u_bright, &ramp_tex, &out_bright, Palette::BlueFire);
    h.dispatch_present(&u_dark, &ramp_tex, &out_dark, Palette::BlueFire);

    let px_base = h.read_rgba(&out_base);
    let px_bright = h.read_rgba(&out_bright);
    let px_dark = h.read_rgba(&out_dark);

    // Pure black stays pure black across all gamma values.
    for px in [px_base[0], px_bright[0], px_dark[0]] {
        assert_eq!(px[0], 0.0);
        assert_eq!(px[1], 0.0);
        assert_eq!(px[2], 0.0);
    }
    let luma = |p: [f32; 4]| p[0] + p[1] + p[2];
    let mid_idx = 32 * 64 + 24;
    assert!(luma(px_bright[mid_idx]) > luma(px_base[mid_idx]) + 0.15);
    assert!(luma(px_dark[mid_idx]) < luma(px_base[mid_idx]) - 0.10);

    // End-to-end WgpuVisualizerRenderer creation, sRGB display view, resize, and frame execution.
    let mut renderer = WgpuVisualizerRenderer::new(&h.device, &h.queue, 128, 80, false);
    let config = myekraken_core::VisualPreset::built_ins()[7].render_configuration();
    let features = myekraken_core::AudioFeatureFrame {
        rms: 0.45,
        peak: 0.70,
        bass: 0.55,
        mid: 0.42,
        treble: 0.35,
        flux: 0.30,
        transient: 0.40,
        sequence: 1,
        ..Default::default()
    };
    renderer.render_frame(&h.device, &h.queue, &config, &features, &wf, 1.0 / 60.0);
    let resized = renderer.ensure_size(&h.device, &h.queue, 160, 100, true);
    assert!(resized);
    renderer.render_frame(&h.device, &h.queue, &config, &features, &wf, 1.0 / 60.0);
    assert_eq!(renderer.metrics().frame, 2);
}
