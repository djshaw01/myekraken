use crate::{AudioFeatureFrame, RenderConfiguration};
use bytemuck::{Pod, Zeroable};

pub const SHADER_WAVEFORM_SAMPLES: usize = 320;
pub const SHADER_LIGHTNING_POINTS: usize = 16;
pub const SHADER_TRAIL_POINTS: usize = 16;
pub const SHADER_PYRO_PARTICLES: usize = 32;
pub const SHADER_WARP_RINGS: usize = 8;

pub const SHADER_FLAG_OVERWRITE_SEED: u32 = 1 << 0;
pub const SHADER_FLAG_RETRO_GRID: u32 = 1 << 1;
/// Set when `palette_buf` already holds CPU-baked `linear_from_srgb(pow(palette, gamma))`.
pub const SHADER_FLAG_PALETTE_BAKED: u32 = 1 << 2;
/// Set when CPU-derived uniforms (phases, decay powers, trig) have been populated.
pub const SHADER_FLAG_DERIVED_READY: u32 = 1 << 3;

const TWO_PI_F64: f64 = std::f64::consts::TAU;

/// Deterministic cross-GPU 32-bit PCG integer hash mapped to `[0.0, 1.0)`.
#[inline]
pub fn pcg_hash_f32(seed: u32) -> f32 {
    let state = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
    let out = (word >> 22) ^ word;
    (out as f32) * (1.0 / 4_294_967_296.0)
}

#[inline]
fn wrap_phase(sim_time: f64, freq: f64) -> f32 {
    (sim_time * freq).rem_euclid(TWO_PI_F64) as f32
}

/// Shared CPU/GPU uniform struct (240 bytes, 16-byte aligned, pure u32/f32 for WGSL portability).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ShaderRenderUniforms {
    pub frame_lo: u32,
    pub frame_hi: u32,
    pub waveform_seq_lo: u32,
    pub waveform_seq_hi: u32,
    pub viewport_width: u32,
    pub viewport_height: u32,
    pub wave_id: u32,
    pub feedback_id: u32,
    pub translation_id: u32,
    pub display_id: u32,
    pub table_id: u32,
    pub palette_id: u32,
    pub palette_modulation: u32,
    pub render_flags: u32,
    pub intensity: f32,
    pub warp: f32,
    pub rotation: f32,
    pub diffusion: f32,
    pub decay: f32,
    pub symmetry: f32,
    pub rms: f32,
    pub peak: f32,
    pub bass: f32,
    pub mid: f32,
    pub treble: f32,
    pub flux: f32,
    pub transient: f32,
    pub center_x: f32,
    pub center_y: f32,
    pub audio_influence: f32,
    pub speed: f32,
    pub sim_time: f32,
    pub gamma: f32,
    // Precomputed CPU-derived scalars & wrapped phases (eliminates per-pixel pow/sin/cos
    // and avoids f32 sim_time precision decay on long-running TV sessions).
    pub decay_eff: f32,
    pub diffusion_mix: f32,
    pub flow_scale: f32,
    pub weird_decay: f32,
    pub fade_decay: f32,
    pub rot_cos: f32,
    pub rot_sin: f32,
    pub orb_cos: f32,
    pub orb_sin: f32,
    pub tunnel_roll: f32,
    pub tunnel_rib_phase: f32,
    pub tunnel_rush_mod: f32,
    pub ripple_phase: f32,
    pub water_phase: f32,
    pub shear_phase: f32,
    pub solar_p1: f32,
    pub solar_p2: f32,
    pub solar_p3: f32,
    pub solar_p4: f32,
    pub solar_p5: f32,
    pub oil_phase: f32,
    pub oil_tick: u32,
    pub baseline_radius: f32,
    pub palette_shift: u32,
    pub translate_strength: f32,
    pub _pad0: f32,
    pub _pad1: f32,
}

impl Default for ShaderRenderUniforms {
    fn default() -> Self {
        Self {
            gamma: 1.0,
            rot_cos: 1.0,
            orb_cos: 1.0,
            tunnel_rush_mod: 0.95,
            baseline_radius: 0.16,
            ..Self::zeroed()
        }
    }
}

impl ShaderRenderUniforms {
    pub fn from_config(
        config: &RenderConfiguration,
        frame: u64,
        viewport_width: u32,
        viewport_height: u32,
        features: &AudioFeatureFrame,
        waveform_sequence: u64,
        sim_time: Option<f32>,
        effective_speed: Option<f32>,
    ) -> Self {
        let sim_f64 = sim_time.map(|t| t as f64);
        Self::from_config_f64(
            config,
            frame,
            viewport_width,
            viewport_height,
            features,
            waveform_sequence,
            sim_f64,
            effective_speed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_config_f64(
        config: &RenderConfiguration,
        frame: u64,
        viewport_width: u32,
        viewport_height: u32,
        features: &AudioFeatureFrame,
        waveform_sequence: u64,
        sim_time: Option<f64>,
        effective_speed: Option<f32>,
    ) -> Self {
        let p = &config.parameters;
        let m = &config.audio_mapping;
        let influence = bounded01(p.audio_influence);
        let speed = effective_speed.unwrap_or_else(|| p.speed_multiplier());
        let resolved_sim_f64 = sim_time.unwrap_or_else(|| (frame as f64) * (speed as f64));
        let resolved_sim_f64 = if resolved_sim_f64.is_finite() {
            resolved_sim_f64
        } else {
            0.0
        };
        let mut flags = 0u32;
        if config.overwrite_seeding {
            flags |= SHADER_FLAG_OVERWRITE_SEED;
        }
        if config.retro_grid {
            flags |= SHADER_FLAG_RETRO_GRID;
        }
        let mut u = Self {
            frame_lo: (frame & 0xFFFF_FFFF) as u32,
            frame_hi: (frame >> 32) as u32,
            waveform_seq_lo: (waveform_sequence & 0xFFFF_FFFF) as u32,
            waveform_seq_hi: (waveform_sequence >> 32) as u32,
            viewport_width,
            viewport_height,
            wave_id: config.wave_effect.shader_id(),
            feedback_id: config.feedback_effect.shader_id(),
            translation_id: config.translation_map.shader_id(),
            display_id: config.display_transform.shader_id(),
            table_id: config.color_table.shader_id(),
            palette_id: config.palette.shader_id(),
            palette_modulation: if config.palette_modulation { 1 } else { 0 },
            render_flags: flags,
            intensity: p.intensity,
            warp: p.warp,
            rotation: p.rotation,
            diffusion: p.diffusion,
            decay: p.decay,
            symmetry: p.symmetry,
            rms: bounded01(features.rms * m.rms * influence),
            peak: bounded01(features.peak * m.peak * influence),
            bass: bounded01(features.bass * m.bass * influence),
            mid: bounded01(features.mid * m.mid * influence),
            treble: bounded01(features.treble * m.treble * influence),
            flux: bounded01(features.flux * m.flux * influence),
            transient: bounded01(features.transient * m.transient * influence),
            center_x: bounded01(p.center_x),
            center_y: bounded01(p.center_y),
            audio_influence: influence,
            speed: if speed.is_finite() { speed } else { 0.5 },
            sim_time: resolved_sim_f64 as f32,
            gamma: bounded_gamma(p.gamma),
            ..Self::default()
        };
        u.populate_derived(resolved_sim_f64);
        u
    }

    /// Computes all uniform-only transcendentals and `f64`-wrapped phases once per frame on CPU.
    pub fn populate_derived(&mut self, sim_time_f64: f64) {
        let t = if sim_time_f64.is_finite() {
            sim_time_f64
        } else {
            0.0
        };
        let speed = self.speed.clamp(0.05, 2.5);
        let base_decay = 0.80 + (0.992 - 0.80) * self.decay;
        self.decay_eff = base_decay.powf(speed);
        let raw_diff =
            (self.diffusion * 0.80 + self.transient * 0.22 + self.flux * 0.10).clamp(0.0, 0.92);
        self.diffusion_mix = (1.0 - (1.0 - raw_diff).powf(speed)).clamp(0.0, 0.92);
        self.flow_scale = (0.45 + self.warp * 1.75)
            * (0.45 + self.bass * 1.50 + self.flux * 0.70 + self.transient * 0.90)
            * speed;
        self.weird_decay = self.decay_eff * 0.965_f32.powf(speed);
        let fade_base = 0.70 + (0.96 - 0.70) * self.decay;
        self.fade_decay = fade_base.powf(speed);

        let rot_ang = ((self.rotation - 0.5) as f64) * TWO_PI_F64;
        self.rot_cos = rot_ang.cos() as f32;
        self.rot_sin = rot_ang.sin() as f32;

        let orb_ang = (t * 0.018).rem_euclid(TWO_PI_F64);
        self.orb_cos = orb_ang.cos() as f32;
        self.orb_sin = orb_ang.sin() as f32;

        self.tunnel_roll = (t * 0.024).rem_euclid(TWO_PI_F64).sin() as f32;
        self.tunnel_rib_phase = wrap_phase(t, 0.035);
        self.tunnel_rush_mod = (0.95 + 0.30 * (t * 0.045).rem_euclid(TWO_PI_F64).sin()) as f32;

        self.ripple_phase = wrap_phase(t, 0.14);
        self.water_phase = wrap_phase(t, 0.06);
        self.shear_phase = wrap_phase(t, 0.12);

        self.solar_p1 = wrap_phase(t, 0.055);
        self.solar_p2 = wrap_phase(t, 0.025);
        self.solar_p3 = wrap_phase(t, 0.045);
        self.solar_p4 = wrap_phase(t, 0.03);
        self.solar_p5 = wrap_phase(t, 0.09);

        self.oil_phase = wrap_phase(t, 0.11);
        self.oil_tick = (t * 0.45).floor().rem_euclid(4_294_967_296.0) as u32;
        self.baseline_radius = (0.16 + 0.012 * (t * 0.04).rem_euclid(TWO_PI_F64).sin()) as f32;

        self.palette_shift = if self.palette_modulation != 0 {
            let raw = t * 0.75
                + (self.flux as f64 * 96.0 + self.mid as f64 * 64.0 + self.treble as f64 * 48.0);
            raw.rem_euclid(255.0) as u32
        } else {
            0
        };

        let audio_surge = 0.40 + self.bass * 1.45 + self.flux * 0.80 + self.transient * 0.70;
        self.translate_strength = (0.006 + self.warp * 0.026) * audio_surge * speed;
        self.render_flags |= SHADER_FLAG_DERIVED_READY;
    }

    pub fn with_derived(mut self) -> Self {
        self.populate_derived(self.sim_time as f64);
        self
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ShaderWaveformBuffer {
    pub left: [f32; SHADER_WAVEFORM_SAMPLES],
    pub right: [f32; SHADER_WAVEFORM_SAMPLES],
}

impl Default for ShaderWaveformBuffer {
    fn default() -> Self {
        Self::zeroed()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ShaderWaveState {
    pub scan_phase: f32,
    pub scan_velocity: f32,
    pub lightning_phase: f32,
    pub reserved0: f32,
    pub lightning_points: [[f32; 4]; SHADER_LIGHTNING_POINTS],
    pub fire_flies: [[f32; 4]; 2],
    pub fire_fly_trail: [[f32; 4]; SHADER_TRAIL_POINTS],
    pub zippy: [[f32; 4]; 2],
    pub zippy_trail: [[f32; 4]; SHADER_TRAIL_POINTS],
    pub pyro_particles: [[f32; 4]; SHADER_PYRO_PARTICLES],
    pub pyro_meta: [[f32; 4]; SHADER_PYRO_PARTICLES],
    pub warp_rings: [[f32; 4]; SHADER_WARP_RINGS],
    pub warp_meta: [[f32; 4]; SHADER_WARP_RINGS],
    /// CPU-precomputed 5-tap smoothed Lissajous points (eliminates per-tile rebuild + 2.5 KB workgroup RAM).
    pub lissajous_points: [[f32; 2]; SHADER_WAVEFORM_SAMPLES],
    /// CPU-precomputed Lightning trunk midpoints `(mid.x, mid.y, h_split, 0.0)` for `0..15`.
    pub lightning_mids: [[f32; 4]; SHADER_LIGHTNING_POINTS],
    /// CPU-precomputed Lightning branch geometry `(p1.x, p1.y, p2.x, p2.y)`.
    pub lightning_branch_a: [[f32; 4]; SHADER_LIGHTNING_POINTS],
    /// CPU-precomputed Lightning branch geometry `(p3.x, p3.y, root_r, flag)`.
    pub lightning_branch_b: [[f32; 4]; SHADER_LIGHTNING_POINTS],
}

impl Default for ShaderWaveState {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl ShaderWaveState {
    /// Precomputes frame-invariant Lissajous smoothed points and Lightning trunk/branch geometry
    /// once on the CPU so GPU tiles don't redundantly rebuild them millions of times per frame.
    pub fn populate_precomp(
        &mut self,
        waveform: &ShaderWaveformBuffer,
        u: &ShaderRenderUniforms,
    ) {
        // 1. 5-tap smoothed Lissajous points (matching WGSL `sample_lissajous_point`).
        let influence = u.audio_influence.clamp(0.0, 1.0);
        let scale = (0.36 + u.bass * 0.14) * influence;
        let last = SHADER_WAVEFORM_SAMPLES - 1;
        for idx in 0..SHADER_WAVEFORM_SAMPLES {
            let i_m2 = idx.saturating_sub(2);
            let i_m1 = idx.saturating_sub(1);
            let i_p1 = (idx + 1).min(last);
            let i_p2 = (idx + 2).min(last);
            let lx = (waveform.left[i_m2]
                + 2.0 * waveform.left[i_m1]
                + 3.0 * waveform.left[idx]
                + 2.0 * waveform.left[i_p1]
                + waveform.left[i_p2])
                * (1.0 / 9.0);
            let ly = (waveform.right[i_m2]
                + 2.0 * waveform.right[i_m1]
                + 3.0 * waveform.right[idx]
                + 2.0 * waveform.right[i_p1]
                + waveform.right[i_p2])
                * (1.0 / 9.0);
            self.lissajous_points[idx] = [lx * scale, ly * scale];
        }

        // 2. Lightning kinked trunk midpoints & jagged branch forks (using deterministic PCG hash).
        let epoch = (self.reserved0 + 0.5).floor().max(0.0) as u32;
        let audio_bolt = (0.35 + u.bass * 0.45 + u.transient * 0.65 + u.treble * 0.40)
            .clamp(0.35, 1.85);

        self.lightning_mids = [[0.0; 4]; SHADER_LIGHTNING_POINTS];
        self.lightning_branch_a = [[0.0; 4]; SHADER_LIGHTNING_POINTS];
        self.lightning_branch_b = [[0.0; 4]; SHADER_LIGHTNING_POINTS];

        for i in 0..(SHADER_LIGHTNING_POINTS - 1) {
            let a = self.lightning_points[i];
            let b = self.lightning_points[i + 1];
            let sx = b[0] - a[0];
            let sy = b[1] - a[1];
            let seg_len = (sx * sx + sy * sy).sqrt().max(1e-4);
            let px = -sy / seg_len;
            let py = sx / seg_len;
            let iu = i as u32;
            let h_kink = pcg_hash_f32(iu.wrapping_mul(193).wrapping_add(epoch.wrapping_mul(713))) - 0.5;
            let h_split = 0.36
                + 0.28 * pcg_hash_f32(iu.wrapping_mul(117).wrapping_add(epoch.wrapping_mul(317)));
            let kink_amp = seg_len * (0.36 + 0.40 * u.treble + 0.28 * u.transient) * h_kink;
            let mx = a[0] + (b[0] - a[0]) * h_split + px * kink_amp;
            let my = a[1] + (b[1] - a[1]) * h_split + py * kink_amp;
            self.lightning_mids[i] = [mx, my, h_split, 0.0];
        }

        for i in 2..(SHADER_LIGHTNING_POINTS - 2) {
            let node = self.lightning_points[i];
            let strength = node[3].abs();
            let iu = i as u32;
            let gate = pcg_hash_f32(iu.wrapping_mul(373).wrapping_add(epoch.wrapping_mul(179)));
            let active_prob = (0.34 + strength * 0.34 + u.transient * 0.30 + u.treble * 0.22)
                .clamp(0.28, 0.86);
            if gate > active_prob {
                continue;
            }
            let prev_p = self.lightning_points[i - 1];
            let next_p = self.lightning_points[i + 1];
            let dx = next_p[0] - prev_p[0];
            let dy = next_p[1] - prev_p[1];
            let dlen = (dx * dx + dy * dy).sqrt();
            let (dir_x, dir_y) = if dlen > 1e-4 {
                (dx / dlen, dy / dlen)
            } else {
                (1.0, 0.0)
            };

            let side = if node[3] >= 0.0 { 1.0_f32 } else { -1.0_f32 };
            let h1 = pcg_hash_f32(iu.wrapping_mul(531).wrapping_add(epoch.wrapping_mul(237)));
            let h2 = pcg_hash_f32(iu.wrapping_mul(719).wrapping_add(epoch.wrapping_mul(313)));
            let h3 = pcg_hash_f32(iu.wrapping_mul(977).wrapping_add(epoch.wrapping_mul(411)));

            let ang1 = side * (0.52 + h1 * 0.64);
            let len1 = (0.048 + 0.095 * strength)
                * (0.65 + 0.52 * audio_bolt)
                * (0.75 + 0.50 * h2);
            let (d1x, d1y) = rotate2(dir_x, dir_y, ang1);
            let p0x = node[0];
            let p0y = node[1];
            let p1x = p0x + d1x * len1;
            let p1y = p0y + d1y * len1;

            let kink_sign = if h3 > 0.5 { 1.0_f32 } else { -1.0_f32 };
            let (d2x, d2y) = rotate2(d1x, d1y, kink_sign * (0.36 + h2 * 0.48));
            let len2 = len1 * (0.60 + 0.38 * h1);
            let p2x = p1x + d2x * len2;
            let p2y = p1y + d2y * len2;

            let root_r = ((0.0019 + 0.0026 * strength) * (0.72 + 0.30 * audio_bolt))
                .clamp(0.0017, 0.0048);

            let (mut p3x, mut p3y, mut flag) = (p1x, p1y, 1.0_f32);
            if strength > 0.42 {
                let (d3x, d3y) = rotate2(d1x, d1y, -kink_sign * (0.48 + h3 * 0.44));
                let len3 = len1 * (0.42 + 0.28 * h2);
                p3x = p1x + d3x * len3;
                p3y = p1y + d3y * len3;
                flag = 2.0;
            }
            self.lightning_branch_a[i] = [p1x, p1y, p2x, p2y];
            self.lightning_branch_b[i] = [p3x, p3y, root_r, flag];
        }
    }
}

#[inline]
fn rotate2(x: f32, y: f32, ang: f32) -> (f32, f32) {
    let (s, c) = ang.sin_cos();
    (x * c - y * s, x * s + y * c)
}

fn bounded01(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn bounded_gamma(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.40, 2.20)
    } else {
        1.0
    }
}

const _: () = {
    assert!(std::mem::size_of::<ShaderRenderUniforms>() == 240);
    assert!(std::mem::size_of::<ShaderRenderUniforms>() % 16 == 0);
    assert!(std::mem::size_of::<ShaderWaveformBuffer>() == 640 * 4);
    assert!(std::mem::size_of::<ShaderWaveState>() % 16 == 0);
};
