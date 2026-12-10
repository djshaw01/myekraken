const SHADER_WAVEFORM_SAMPLES: u32 = 320u;
const SHADER_LIGHTNING_POINTS: u32 = 16u;
const SHADER_TRAIL_POINTS: u32 = 16u;
const SHADER_PYRO_PARTICLES: u32 = 32u;
const SHADER_WARP_RINGS: u32 = 8u;

const SHADER_FLAG_OVERWRITE_SEED: u32 = 1u;
const SHADER_FLAG_RETRO_GRID: u32 = 2u;

const K_VIRTUAL_GRID: vec2<f32> = vec2<f32>(320.0, 200.0);
const K_TWO_PI: f32 = 6.2831853;

struct Uniforms {
    frame_lo: u32,
    frame_hi: u32,
    waveform_seq_lo: u32,
    waveform_seq_hi: u32,
    viewport_width: u32,
    viewport_height: u32,
    wave_id: u32,
    feedback_id: u32,
    translation_id: u32,
    display_id: u32,
    table_id: u32,
    palette_id: u32,
    palette_modulation: u32,
    render_flags: u32,
    intensity: f32,
    warp: f32,
    rotation: f32,
    diffusion: f32,
    decay: f32,
    symmetry: f32,
    rms: f32,
    peak: f32,
    bass: f32,
    mid: f32,
    treble: f32,
    flux: f32,
    transient: f32,
    center_x: f32,
    center_y: f32,
    audio_influence: f32,
    speed: f32,
    sim_time: f32,
    gamma: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

struct WaveformBuffer {
    left: array<f32, 320>,
    right: array<f32, 320>,
};

struct WaveState {
    scan_phase: f32,
    scan_velocity: f32,
    lightning_phase: f32,
    reserved0: f32,
    lightning_points: array<vec4<f32>, 16>,
    fire_flies: array<vec4<f32>, 2>,
    fire_fly_trail: array<vec4<f32>, 16>,
    zippy: array<vec4<f32>, 2>,
    zippy_trail: array<vec4<f32>, 16>,
    pyro_particles: array<vec4<f32>, 32>,
    pyro_meta: array<vec4<f32>, 32>,
    warp_rings: array<vec4<f32>, 8>,
    warp_meta: array<vec4<f32>, 8>,
};

// Group 0: common per-pass bindings
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var nearest_sampler: sampler;

// Group 1: pass-specific textures & storage buffers
@group(1) @binding(0) var input_tex: texture_2d<f32>;
@group(1) @binding(1) var output_scalar_tex: texture_storage_2d<rgba16float, write>;

// Wave pass extra bindings (group 2)
@group(2) @binding(0) var<storage, read> waveform: WaveformBuffer;
@group(2) @binding(1) var<storage, read> intensity_table: array<f32, 256>;
@group(2) @binding(2) var<storage, read> state: WaveState;

// Present pass bindings (group 1 alternate layout in separate entry point uses binding 2 as linear rgba16float + binding 3 as palette)
@group(1) @binding(2) var output_rgba_tex: texture_storage_2d<rgba16float, write>;
@group(1) @binding(3) var<storage, read> palette: array<vec4<f32>, 256>;

// Wave pass workgroup scratch for tile culling (Lissajous, Lightning, Pyro). Each 8x8 tile
// computes per-frame primitive geometry once and flags only the primitives whose reach
// overlaps the tile, so pixels skip primitives that cannot change their result.
const WAVE_MASK_WORDS: u32 = 10u;
// Largest distance at which a Lightning trunk / branch primitive can still add coverage
// (trunk halo_r <= 0.008 * 2.3 + 0.0032; branch leg-1 halo <= 0.0048 * 2.2 + 0.0020).
const LIGHTNING_TRUNK_REACH: f32 = 0.0217;
const LIGHTNING_BRANCH_REACH: f32 = 0.0127;
var<workgroup> liss_points: array<vec2<f32>, 320>;
var<workgroup> wave_scratch: array<vec4<f32>, 48>;
var<workgroup> wave_mask: array<atomic<u32>, 10>;

fn sample_field(tex: texture_2d<f32>, uv: vec2<f32>, retro: bool) -> f32 {
    if (retro) {
        return textureSampleLevel(tex, nearest_sampler, uv, 0.0).r;
    }
    return textureSampleLevel(tex, linear_sampler, uv, 0.0).r;
}

fn resolve_advected_uv(
    base_uv: vec2<f32>,
    src_uv: vec2<f32>,
    tex_size: vec2<f32>,
    frame_lo: u32,
    retro: bool
) -> vec2<f32> {
    if (!retro) {
        return src_uv;
    }
    let delta_px = (src_uv - base_uv) * tex_size;
    let f = f32(frame_lo & 1023u);
    let phase_x = fract(f * 0.61803399 + fract(base_uv.y * 17.0) * 0.25);
    let phase_y = fract(f * 0.75487767 + fract(base_uv.x * 19.0) * 0.25);
    let step_x = sign(delta_px.x) * floor(abs(delta_px.x) + phase_x);
    let step_y = sign(delta_px.y) * floor(abs(delta_px.y) + phase_y);
    return base_uv + vec2<f32>(step_x, step_y) / tex_size;
}

fn sample_wave(channel: u32, x: f32) -> f32 {
    let scaled = clamp(x, 0.0, 1.0) * f32(SHADER_WAVEFORM_SAMPLES - 1u);
    let i0 = min(SHADER_WAVEFORM_SAMPLES - 1u, u32(floor(scaled)));
    let i1 = min(SHADER_WAVEFORM_SAMPLES - 1u, i0 + 1u);
    let frac_t = scaled - f32(i0);
    let s0 = select(waveform.right[i0], waveform.left[i0], channel == 0u);
    let s1 = select(waveform.right[i1], waveform.left[i1], channel == 0u);
    return mix(s0, s1, frac_t);
}

fn lookup_table(amplitude: f32) -> f32 {
    let clamped = clamp(amplitude, 0.0, 1.0);
    let scaled = clamped * 255.0;
    let i0 = min(255u, u32(floor(scaled)));
    let i1 = min(255u, i0 + 1u);
    return mix(intensity_table[i0], intensity_table[i1], scaled - f32(i0));
}

fn dist_to_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let denom = dot(ba, ba);
    var h = 0.0;
    if (denom > 1e-6) {
        h = clamp(dot(pa, ba) / denom, 0.0, 1.0);
    }
    return length(pa - ba * h);
}

fn dist_and_t_to_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let pa = p - a;
    let ba = b - a;
    let denom = dot(ba, ba);
    var h = 0.0;
    if (denom > 1e-6) {
        h = clamp(dot(pa, ba) / denom, 0.0, 1.0);
    }
    return vec2<f32>(length(pa - ba * h), h);
}

fn lightning_hash(x: f32) -> f32 {
    return fract(sin(x * 127.1 + 311.7) * 43758.5453);
}

fn rotate_vec2(v: vec2<f32>, ang: f32) -> vec2<f32> {
    let c = cos(ang);
    let s = sin(ang);
    return vec2<f32>(v.x * c - v.y * s, v.x * s + v.y * c);
}

fn sample_lissajous_point(idx: u32, scale: f32) -> vec2<f32> {
    let last = SHADER_WAVEFORM_SAMPLES - 1u;
    let i_m2 = select(0u, idx - 2u, idx >= 2u);
    let i_m1 = select(0u, idx - 1u, idx >= 1u);
    let i_p1 = min(last, idx + 1u);
    let i_p2 = min(last, idx + 2u);
    let lx = (waveform.left[i_m2]
        + 4.0 * waveform.left[i_m1]
        + 6.0 * waveform.left[idx]
        + 4.0 * waveform.left[i_p1]
        + waveform.left[i_p2]) * 0.0625;
    let ry = (waveform.right[i_m2]
        + 4.0 * waveform.right[i_m1]
        + 6.0 * waveform.right[idx]
        + 4.0 * waveform.right[i_p1]
        + waveform.right[i_p2]) * 0.0625;
    return vec2<f32>(lx, ry) * scale;
}

@compute @workgroup_size(8, 8, 1)
fn translate_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(output_scalar_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
    let retro = (u.render_flags & SHADER_FLAG_RETRO_GRID) != 0u;
    if (u.translation_id == 0u) {
        let direct = sample_field(input_tex, uv, retro);
        textureStore(output_scalar_tex, p, vec4<f32>(direct, 0.0, 0.0, 1.0));
        return;
    }

    let center = vec2<f32>(u.center_x, u.center_y);
    let c = uv - center;
    let r = length(c);
    let speed = clamp(u.speed, 0.05, 2.5);
    let audio_surge = 0.40 + u.bass * 1.45 + u.flux * 0.80 + u.transient * 0.70;
    let strength = (0.006 + u.warp * 0.026) * audio_surge * speed;
    var src_uv = uv;

    switch (u.translation_id) {
        case 1u: {
            let angle = strength * 2.2 / (r + 0.18);
            let s = sin(angle);
            let cs = cos(angle);
            src_uv = vec2<f32>(cs * c.x - s * c.y, s * c.x + cs * c.y) + center;
        }
        case 2u: {
            src_uv = c * (1.0 - strength * 1.15) + center;
        }
        case 3u: {
            src_uv = c * (1.0 + strength * 1.15) + center;
        }
        case 4u: {
            // Binary Twin-Orbit: two opposing gravity poles orbiting `center`,
            // forming a counter-rotating figure-8 dipolar stream with ring trapping.
            let orb_ang = u.sim_time * 0.018;
            let orb_off = vec2<f32>(cos(orb_ang), sin(orb_ang)) * 0.20;
            let pole1 = center + orb_off;
            let pole2 = center - orb_off;

            let d1 = uv - pole1;
            let d2 = uv - pole2;
            let r1 = length(d1);
            let r2 = length(d2);
            let u1 = select(vec2<f32>(0.0), d1 / r1, r1 > 0.0001);
            let u2 = select(vec2<f32>(0.0), d2 / r2, r2 > 0.0001);

            let w1 = 0.055 / (r1 * r1 + 0.045);
            let w2 = 0.055 / (r2 * r2 + 0.045);

            // Counter-rotating tangential swirl creates a central jet & twin loops.
            let tan1 = vec2<f32>(-u1.y, u1.x);
            let tan2 = vec2<f32>(u2.y, -u2.x);
            let swirl_vec = (tan1 * w1 + tan2 * w2) * (strength * 0.65);

            // Positive radial pull in backward advection traps flames onto r ≈ 0.13 rings.
            let pull_vec = (u1 * ((r1 - 0.13) * w1) + u2 * ((r2 - 0.13) * w2)) * (strength * 0.40);
            src_uv = uv - swirl_vec + pull_vec;
        }
        case 5u: {
            // Deep 3D Perspective Wormhole Tunnel: non-linear outward perspective rush,
            // subtle 4-wall corridor ribs, and a smoothly reversing corkscrew roll.
            let roll_wave = sin(u.sim_time * 0.024);
            let angle = strength * 0.85 * roll_wave / (r + 0.30);
            let twisted = rotate_vec2(c, angle);
            let theta = atan2(c.y, c.x);
            let wall_rib = 1.0 + 0.16 * cos(theta * 4.0 - u.sim_time * 0.035);
            let rush = strength * (1.35 + 1.50 * r) * wall_rib * (0.95 + 0.30 * sin(u.sim_time * 0.045));
            let zoom = clamp(1.0 - rush, 0.68, 0.995);
            src_uv = twisted * zoom + center;
        }
        case 6u: {
            let wave_val = sin(r * 28.0 - u.sim_time * 0.14) * strength * 0.60;
            var dir = vec2<f32>(0.0);
            if (r > 0.0001) {
                dir = c / r;
            }
            src_uv = uv - dir * wave_val;
        }
        default: {}
    }

    let tex_size = vec2<f32>(textureDimensions(input_tex));
    let advected_uv = resolve_advected_uv(uv, src_uv, tex_size, u.frame_lo, retro);
    let sampled = sample_field(input_tex, clamp(advected_uv, vec2<f32>(0.001), vec2<f32>(0.999)), retro);
    textureStore(output_scalar_tex, p, vec4<f32>(sampled, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn feedback_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(output_scalar_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
    let tex_size = vec2<f32>(textureDimensions(input_tex));
    let texel = 1.0 / K_VIRTUAL_GRID;
    let retro = (u.render_flags & SHADER_FLAG_RETRO_GRID) != 0u;
    let speed = clamp(u.speed, 0.05, 2.5);
    let base_decay = mix(0.80, 0.992, u.decay);
    let decay = pow(base_decay, speed);
    let raw_diffusion = clamp(u.diffusion * 0.80 + u.transient * 0.22 + u.flux * 0.10, 0.0, 0.92);
    let diffusion_mix = clamp(1.0 - pow(1.0 - raw_diffusion, speed), 0.0, 0.92);
    let flow_scale = (0.45 + u.warp * 1.75) * (0.45 + u.bass * 1.50 + u.flux * 0.70 + u.transient * 0.90) * speed;
    var value = 0.0;

    switch (u.feedback_id) {
        case 1u: {
            let src = resolve_advected_uv(uv, uv + vec2<f32>(0.0, texel.y * flow_scale), tex_size, u.frame_lo, retro);
            let c = sample_field(input_tex, src, retro);
            let n = (
                sample_field(input_tex, src + vec2<f32>(texel.x, 0.0), retro) +
                sample_field(input_tex, src - vec2<f32>(texel.x, 0.0), retro) +
                sample_field(input_tex, src + vec2<f32>(0.0, texel.y * 1.5), retro) +
                sample_field(input_tex, src - vec2<f32>(0.0, texel.y * 0.5), retro)
            ) * 0.25;
            value = mix(c, n, max(0.30 * min(1.0, speed), diffusion_mix)) * decay;
        }
        case 2u: {
            let angle = (u.rotation - 0.5) * K_TWO_PI;
            let dir = vec2<f32>(cos(angle), sin(angle));
            let src = resolve_advected_uv(uv, uv - dir * texel * flow_scale * 1.25, tex_size, u.frame_lo, retro);
            let perp = vec2<f32>(-dir.y, dir.x) * texel;
            let c = sample_field(input_tex, src, retro);
            let streak = (
                sample_field(input_tex, src - dir * texel, retro) +
                sample_field(input_tex, src + dir * texel * 0.5, retro) +
                sample_field(input_tex, src + perp, retro) +
                sample_field(input_tex, src - perp, retro)
            ) * 0.25;
            value = mix(c, streak, max(0.32 * min(1.0, speed), diffusion_mix)) * decay;
        }
        case 3u: {
            let shimmer = sin(uv.x * 24.0 + u.sim_time * 0.06) * texel.y * (0.8 + u.warp * 1.6) * speed;
            let up_uv = resolve_advected_uv(uv, uv + vec2<f32>(0.0, texel.y * 1.2 * speed + shimmer), tex_size, u.frame_lo, retro);
            let down_uv = resolve_advected_uv(uv, uv - vec2<f32>(0.0, texel.y * 1.2 * speed - shimmer), tex_size, u.frame_lo, retro);
            let up = sample_field(input_tex, up_uv, retro);
            let down = sample_field(input_tex, down_uv, retro);
            let left = sample_field(input_tex, uv - vec2<f32>(texel.x, 0.0), retro);
            let right = sample_field(input_tex, uv + vec2<f32>(texel.x, 0.0), retro);
            let center = sample_field(input_tex, uv, retro);
            let dual_vertical = (up + down) * 0.42 + (left + right) * 0.08;
            value = mix(center, dual_vertical, max(0.45 * min(1.0, speed), diffusion_mix)) * decay;
        }
        case 4u: {
            let src = resolve_advected_uv(uv, uv - vec2<f32>(0.0, texel.y * 0.45 * flow_scale), tex_size, u.frame_lo, retro);
            let lateral = (
                sample_field(input_tex, src - vec2<f32>(texel.x * 2.0, 0.0), retro) +
                sample_field(input_tex, src - vec2<f32>(texel.x, 0.0), retro) +
                sample_field(input_tex, src + vec2<f32>(texel.x, 0.0), retro) +
                sample_field(input_tex, src + vec2<f32>(texel.x * 2.0, 0.0), retro)
            ) * 0.25;
            let center = sample_field(input_tex, src, retro);
            let vertical_profile = pow(mix(0.92, 1.0, uv.y), speed);
            value = mix(center, lateral, max(0.50 * min(1.0, speed), diffusion_mix)) * decay * vertical_profile;
        }
        case 5u: {
            let spread = (1.0 + u.warp * 1.65) * max(0.35, speed);
            let center = sample_field(input_tex, uv, retro);
            let a = sample_field(input_tex, uv + vec2<f32>(texel.x * spread, 0.0), retro);
            let b = sample_field(input_tex, uv - vec2<f32>(texel.x * spread, 0.0), retro);
            let c = sample_field(input_tex, uv + vec2<f32>(0.0, texel.y * spread), retro);
            let d = sample_field(input_tex, uv - vec2<f32>(0.0, texel.y * spread), retro);
            let avg_tap = (a + b + c + d) * 0.25;
            let max_tap = max(max(a, b), max(c, d));
            let qa = u32(clamp(a, 0.0, 1.0) * 255.0);
            let qb = u32(clamp(b, 0.0, 1.0) * 255.0);
            let qc = u32(clamp(c, 0.0, 1.0) * 255.0);
            let qd = u32(clamp(d, 0.0, 1.0) * 255.0);
            let xor_bits = f32((qa ^ qb ^ qc ^ qd) & 255u) / 255.0;
            let or_bits = f32((qa | qb | qc | qd) & 255u) / 255.0;
            // Density-braked bit-glitch: reactive off thin sparks/ribbons, gated against
            // faint-fringe runaway, with interior carving and brisk decay to prevent saturation.
            let sparse = 1.0 - smoothstep(0.18, 0.48, avg_tap);
            let sprout = max_tap * (0.82 * sparse) * smoothstep(0.07, 0.24, max_tap);
            let trail = max(center * 0.94, mix(avg_tap, sprout, 0.78));
            let energy_mask = smoothstep(0.06, 0.24, max(center, avg_tap));
            let bit_tex = mix(xor_bits, or_bits, sparse * 0.25);
            let crowd_carve = 1.0 - 0.28 * smoothstep(0.38, 0.78, avg_tap);
            let combined = mix(trail, bit_tex * energy_mask, 0.34 + 0.16 * diffusion_mix) * crowd_carve;
            let cooled = combined * decay * pow(0.965, speed) - 0.017 * speed;
            value = select(cooled, 0.0, cooled < 0.022);
        }
        case 6u: {
            let row_band = sin(uv.y * 54.0 + u.sim_time * 0.12);
            let shear_x = row_band * texel.x * (1.2 + u.warp * 3.0) * speed;
            let uv1 = resolve_advected_uv(uv, uv + vec2<f32>(shear_x, texel.y * 0.35 * speed), tex_size, u.frame_lo, retro);
            let uv2 = resolve_advected_uv(uv, uv - vec2<f32>(shear_x * 0.5, texel.y * 0.35 * speed), tex_size, u.frame_lo, retro);
            let s1 = sample_field(input_tex, uv1, retro);
            let s2 = sample_field(input_tex, uv2, retro);
            let echo_mix = clamp(max(0.24 * min(1.0, speed), diffusion_mix * 0.55), 0.0, 0.50);
            value = mix(s1, s2, echo_mix) * decay;
        }
        case 7u: {
            let center = sample_field(input_tex, uv, retro);
            let fade_decay = pow(mix(0.70, 0.96, u.decay), speed);
            value = center * fade_decay;
        }
        case 8u: {
            let sway = sin(uv.y * 9.0 - u.sim_time * 0.055 + sin(uv.x * 6.5 + u.sim_time * 0.025) * 1.4)
                + 0.45 * sin(uv.x * 15.0 + uv.y * 5.0 - u.sim_time * 0.045);
            let column_lift = 0.72 + 0.62 * (0.5 + 0.5 * sin(uv.x * 10.5 - u.sim_time * 0.03 + cos(uv.y * 4.0)));
            let drift = vec2<f32>(
                sway * texel.x * (0.85 + u.warp * 1.75) * speed,
                texel.y * flow_scale * 1.30 * column_lift
            );
            let src = resolve_advected_uv(uv, uv + drift, tex_size, u.frame_lo, retro);
            let c = sample_field(input_tex, src, retro);
            let n = (
                sample_field(input_tex, src + vec2<f32>(texel.x * 1.15, texel.y * 0.5), retro) +
                sample_field(input_tex, src - vec2<f32>(texel.x * 1.15, -texel.y * 0.5), retro) +
                sample_field(input_tex, src + vec2<f32>(0.0, texel.y * 1.6), retro) +
                sample_field(input_tex, src - vec2<f32>(0.0, texel.y * 0.4), retro)
            ) * 0.25;
            let cool_wave = 0.5 + 0.5 * cos(uv.x * 29.0 + uv.y * 19.0 - u.sim_time * 0.09);
            let cooled = mix(c, n, max(0.34 * min(1.0, speed), diffusion_mix)) * decay - 0.008 * cool_wave * speed;
            value = max(0.0, cooled);
        }
        case 9u: {
            let row_index = floor(uv.y * K_VIRTUAL_GRID.y);
            let row_jitter = fract(sin(row_index * 12.9898 + floor(u.sim_time * 0.45) * 4.1414) * 43758.5453) - 0.5;
            let terrace_wave = sin(uv.y * 38.0 + u.sim_time * 0.11) * 1.25 + row_jitter * 1.9;
            let src = resolve_advected_uv(
                uv,
                uv + vec2<f32>(
                    terrace_wave * texel.x * (0.75 + u.warp * 2.1) * speed,
                    texel.y * flow_scale * 0.92
                ),
                tex_size,
                u.frame_lo,
                retro
            );
            let c = sample_field(input_tex, src, retro);
            let smear = (
                sample_field(input_tex, src - vec2<f32>(texel.x * 2.4, 0.0), retro) +
                sample_field(input_tex, src - vec2<f32>(texel.x * 1.1, 0.0), retro) +
                sample_field(input_tex, src + vec2<f32>(texel.x * 1.1, 0.0), retro) +
                sample_field(input_tex, src + vec2<f32>(texel.x * 2.4, 0.0), retro)
            ) * 0.25;
            let blended = mix(c, smear, max(0.58 * min(1.0, speed), diffusion_mix)) * decay;
            value = max(0.0, blended - 0.0055 * speed);
        }
        default: {
            let spread = (1.0 + u.warp * 1.25) * max(0.45, speed);
            let center = textureSampleLevel(input_tex, nearest_sampler, uv, 0.0).r;
            let n_l = textureSampleLevel(input_tex, nearest_sampler, uv - vec2<f32>(texel.x * spread, 0.0), 0.0).r;
            let n_r = textureSampleLevel(input_tex, nearest_sampler, uv + vec2<f32>(texel.x * spread, 0.0), 0.0).r;
            let n_u = textureSampleLevel(input_tex, nearest_sampler, uv - vec2<f32>(0.0, texel.y * spread), 0.0).r;
            let n_d = textureSampleLevel(input_tex, nearest_sampler, uv + vec2<f32>(0.0, texel.y * spread), 0.0).r;

            let edge_max = max(max(n_l, n_r), max(n_u, n_d));
            let edge_min = min(min(n_l, n_r), min(n_u, n_d));
            let avg = (n_l + n_r + n_u + n_d) * 0.25;
            let contrast = edge_max - edge_min;

            // Density-braked cellular growth: thin sparks/ribbons (FireFlies, Zippy, Lightning)
            // sprout crisp metallic filaments outward, while dense regions self-brake and hollow
            // into dark-veined chrome filigree instead of flooding the screen.
            let sparse = 1.0 - smoothstep(0.24, 0.58, avg);
            let sprout = edge_max * (0.86 * sparse) * smoothstep(0.06, 0.22, edge_max);
            let alive = max(center * 0.98, sprout);

            let q_c = u32(clamp(center, 0.0, 1.0) * 255.0);
            let q_x = u32(clamp(edge_max, 0.0, 1.0) * 255.0);
            let q_m = u32(clamp(edge_min, 0.0, 1.0) * 255.0);
            let bevel = f32(((q_c ^ q_x) | (q_m & 31u)) & 255u) / 255.0;
            let ridge_mask = smoothstep(0.10, 0.30, contrast) * smoothstep(0.04, 0.16, alive);
            // Hollow out overly dense patches slightly so chrome filaments stay sculpted.
            let crowd_carve = 1.0 - 0.22 * smoothstep(0.45, 0.85, avg);
            let sculpted = mix(alive, bevel, ridge_mask * 0.42) * crowd_carve;

            let next_val = sculpted * decay - 0.012 * speed;
            value = select(next_val, 0.0, next_val < 0.025);
        }
    }

    textureStore(output_scalar_tex, p, vec4<f32>(clamp(value, 0.0, 1.0), 0.0, 0.0, 1.0));
}

// Range of `mix(x, abs(x), s)` for x in [lo, hi] (piecewise linear, kink at 0).
fn symmetric_fold_range(lo: f32, hi: f32, s: f32) -> vec2<f32> {
    let f_lo = mix(lo, abs(lo), s);
    let f_hi = mix(hi, abs(hi), s);
    var r = vec2<f32>(min(f_lo, f_hi), max(f_lo, f_hi));
    if (lo < 0.0 && hi > 0.0) {
        r = vec2<f32>(min(r.x, 0.0), max(r.y, 0.0));
    }
    return r;
}

// Conservative bounds (lo.xy, hi.xy) of the wave-space coordinate `c` over one 8x8 tile.
fn wave_tile_bounds(tile: vec2<u32>, dims: vec2<u32>, center: vec2<f32>, cs: f32, sn: f32, symmetry: f32) -> vec4<f32> {
    let fdims = vec2<f32>(dims);
    let uv_lo = (vec2<f32>(tile * 8u) + 0.5) / fdims - center;
    let uv_hi = (vec2<f32>(tile * 8u + 7u) + 0.5) / fdims - center;
    let k0 = vec2<f32>(cs * uv_lo.x - sn * uv_lo.y, sn * uv_lo.x + cs * uv_lo.y);
    let k1 = vec2<f32>(cs * uv_hi.x - sn * uv_lo.y, sn * uv_hi.x + cs * uv_lo.y);
    let k2 = vec2<f32>(cs * uv_lo.x - sn * uv_hi.y, sn * uv_lo.x + cs * uv_hi.y);
    let k3 = vec2<f32>(cs * uv_hi.x - sn * uv_hi.y, sn * uv_hi.x + cs * uv_hi.y);
    let r_lo = min(min(k0, k1), min(k2, k3));
    let r_hi = max(max(k0, k1), max(k2, k3));
    let fx = symmetric_fold_range(r_lo.x, r_hi.x, symmetry);
    let fy = symmetric_fold_range(r_lo.y, r_hi.y, symmetry);
    let eps = 1e-4;
    return vec4<f32>(fx.x - eps, fy.x - eps, fx.y + eps, fy.y + eps);
}

fn box_touches_tile(lo: vec2<f32>, hi: vec2<f32>, tb: vec4<f32>) -> bool {
    return hi.x >= tb.x && lo.x <= tb.z && hi.y >= tb.y && lo.y <= tb.w;
}

// Per-pixel inputs shared by both wave entry points.
struct WaveContext {
    p: vec2<i32>,
    center: vec2<f32>,
    cs: f32,
    sn: f32,
    centered: vec2<f32>,
    c: vec2<f32>,
    seed_uv: vec2<f32>,
    influence: f32,
    left: f32,
    right: f32,
    wave_mag: f32,
    audio_energy: f32,
    dynamic_floor: f32,
    thickness_boost: f32,
    amplitude: f32,
};

fn wave_context(gid: vec2<u32>, dims: vec2<u32>) -> WaveContext {
    var w: WaveContext;
    w.p = vec2<i32>(gid);
    let uv = (vec2<f32>(gid) + 0.5) / vec2<f32>(dims);
    w.center = vec2<f32>(u.center_x, u.center_y);
    let angle = (u.rotation - 0.5) * K_TWO_PI;
    w.cs = cos(angle);
    w.sn = sin(angle);
    w.centered = uv - w.center;
    let rotated = vec2<f32>(w.cs * w.centered.x - w.sn * w.centered.y, w.sn * w.centered.x + w.cs * w.centered.y);
    w.c = mix(rotated, abs(rotated), u.symmetry);
    w.seed_uv = w.c + 0.5;

    w.influence = clamp(u.audio_influence, 0.0, 1.0);
    w.left = sample_wave(0u, w.seed_uv.x) * w.influence;
    w.right = sample_wave(1u, w.seed_uv.x) * w.influence;
    w.wave_mag = max(abs(w.left), abs(w.right));
    w.audio_energy = clamp(max(w.wave_mag, max(u.rms, max(u.peak, u.transient))), 0.0, 1.0);
    w.dynamic_floor = mix(0.26, 0.04, w.influence);
    w.thickness_boost = 1.0 + u.bass * 0.75 + u.transient * 0.95;
    w.amplitude = clamp((abs(w.left) + abs(w.right)) * 0.55 + u.rms * 0.45, 0.0, 1.0);
    return w;
}

// Seeds the wave coverage into the retained field and stores the result.
fn wave_commit(p: vec2<i32>, centered: vec2<f32>, amplitude: f32, coverage: f32, sample_intensity: f32) {
    let table_mapped = lookup_table(sample_intensity);
    let seed = coverage * table_mapped;

    let silence = max(amplitude, max(u.peak, u.transient));
    let baseline = smoothstep(0.06, 0.0, silence) *
        smoothstep(0.014, 0.0, abs(length(centered) - 0.16 - 0.012 * sin(u.sim_time * 0.04))) * 0.08;

    let retained = textureLoad(input_tex, p, 0).r;
    let gain = 0.35 + u.intensity * 1.15;
    let overwrite = (u.render_flags & SHADER_FLAG_OVERWRITE_SEED) != 0u;
    var value = 0.0;
    if (overwrite) {
        let target_val = clamp(table_mapped * gain, 0.0, 1.0);
        let carved = mix(retained, target_val, clamp(coverage, 0.0, 1.0));
        value = clamp(max(carved, baseline * gain), 0.0, 1.0);
    } else {
        value = clamp(max(retained, (seed + baseline) * gain), 0.0, 1.0);
    }
    textureStore(output_scalar_tex, p, vec4<f32>(value, 0.0, 0.0, 1.0));
}

// Wave seeding for the per-pixel-cheap effects. Lissajous (4), Lightning (6) and Pyro (10)
// use `wave_tiled_kernel`; see `myekraken_render::wave_entry_point`.
@compute @workgroup_size(8, 8, 1)
fn wave_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(output_scalar_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let w = wave_context(gid.xy, dims);
    let p = w.p;
    let center = w.center;
    let cs = w.cs;
    let sn = w.sn;
    let centered = w.centered;
    let c = w.c;
    let seed_uv = w.seed_uv;
    let influence = w.influence;
    let left = w.left;
    let right = w.right;
    let wave_mag = w.wave_mag;
    let audio_energy = w.audio_energy;
    let dynamic_floor = w.dynamic_floor;
    let thickness_boost = w.thickness_boost;
    let amplitude = w.amplitude;

    var coverage = 0.0;
    var sample_intensity = amplitude;

    switch (u.wave_id) {
        case 1u: {
            let dx = 1.0 / f32(SHADER_WAVEFORM_SAMPLES - 1u);
            let x0 = clamp(floor(seed_uv.x / dx) * dx, 0.0, 1.0 - dx);
            let x1 = x0 + dx;
            let l0 = sample_wave(0u, x0) * influence;
            let l1 = sample_wave(0u, x1) * influence;
            let r0 = sample_wave(1u, x0) * influence;
            let r1 = sample_wave(1u, x1) * influence;
            let gain_y = 0.36 + u.bass * 0.10;
            let stereo_offset = 0.035 * clamp(abs(left - right) * 2.0, 0.0, 1.0);
            let d_left = dist_to_segment(seed_uv, vec2<f32>(x0, 0.5 - stereo_offset + l0 * gain_y), vec2<f32>(x1, 0.5 - stereo_offset + l1 * gain_y));
            let d_right = dist_to_segment(seed_uv, vec2<f32>(x0, 0.5 + stereo_offset + r0 * gain_y), vec2<f32>(x1, 0.5 + stereo_offset + r1 * gain_y));
            let core_w = 0.011 * thickness_boost;
            let halo_w = 0.028 * thickness_boost;
            let trace_l = smoothstep(core_w, 0.0015, d_left) + 0.35 * smoothstep(halo_w, 0.005, d_left);
            let trace_r = smoothstep(core_w, 0.0015, d_right) + 0.35 * smoothstep(halo_w, 0.005, d_right);
            coverage = clamp(max(trace_l, trace_r), 0.0, 1.0) * smoothstep(0.01, 0.09, max(audio_energy, dynamic_floor));
            sample_intensity = clamp(dynamic_floor + wave_mag * 0.72 + u.rms * 0.35 + u.transient * 0.35, 0.0, 1.0);
        }
        case 2u: {
            let center_bin = clamp(i32(round(seed_uv.x * f32(SHADER_WAVEFORM_SAMPLES - 1u))), 0, i32(SHADER_WAVEFORM_SAMPLES - 1u));
            var best = 0.0;
            var best_amp = 0.0;
            let dot_r = 0.010 * thickness_boost;
            for (var offset: i32 = -1; offset <= 1; offset = offset + 1) {
                let idx = u32(clamp(center_bin + offset, 0, i32(SHADER_WAVEFORM_SAMPLES - 1u)));
                let bx = (f32(idx) + 0.5) / f32(SHADER_WAVEFORM_SAMPLES);
                let sl = waveform.left[idx] * influence;
                let sr = waveform.right[idx] * influence;
                let dl = length(seed_uv - vec2<f32>(bx, 0.5 + sl * 0.42));
                let dr = length(seed_uv - vec2<f32>(bx, 0.5 + sr * 0.42));
                let dot_l = smoothstep(dot_r, 0.0015, dl);
                let dot_r_val = smoothstep(dot_r, 0.0015, dr);
                if (dot_l > best) { best = dot_l; best_amp = abs(sl); }
                if (dot_r_val > best) { best = dot_r_val; best_amp = abs(sr); }
            }
            coverage = best * smoothstep(0.01, 0.08, max(audio_energy, dynamic_floor));
            sample_intensity = clamp(dynamic_floor + best_amp * 0.80 + u.peak * 0.25 + u.transient * 0.30, 0.0, 1.0);
        }
        case 3u: {
            var band_boost = u.treble;
            if (seed_uv.x < 0.33) {
                band_boost = u.bass;
            } else if (seed_uv.x < 0.66) {
                band_boost = u.mid;
            }
            let up_h = clamp(abs(left) * 0.34 + band_boost * 0.24, 0.008, 0.48);
            let down_h = clamp(abs(right) * 0.34 + band_boost * 0.24, 0.008, 0.48);
            let dy = seed_uv.y - 0.5;
            var spike_mask = 0.0;
            var norm_dist = 0.0;
            if (dy <= 0.0) {
                let d = -dy;
                spike_mask = smoothstep(up_h, max(0.0, up_h - 0.018), d);
                norm_dist = clamp(d / max(0.04, up_h), 0.0, 1.0);
            } else {
                let d = dy;
                spike_mask = smoothstep(down_h, max(0.0, down_h - 0.018), d);
                norm_dist = clamp(d / max(0.04, down_h), 0.0, 1.0);
            }
            let tooth = smoothstep(0.32, 0.12, abs(fract(seed_uv.x * 64.0) - 0.5));
            coverage = spike_mask * (0.45 + 0.55 * tooth) * smoothstep(0.01, 0.08, max(audio_energy, dynamic_floor));
            sample_intensity = clamp(dynamic_floor + norm_dist * 0.65 + band_boost * 0.35 + u.transient * 0.30, 0.0, 1.0);
        }
        case 5u: {
            let sweep_pos = state.scan_phase;
            let sample_along = sample_wave(0u, seed_uv.y) * influence;
            let sample_stereo = sample_wave(1u, seed_uv.y) * influence;
            let displaced_x = fract(sweep_pos + sample_along * (0.14 + u.bass * 0.10));
            let dx_wrap = min(abs(seed_uv.x - displaced_x), 1.0 - abs(seed_uv.x - displaced_x));
            let core = smoothstep(0.014 * thickness_boost, 0.002, dx_wrap);
            let ribbon = smoothstep(0.042 * thickness_boost, 0.004, dx_wrap) * (0.20 + 0.80 * abs(sample_stereo));
            coverage = clamp(max(core, ribbon), 0.0, 1.0);
            sample_intensity = clamp(dynamic_floor + max(abs(sample_along), abs(sample_stereo)) * 0.75 + u.flux * 0.30 + u.transient * 0.25, 0.0, 1.0);
        }
        case 7u: {
            var best = 0.0;
            var best_bright = 0.0;
            for (var i: u32 = 0u; i < SHADER_TRAIL_POINTS; i = i + 1u) {
                let node = state.fire_fly_trail[i];
                var delta = abs(seed_uv - node.xy);
                delta = min(delta, vec2<f32>(1.0) - delta);
                let d = length(delta);
                let radius = select(0.014 * node.z + 0.004, 0.018 + u.peak * 0.024 + u.transient * 0.014, i == 0u || i == 8u);
                let glow = smoothstep(radius, radius * 0.12, d) * node.z;
                if (glow > best) {
                    best = glow;
                    best_bright = node.w;
                }
            }
            let head_l = state.fire_flies[0].xy;
            let head_r = state.fire_flies[1].xy;
            let spark_l = fract(head_l + vec2<f32>(left, right) * 0.11);
            let spark_r = fract(head_r + vec2<f32>(-right, left) * 0.11);
            let dl = min(abs(seed_uv - spark_l), vec2<f32>(1.0) - abs(seed_uv - spark_l));
            let dr = min(abs(seed_uv - spark_r), vec2<f32>(1.0) - abs(seed_uv - spark_r));
            let s_l = smoothstep(0.016 * thickness_boost, 0.002, length(dl));
            let s_r = smoothstep(0.016 * thickness_boost, 0.002, length(dr));
            coverage = clamp(max(best, max(s_l, s_r) * 0.90), 0.0, 1.0);
            sample_intensity = clamp(max(best_bright, dynamic_floor + amplitude * 0.78 + u.transient * 0.35), 0.0, 1.0);
        }
        case 8u: {
            var min_dist = 10.0;
            var hit_bright = 0.0;
            for (var group_idx: u32 = 0u; group_idx < 2u; group_idx = group_idx + 1u) {
                let base = group_idx * 8u;
                for (var i: u32 = 0u; i < 7u; i = i + 1u) {
                    let na = state.zippy_trail[base + i];
                    let nb = state.zippy_trail[base + i + 1u];
                    if (length(nb.xy - na.xy) > 0.35) { continue; }
                    let d = dist_to_segment(seed_uv, na.xy, nb.xy);
                    if (d < min_dist) {
                        min_dist = d;
                        hit_bright = na.w * na.z;
                    }
                }
            }
            let head_l = smoothstep(0.018 * thickness_boost, 0.003, length(seed_uv - state.zippy[0].xy));
            let head_r = smoothstep(0.018 * thickness_boost, 0.003, length(seed_uv - state.zippy[1].xy));
            let ribbon = smoothstep(0.013 * thickness_boost, 0.002, min_dist) + 0.35 * smoothstep(0.028 * thickness_boost, 0.005, min_dist);
            coverage = clamp(max(ribbon, max(head_l, head_r)), 0.0, 1.0);
            sample_intensity = clamp(max(hit_bright, dynamic_floor + u.flux * 0.60 + amplitude * 0.45 + u.transient * 0.30), 0.0, 1.0);
        }
        case 9u: {
            let r = length(c);
            let theta = atan2(c.y, c.x);
            let u_theta = fract(theta / K_TWO_PI + 0.5);
            let wave_mod = sample_wave(0u, u_theta) * 0.09 * influence;
            let phase = u.sim_time * (0.025 + u.warp * 0.03);
            let petals1 = 3.0 + floor(u.mid * 5.0);
            let petals2 = 5.0 + floor(u.treble * 5.0);
            let r_target = (0.10 + u.bass * 0.24 + u.transient * 0.08)
                + 0.095 * sin(petals1 * theta + phase) * (0.20 + u.mid * 1.15)
                + 0.060 * cos(petals2 * theta - phase * 1.3) * (0.20 + u.treble * 1.15)
                + wave_mod;
            let d1 = abs(r - abs(r_target));
            let d2 = abs(r - abs(r_target * 0.58));
            let ring1 = smoothstep(0.013 * thickness_boost, 0.002, d1) + 0.30 * smoothstep(0.030 * thickness_boost, 0.005, d1);
            let ring2 = smoothstep(0.011 * thickness_boost, 0.002, d2) * 0.75;
            coverage = clamp(max(ring1, ring2), 0.0, 1.0);
            sample_intensity = clamp(dynamic_floor + u.bass * 0.42 + u.mid * 0.35 + u.treble * 0.35 + abs(wave_mod) * 3.5 + u.transient * 0.35, 0.0, 1.0);
        }
        case 11u: {
            let r = length(c);
            let theta = atan2(c.y, c.x);
            let u_theta = fract(theta / K_TWO_PI + 0.5);
            let audio_wobble = sample_wave(0u, u_theta) * 0.025 * influence;
            var best = 0.0;
            var best_bright = 0.0;
            for (var i: u32 = 0u; i < SHADER_WARP_RINGS; i = i + 1u) {
                let wmeta = state.warp_meta[i];
                if (wmeta.w < 0.5) { continue; }
                let ring = state.warp_rings[i];
                let spoke_mod = 1.0 + 0.09 * cos(wmeta.z * (theta - ring.y));
                let target_r = ring.x * spoke_mod + audio_wobble;
                let d = abs(r - target_r);
                let ring_glow = (smoothstep(wmeta.y, wmeta.y * 0.15, d) + 0.30 * smoothstep(wmeta.y * 2.4, wmeta.y * 0.3, d)) * wmeta.x;
                if (ring_glow > best) {
                    best = ring_glow;
                    best_bright = clamp(0.35 + wmeta.x * 0.65, 0.0, 1.0);
                }
            }
            coverage = clamp(best, 0.0, 1.0);
            sample_intensity = clamp(best_bright + u.flux * 0.20, 0.0, 1.0);
        }
        case 12u: {
            let upper_amp = clamp(abs(left) * (0.28 + u.bass * 0.14) + u.rms * 0.045, 0.008, 0.44);
            let lower_amp = clamp(abs(right) * (0.28 + u.bass * 0.14) + u.rms * 0.045, 0.008, 0.44);
            let dy = seed_uv.y - 0.5;
            let limit = select(lower_amp, upper_amp, dy <= 0.0);
            let dist = abs(dy);
            let edge_width = select(0.014, 0.006, (u.render_flags & SHADER_FLAG_RETRO_GRID) != 0u);
            let fill_mask = smoothstep(limit, max(0.0, limit - edge_width), dist);
            let core_line = smoothstep(0.010 * thickness_boost, 0.002, dist);
            let norm_y = clamp(dist / max(0.015, limit), 0.0, 1.0);
            coverage = clamp(max(fill_mask, core_line), 0.0, 1.0) * smoothstep(0.01, 0.08, max(audio_energy, dynamic_floor));
            sample_intensity = clamp(mix(1.0, 0.72, norm_y) * (0.55 + 0.45 * max(audio_energy, dynamic_floor)) + core_line * 0.25, 0.0, 1.0);
        }
        default: {
            coverage = smoothstep(0.020, 0.0, abs(seed_uv.y - (0.5 + left * 0.38)));
            sample_intensity = amplitude;
        }
    }

    wave_commit(p, centered, amplitude, coverage, sample_intensity);
}

// Wave seeding for effects that scan many primitives per pixel (Lissajous, Lightning, Pyro).
// Each 8x8 workgroup builds the frame's primitive geometry once in workgroup memory and
// flags only primitives that can reach the tile. Kept separate from `wave_kernel` so the
// cheap effects carry no barriers or workgroup memory.
@compute @workgroup_size(8, 8, 1)
fn wave_tiled_kernel(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let dims = textureDimensions(output_scalar_tex);
    // No early return: workgroup barriers below need every invocation of the tile, so
    // out-of-range invocations only skip the final store.
    let in_bounds = gid.x < dims.x && gid.y < dims.y;
    let w = wave_context(gid.xy, dims);
    let p = w.p;
    let center = w.center;
    let cs = w.cs;
    let sn = w.sn;
    let centered = w.centered;
    let c = w.c;
    let seed_uv = w.seed_uv;
    let influence = w.influence;
    let left = w.left;
    let right = w.right;
    let wave_mag = w.wave_mag;
    let audio_energy = w.audio_energy;
    let dynamic_floor = w.dynamic_floor;
    let thickness_boost = w.thickness_boost;
    let amplitude = w.amplitude;

    var coverage = 0.0;
    var sample_intensity = amplitude;

    switch (u.wave_id) {
        case 4u: {
            var min_dist = 10.0;
            var hit_amp = 0.0;
            let scale = (0.36 + u.bass * 0.14) * influence;
            let lw = 0.011 * thickness_boost;
            let halo_w = lw * 2.3;
            let pad = vec2<f32>(halo_w);

            // Smooth all 320 points once per workgroup.
            for (var i: u32 = lid; i < SHADER_WAVEFORM_SAMPLES; i = i + 64u) {
                liss_points[i] = sample_lissajous_point(i, scale);
            }
            if (lid < WAVE_MASK_WORDS) {
                atomicStore(&wave_mask[lid], 0u);
            }
            workgroupBarrier();

            // Flag segments whose padded bounds can reach any pixel of this tile. A pixel
            // outside a segment's padded bounds never updates `min_dist`, so skipping the
            // unflagged segments is exact.
            let tb = wave_tile_bounds(wid.xy, dims, center, cs, sn, u.symmetry);
            for (var s: u32 = lid + 1u; s < SHADER_WAVEFORM_SAMPLES; s = s + 64u) {
                let a = liss_points[s - 1u];
                let b = liss_points[s];
                let lo = min(a, b) - pad;
                let hi = max(a, b) + pad;
                if (hi.x >= tb.x && lo.x <= tb.z && hi.y >= tb.y && lo.y <= tb.w) {
                    atomicOr(&wave_mask[s >> 5u], 1u << (s & 31u));
                }
            }
            workgroupBarrier();

            // Visit flagged segments in ascending order (same order as the full scan).
            for (var w: u32 = 0u; w < WAVE_MASK_WORDS; w = w + 1u) {
                var bits = atomicLoad(&wave_mask[w]);
                while (bits != 0u) {
                    let i = w * 32u + firstTrailingBit(bits);
                    bits = bits & (bits - 1u);
                    let prev = liss_points[i - 1u];
                    let next = liss_points[i];
                    let lo = min(prev, next) - pad;
                    let hi = max(prev, next) + pad;
                    if (c.x >= lo.x && c.x <= hi.x && c.y >= lo.y && c.y <= hi.y) {
                        let d = dist_to_segment(c, prev, next);
                        if (d < min_dist) {
                            min_dist = d;
                            hit_amp = length(prev + next) * 0.5;
                        }
                    }
                }
            }
            let core = 1.0 - smoothstep(0.0015, lw, min_dist);
            let halo = 0.30 * (1.0 - smoothstep(0.005, halo_w, min_dist));
            coverage = clamp(core + halo, 0.0, 1.0);
            sample_intensity = clamp(dynamic_floor + hit_amp * 1.65 + u.mid * 0.35 + u.transient * 0.30, 0.0, 1.0);
        }
        case 6u: {
            let epoch = floor(state.reserved0 + 0.5);
            let audio_bolt = clamp(
                0.35 + u.bass * 0.45 + u.transient * 0.65 + u.treble * 0.40,
                0.35,
                1.85
            );

            // Phase 1 (once per tile): kinked trunk midpoints and branch fork geometry depend
            // only on uniforms and wave state, not on the pixel.
            //   wave_scratch[i]          = (mid.xy, h_split, _)           trunk segment i
            //   wave_scratch[16 + 2i]    = (p1.xy, p2.xy)                 branch at node i
            //   wave_scratch[17 + 2i]    = (p3.xy, root_r, flag)          flag: 0 off, 1 on, 2 on + twig
            if (lid < SHADER_LIGHTNING_POINTS - 1u) {
                let i = lid;
                let a = state.lightning_points[i].xy;
                let b = state.lightning_points[i + 1u].xy;
                let seg = b - a;
                let seg_len = max(length(seg), 1e-4);
                let perp = vec2<f32>(-seg.y, seg.x) / seg_len;
                let h_kink = lightning_hash(f32(i) * 19.3 + epoch * 7.13) - 0.5;
                let h_split = 0.36 + 0.28 * lightning_hash(f32(i) * 11.7 + epoch * 3.17);
                let kink_amp = seg_len * (0.36 + 0.40 * u.treble + 0.28 * u.transient) * h_kink;
                let mid = mix(a, b, h_split) + perp * kink_amp;
                wave_scratch[i] = vec4<f32>(mid, h_split, 0.0);
            } else if (lid >= 18u && lid < 16u + SHADER_LIGHTNING_POINTS - 2u) {
                let i = lid - 16u;
                let node = state.lightning_points[i];
                let strength = abs(node.w);
                let gate = lightning_hash(f32(i) * 37.3 + epoch * 17.9);
                let active_prob = clamp(
                    0.34 + strength * 0.34 + u.transient * 0.30 + u.treble * 0.22,
                    0.28,
                    0.86
                );
                if (gate > active_prob) {
                    wave_scratch[16u + 2u * i] = vec4<f32>(0.0);
                    wave_scratch[17u + 2u * i] = vec4<f32>(0.0);
                } else {
                    let prev_p = state.lightning_points[i - 1u].xy;
                    let next_p = state.lightning_points[i + 1u].xy;
                    var dir = next_p - prev_p;
                    let dlen = length(dir);
                    dir = select(vec2<f32>(1.0, 0.0), dir / dlen, dlen > 1e-4);

                    let side = select(-1.0, 1.0, node.w >= 0.0);
                    let h1 = lightning_hash(f32(i) * 53.1 + epoch * 23.7);
                    let h2 = lightning_hash(f32(i) * 71.9 + epoch * 31.3);
                    let h3 = lightning_hash(f32(i) * 97.7 + epoch * 41.1);

                    // Acute forward-outward fork leg 1 (p0 -> p1).
                    let ang1 = side * (0.52 + h1 * 0.64);
                    let len1 = (0.048 + 0.095 * strength) * (0.65 + 0.52 * audio_bolt) * (0.75 + 0.50 * h2);
                    let p0 = node.xy;
                    let dir1 = rotate_vec2(dir, ang1);
                    let p1 = p0 + dir1 * len1;

                    // Sharp jagged continuation leg 2 (p1 -> p2).
                    let kink_sign = select(-1.0, 1.0, h3 > 0.5);
                    let dir2 = rotate_vec2(dir1, kink_sign * (0.36 + h2 * 0.48));
                    let len2 = len1 * (0.60 + 0.38 * h1);
                    let p2 = p1 + dir2 * len2;

                    let root_r = clamp(
                        (0.0019 + 0.0026 * strength) * (0.72 + 0.30 * audio_bolt),
                        0.0017,
                        0.0048
                    );

                    // Secondary sub-branch twig (p1 -> p3) on energetic forks.
                    var p3 = p1;
                    var flag = 1.0;
                    if (strength > 0.42) {
                        let dir3 = rotate_vec2(dir1, -kink_sign * (0.48 + h3 * 0.44));
                        p3 = p1 + dir3 * (len1 * (0.42 + 0.28 * h2));
                        flag = 2.0;
                    }
                    wave_scratch[16u + 2u * i] = vec4<f32>(p1, p2);
                    wave_scratch[17u + 2u * i] = vec4<f32>(p3, root_r, flag);
                }
            }
            if (lid < WAVE_MASK_WORDS) {
                atomicStore(&wave_mask[lid], 0u);
            }
            workgroupBarrier();

            // Phase 2: flag trunk sub-segments (word 0, bit 2i+sub) and branches (word 1, bit i)
            // that can reach this tile. Beyond their reach coverage is exactly 0 and never wins.
            let tb = wave_tile_bounds(wid.xy, dims, center, cs, sn, u.symmetry) + vec4<f32>(0.5);
            if (lid < 2u * (SHADER_LIGHTNING_POINTS - 1u)) {
                let i = lid >> 1u;
                let sub = lid & 1u;
                let mid = wave_scratch[i].xy;
                let s_a = select(mid, state.lightning_points[i].xy, sub == 0u);
                let s_b = select(state.lightning_points[i + 1u].xy, mid, sub == 0u);
                let reach = vec2<f32>(LIGHTNING_TRUNK_REACH);
                if (box_touches_tile(min(s_a, s_b) - reach, max(s_a, s_b) + reach, tb)) {
                    atomicOr(&wave_mask[0], 1u << lid);
                }
            } else if (lid >= 34u && lid < 32u + SHADER_LIGHTNING_POINTS - 2u) {
                let i = lid - 32u;
                let g1 = wave_scratch[16u + 2u * i];
                let g2 = wave_scratch[17u + 2u * i];
                if (g2.w > 0.5) {
                    let p0 = state.lightning_points[i].xy;
                    var lo = min(min(p0, g1.xy), g1.zw);
                    var hi = max(max(p0, g1.xy), g1.zw);
                    if (g2.w > 1.5) {
                        lo = min(lo, g2.xy);
                        hi = max(hi, g2.xy);
                    }
                    let reach = vec2<f32>(LIGHTNING_BRANCH_REACH);
                    if (box_touches_tile(lo - reach, hi + reach, tb)) {
                        atomicOr(&wave_mask[1], 1u << i);
                    }
                }
            }
            workgroupBarrier();

            var trunk_cov = 0.0;
            var trunk_bright = 0.0;

            // Main trunk: 15 segments each split with a sharp angular midpoint kink
            // and dynamically varied thickness (pinched thin filaments to hot plasma knots).
            // Flagged sub-segments are visited in the original (segment, sub) order.
            var trunk_bits = atomicLoad(&wave_mask[0]);
            while (trunk_bits != 0u) {
                let bit = firstTrailingBit(trunk_bits);
                trunk_bits = trunk_bits & (trunk_bits - 1u);
                let i = bit >> 1u;
                let sub = bit & 1u;
                let pa = state.lightning_points[i];
                let pb = state.lightning_points[i + 1u];
                let kink = wave_scratch[i];
                let mid = kink.xy;
                let h_split = kink.z;
                let s_a = select(mid, pa.xy, sub == 0u);
                let s_b = select(pb.xy, mid, sub == 0u);
                let dt_hit = dist_and_t_to_segment(seed_uv, s_a, s_b);
                let d = dt_hit.x;
                let local_t = dt_hit.y;
                let seg_frac = select(
                    mix(h_split, 1.0, local_t),
                    mix(0.0, h_split, local_t),
                    sub == 0u
                );
                let u_pos = (f32(i) + seg_frac) / f32(SHADER_LIGHTNING_POINTS - 1u);
                let env = 0.50 + 0.50 * sin(u_pos * 3.14159265);
                let w_var = mix(abs(pa.w), abs(pb.w), seg_frac);
                let pinch = 0.55 + 0.72 * lightning_hash(
                    f32(i) * 29.1 + f32(sub) * 13.3 + floor(local_t * 3.0) * 5.7 + epoch * 13.7
                );
                let core_r = clamp(
                    (0.0020 + 0.0042 * env * (0.45 + 0.75 * w_var) * pinch)
                        * (0.72 + 0.34 * audio_bolt),
                    0.0019,
                    0.0080
                );
                let halo_r = core_r * 2.3 + 0.0032;
                let core_hit = 1.0 - smoothstep(core_r * 0.22, core_r, d);
                let halo_hit = 0.36 * (1.0 - smoothstep(core_r * 0.75, halo_r, d));
                let cov = clamp(core_hit + halo_hit, 0.0, 1.0);
                if (cov > trunk_cov) {
                    trunk_cov = cov;
                    trunk_bright = mix(pa.z, pb.z, seg_frac);
                }
            }

            // Jagged multi-segment branches & secondary twigs forking off interior trunk nodes.
            var branch_cov = 0.0;
            var branch_bright = 0.0;
            var branch_bits = atomicLoad(&wave_mask[1]);
            while (branch_bits != 0u) {
                let i = firstTrailingBit(branch_bits);
                branch_bits = branch_bits & (branch_bits - 1u);
                let node = state.lightning_points[i];
                let g1 = wave_scratch[16u + 2u * i];
                let g2 = wave_scratch[17u + 2u * i];
                let p0 = node.xy;
                let p1 = g1.xy;
                let p2 = g1.zw;
                let root_r = g2.z;

                // Leg 1: tapers from root_r to 58% width.
                let s1 = dist_and_t_to_segment(seed_uv, p0, p1);
                let r1 = mix(root_r, root_r * 0.58, s1.y);
                let c1 = (1.0 - smoothstep(r1 * 0.22, r1, s1.x))
                    + 0.26 * (1.0 - smoothstep(r1 * 0.75, r1 * 2.2 + 0.0020, s1.x));
                let cov1 = clamp(c1, 0.0, 1.0) * mix(0.88, 0.62, s1.y);
                if (cov1 > branch_cov) {
                    branch_cov = cov1;
                    branch_bright = node.z * mix(0.92, 0.72, s1.y);
                }

                // Leg 2: tapers to a crisp needle tip.
                let s2 = dist_and_t_to_segment(seed_uv, p1, p2);
                let r2 = mix(root_r * 0.58, 0.0013, s2.y);
                let c2 = (1.0 - smoothstep(r2 * 0.20, r2, s2.x))
                    + 0.20 * (1.0 - smoothstep(r2 * 0.70, r2 * 2.0 + 0.0014, s2.x));
                let cov2 = clamp(c2, 0.0, 1.0) * mix(0.64, 0.26, s2.y);
                if (cov2 > branch_cov) {
                    branch_cov = cov2;
                    branch_bright = node.z * mix(0.74, 0.45, s2.y);
                }

                // Secondary sub-branch twig (p1 -> p3) on energetic forks.
                if (g2.w > 1.5) {
                    let p3 = g2.xy;
                    let s3 = dist_and_t_to_segment(seed_uv, p1, p3);
                    let r3 = mix(root_r * 0.44, 0.0012, s3.y);
                    let c3 = (1.0 - smoothstep(r3 * 0.20, r3, s3.x))
                        + 0.18 * (1.0 - smoothstep(r3 * 0.70, r3 * 1.9 + 0.0012, s3.x));
                    let cov3 = clamp(c3, 0.0, 1.0) * mix(0.52, 0.22, s3.y);
                    if (cov3 > branch_cov) {
                        branch_cov = cov3;
                        branch_bright = node.z * mix(0.68, 0.38, s3.y);
                    }
                }
            }

            coverage = clamp(max(trunk_cov, branch_cov), 0.0, 1.0);
            let chosen_bright = select(branch_bright, trunk_bright, trunk_cov >= branch_cov);
            sample_intensity = clamp(
                chosen_bright * 0.82 + u.transient * 0.46 + u.treble * 0.35,
                0.0,
                1.0
            );
        }
        case 10u: {
            if (lid < WAVE_MASK_WORDS) {
                atomicStore(&wave_mask[lid], 0u);
            }
            workgroupBarrier();
            // Flag live sparks whose streak can reach this tile: beyond `pmeta.z * 1.4` the
            // spark term is exactly 0 and never beats `best`.
            if (lid < SHADER_PYRO_PARTICLES) {
                let pmeta = state.pyro_meta[lid];
                if (pmeta.w >= 0.5) {
                    let part = state.pyro_particles[lid];
                    let head = part.xy;
                    let tail = head - part.zw * 0.035;
                    let tb = wave_tile_bounds(wid.xy, dims, center, cs, sn, u.symmetry) + vec4<f32>(0.5);
                    let reach = vec2<f32>(pmeta.z * 1.4 + 1e-4);
                    if (pmeta.z <= 0.0 || box_touches_tile(min(head, tail) - reach, max(head, tail) + reach, tb)) {
                        atomicOr(&wave_mask[0], 1u << lid);
                    }
                }
            }
            workgroupBarrier();

            var best = 0.0;
            var best_bright = 0.0;
            var spark_bits = atomicLoad(&wave_mask[0]);
            while (spark_bits != 0u) {
                let i = firstTrailingBit(spark_bits);
                spark_bits = spark_bits & (spark_bits - 1u);
                let pmeta = state.pyro_meta[i];
                let part = state.pyro_particles[i];
                let head = part.xy;
                let tail = head - part.zw * 0.035;
                let d = dist_to_segment(seed_uv, head, tail);
                let spark = smoothstep(pmeta.z * 1.4, pmeta.z * 0.15, d) * pmeta.x;
                if (spark > best) {
                    best = spark;
                    best_bright = pmeta.y * (0.35 + 0.65 * pmeta.x);
                }
            }
            coverage = clamp(best, 0.0, 1.0);
            sample_intensity = clamp(best_bright + u.transient * 0.25, 0.0, 1.0);
        }
        default: {}
    }

    if (in_bounds) {
        wave_commit(p, centered, amplitude, coverage, sample_intensity);
    }
}

fn linear_from_srgb(srgb: vec3<f32>) -> vec3<f32> {
    let cutoff = srgb < vec3<f32>(0.04045);
    let lower = srgb / vec3<f32>(12.92);
    let higher = pow((srgb + vec3<f32>(0.055)) / vec3<f32>(1.055), vec3<f32>(2.4));
    return select(higher, lower, cutoff);
}

@compute @workgroup_size(8, 8, 1)
fn present_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(output_rgba_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
    let d = uv - 0.5;
    var q = uv;

    // All 9 DisplayTransform modes fold symmetrically around image center (0.5, 0.5).
    switch (u.display_id) {
        case 1u: { q = uv; }
        case 2u: { q = vec2<f32>(uv.x, 1.0 - uv.y); }
        case 3u: { q = vec2<f32>(0.5 + abs(d.x), uv.y); }
        case 4u: { q = vec2<f32>(0.5 - abs(d.x), uv.y); }
        case 5u: { q = vec2<f32>(0.5 + abs(d.x), 0.5 - abs(d.y)); }
        case 6u: { q = vec2<f32>(0.5 + d.y, 0.5 + abs(d.x)); }
        case 7u: { q = vec2<f32>(0.5 - d.y, 0.5 - abs(d.x)); }
        case 8u: {
            let ad = abs(d);
            let folded = select(vec2<f32>(ad.y, ad.x), vec2<f32>(ad.x, ad.y), ad.x > ad.y);
            q = vec2<f32>(0.5 + folded.x, 0.5 - folded.y);
        }
        case 9u: { q = vec2<f32>(uv.x, 0.5 - abs(d.y)); }
        default: { q = uv; }
    }

    let retro = (u.render_flags & SHADER_FLAG_RETRO_GRID) != 0u;
    let intensity = clamp(sample_field(input_tex, clamp(q, vec2<f32>(0.0), vec2<f32>(1.0)), retro), 0.0, 1.0);
    var palette_index = min(255u, u32(round(intensity * 255.0)));

    if (u.palette_modulation != 0u && palette_index > 0u) {
        let shift = u32(u.sim_time * 0.75 + (u.flux * 96.0 + u.mid * 64.0 + u.treble * 48.0)) % 255u;
        palette_index = 1u + ((palette_index - 1u + shift) % 255u);
    }

    let base_rgba = palette[palette_index];
    let gamma = clamp(u.gamma, 0.25, 4.0);
    let lifted_rgb = clamp(
        pow(max(base_rgba.rgb, vec3<f32>(0.0)), vec3<f32>(gamma)),
        vec3<f32>(0.0),
        vec3<f32>(1.0)
    );
    // Write linear RGB into Rgba16Float so egui-wgpu's `gamma_from_linear_rgba`
    // reproduces exact sRGB palette colors with zero dark-shadow banding and zero
    // D3D12 view_formats format-casting.
    textureStore(output_rgba_tex, p, vec4<f32>(linear_from_srgb(lifted_rgb), base_rgba.a));
}
