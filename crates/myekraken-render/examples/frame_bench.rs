//! Headless GPU frame-time benchmark for `WgpuVisualizerRenderer`.
//!
//! Renders every wave effect (and a sweep of feedback effects) for a fixed number of
//! frames at a given drawable size and reports mean GPU-inclusive frame time.
//!
//! ```text
//! cargo run --release -p myekraken-render --example frame_bench -- [WIDTH HEIGHT FRAMES]
//! ```

use myekraken_core::{
    AudioFeatureFrame, FeedbackEffect, StereoWaveformFrame, TranslationMap, VisualPreset,
    WaveEffect,
};
use myekraken_render::WgpuVisualizerRenderer;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let width: u32 = args.first().and_then(|s| s.parse().ok()).unwrap_or(2560);
    let height: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1600);
    let frames: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(60);

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("GPU adapter required");
    let info = adapter.get_info();
    let use_r16f = WgpuVisualizerRenderer::adapter_supports_r16f_storage(&adapter);
    let required_features = if use_r16f {
        wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
    } else {
        wgpu::Features::empty()
    };
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            required_features,
            ..Default::default()
        },
        None,
    ))
    .expect("device");

    println!(
        "adapter: {} ({:?}, {:?}) drawable {width}x{height}, {frames} frames/case, r16f_sim={use_r16f}",
        info.name, info.device_type, info.backend
    );

    let mut waveform = StereoWaveformFrame::default();
    for i in 0..320 {
        let t = i as f32 / 320.0;
        waveform.buffer.left[i] = (t * 37.0).sin() * 0.6 + (t * 113.0).sin() * 0.2;
        waveform.buffer.right[i] = (t * 29.0 + 0.7).cos() * 0.55 + (t * 91.0).sin() * 0.15;
    }
    let mut features = AudioFeatureFrame::default();
    features.rms = 0.35;
    features.peak = 0.7;
    features.bass = 0.55;
    features.mid = 0.4;
    features.treble = 0.3;
    features.flux = 0.25;
    features.transient = 0.3;

    let base = VisualPreset::built_ins()
        .into_iter()
        .next()
        .expect("built-in preset");

    let mut cases: Vec<(String, VisualPreset)> = Vec::new();
    for &wave in WaveEffect::ALL {
        let mut p = base.clone();
        p.wave_effect = wave;
        p.translation_map = TranslationMap::Swirl;
        cases.push((format!("wave/{}", wave.label()), p));
    }
    for &fb in FeedbackEffect::ALL {
        let mut p = base.clone();
        p.feedback_effect = fb;
        p.translation_map = TranslationMap::Swirl;
        cases.push((format!("feedback/{}", fb.label()), p));
    }

    let mut renderer = WgpuVisualizerRenderer::new(&device, &queue, width, height, false);
    let metrics = renderer.metrics();
    println!("simulation {}x{}", metrics.sim_width, metrics.sim_height);

    let mut total_ms = 0.0_f64;
    for (name, preset) in &cases {
        let config = preset.render_configuration();
        // Warm-up (pipeline compile, first-touch allocations).
        for _ in 0..3 {
            let mut wf = waveform;
            wf.sequence += 1;
            renderer.render_frame(&device, &queue, &config, &features, &wf, 1.0 / 60.0);
        }
        device.poll(wgpu::Maintain::Wait);

        let start = Instant::now();
        for f in 0..frames {
            let mut wf = waveform;
            wf.sequence = f as u64;
            renderer.render_frame(&device, &queue, &config, &features, &wf, 1.0 / 60.0);
        }
        device.poll(wgpu::Maintain::Wait);
        let ms = start.elapsed().as_secs_f64() * 1000.0 / frames as f64;
        total_ms += ms;
        println!("{name:<28} {ms:9.3} ms/frame  {:8.1} fps", 1000.0 / ms);
    }
    println!(
        "{:<28} {:9.3} ms/frame (mean over {} cases)",
        "TOTAL",
        total_ms / cases.len() as f64,
        cases.len()
    );
}
