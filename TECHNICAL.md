# MyeKraken Technical Overview (`rust-wgpu` Branch)

## Overall Summary

**MyeKraken** is a cross-platform real-time audio visualizer inspired by the classic Cthugha aesthetic—implemented cleanly from scratch in **Rust (Edition 2024)** using **wgpu (WGSL)** for GPU compute rendering, **egui / eframe** for the collapsible control inspector and floating Diagnostics HUD, **cpal** and **symphonia** for cross-platform audio input and file playback, **realfft** for spectral DSP, and a focused **Swift ScreenCaptureKit FFI static library** (`swift/MacScreenCapBridge/`) on macOS for system and per-application audio capture.

Rather than mechanically porting legacy DOS routines or carrying dozens of near-duplicate variants, MyeKraken uses a **curated, orthogonal pipeline**: a compact set of genuinely distinct composable stages (`12` waves, `10` feedback dynamics, `7` procedural translation warps, `9` centered display transforms, `6` seed-time intensity tables, and `12` pure-black-anchored color palettes) paired with continuous real-time parameters (`Animation Speed`, `Audio Influence`, `Intensity`, `Warp`, `Rotation`, `Diffusion`, `Decay`, `Symmetry`, and `Attractor Center X/Y`) plus **Classic Overwrite** seeding and an optional **Classic 320×200 Grid** nearest-neighbor simulation mode.

All algorithms, shaders, palettes, intensity curves, and translation maps are clean-room implementations derived from the behavioral contracts in [SPEC-DSP.md](SPEC-DSP.md), [SPEC-RENDERING.md](SPEC-RENDERING.md), [SPEC-PORTING.md](SPEC-PORTING.md), and [cthugha-clean-room-review.md](cthugha-clean-room-review.md). No original Cthugha source code or binary assets are included.

### End-to-End Runtime Architecture

```mermaid
flowchart LR
    A[Audio Source<br/>cpal Mic / symphonia File /<br/>macOS ScreenCaptureKit FFI] --> B[RealtimeAudioHub<br/>Lock-Free SPSC Ring +<br/>320-Sample Stereo Store]
    B --> C[AudioAnalyzer<br/>2048-pt realfft,<br/>Perceptual AGC & Onsets]
    B --> E[WgpuVisualizerRenderer<br/>60+ FPS Compute Loop +<br/>Waveform AGC + Wave Sim]
    C --> E
    E --> F[translate_kernel<br/>Optional UV Warp]
    F --> G[feedback_kernel<br/>Advection, Diffusion, Decay]
    G --> H[wave_kernel<br/>Audio Seed + Table Lookup]
    H --> I[present_kernel<br/>Display Fold + Palette]
    I --> J[eframe / egui Canvas +<br/>Diagnostics HUD & Inspector]
```

### Cargo Workspace Layout

| Crate / Directory | Responsibility |
|---|---|
| `crates/myekraken-core` | Pure-Rust, zero-GPU, zero-OS-audio core: `ShaderTypes` (`bytemuck`), `AudioRingBuffer`, `StereoWaveformSnapshotStore`, `RealtimeAudioHub`, `AudioAnalyzer` (`realfft`), `WaveSimulationState`, `VisualPreset` v3 + migration, `PresetStore`, `PresetRandomizer`, `AutomaticSelectionController`, `PaletteLibrary`, `IntensityTableLibrary`. |
| `crates/myekraken-render` | Portable `wgpu` 24 compute pipeline (`WgpuVisualizerRenderer`) and single-source WGSL shaders (`visualizer.wgsl`) targeting Metal, Direct3D 12, and Vulkan with zero optional adapter features. |
| `crates/myekraken-audio` | Cross-platform audio capture and coordination (`AudioCoordinator`, `CpalInputSource`, `FileAudioSource`, `SavedFileStore`, plus macOS `MacScreenCapSource` FFI wrapper and `build.rs` Swift bridge compilation). |
| `crates/myekraken-app` | Desktop GUI binary (`myekraken`) built on `eframe` + `egui` (`wgpu` backend), registering `WgpuVisualizerRenderer`'s `Rgba8Unorm` output directly as a zero-copy native `egui::TextureId`. |
| `swift/MacScreenCapBridge` | Minimal macOS-only C ABI header (`myekraken_screencap_ffi.h`) and Swift ScreenCaptureKit static bridge (`MacScreenCapBridge.swift`). |

### Core Engineering Invariants
- **Real-time audio safety:** `CpalInputSource`, `RealtimeAudioHub`, `AudioRingBuffer`, and `StereoWaveformSnapshotStore` perform zero locks, zero heap allocations, zero logging, and zero UI/GPU work on the hot sample callback path. `FileAudioSource`'s `cpal` output callback uses non-blocking `try_lock()` and preallocated tap buffers (never blocking the audio thread). `MacScreenCapBridge` runs on its dedicated serial `DispatchQueue` with preallocated 16 KB `AudioBufferList` storage and 8192-frame chunking.
- **Strict single-writer concurrency & ARM64 memory ordering:** `AudioRingBuffer` separates `write_counter` and `read_counter` ownership across threads; `StereoWaveformSnapshotStore` uses explicit `fence(Release)` / `fence(Acquire)` barriers around seqlock word writes/reads and a CAS-max `min_valid_discontinuity` floor to guarantee tear-free reads and instant invalidation on stop or source switch.
- **Compile-time verified GPU ABI:** `ShaderRenderUniforms` (144 bytes), `ShaderWaveformBuffer` (2,560 bytes), and `ShaderWaveState` (1,744 bytes) derive `bytemuck::{Pod, Zeroable}` with `const` size and alignment assertions matching `visualizer.wgsl` layout verbatim (pure `u32`/`f32`, avoiding `u64` WGSL incompatibilities).
- **Portable `Rgba16Float` simulation & optional retro pixel grid:** Intermediate simulation textures use core WebGPU `Rgba16Float` (`STORAGE_BINDING | TEXTURE_BINDING`, scalar intensity stored in `.r`), ensuring both compute writes and bilinear hardware filtering on Metal, D3D12, Vulkan, WARP, and Lavapipe with zero optional GPU features. Optional **Classic 320×200 Grid** mode dynamically resizes simulation textures to `400 × clamp(round(400 / aspect), 180, 320)` with nearest-neighbor sampling and unbiased golden-ratio temporal dithering (`resolve_advected_uv`) so sub-texel motion never stalls at low speeds.
- **Time-scaled evolution:** A continuous `sim_time` clock and exponential decay scaling allow `Animation Speed` (`0.10×–2.00×`) to slow down to classic DOS pacing while presenting smoothly at native display refresh rates.

---

## 1. Audio Capture & Source Coordination (`myekraken-audio` + `MacScreenCapBridge`)

### Executive Summary
MyeKraken supports hardware audio inputs (`cpal`), local looping audio files (`symphonia` + `cpal`), and on macOS full system audio and per-application capture (`ScreenCaptureKit` via a static Swift FFI bridge)—all unified behind a generation-guarded `AudioCoordinator`.

### Purpose
Decouple OS-specific capture APIs, decoder threads, and permission flows from DSP analysis and rendering so source switching, disconnects, or stopping never race or leak stale audio.

### Technical Overview
- **Source Coordination (`crates/myekraken-audio/src/lib.rs`):**
  - `AudioCoordinator` owns the active `Box<dyn AudioSource>`, `AppStatus` (`Idle`, `RequestingPermission`, `Running`, `Failed(String)`), and a monotonic `generation` counter so asynchronous error events from a previously stopped source are ignored.
  - Every `select()` and `stop()` resets downstream `RealtimeAudioHub` buffers via `AudioDiscontinuitySink` (`SourceChanged` / `Stopped`).
  - `SavedFileStore` persists imported audio file paths atomically (via `tempfile::NamedTempFile::persist`) in the platform local data directory (`files.json`), deduplicating re-imports and pruning missing paths on enumeration.
- **Hardware Inputs (`crates/myekraken-audio/src/cpal_input.rs`):**
  - Enumerates host input devices via `cpal` (CoreAudio on macOS, WASAPI on Windows, ALSA/PipeWire on Linux) and opens `F32` or `I16` input streams directly into `RealtimeSampleSink::write_stereo` with preallocated deinterleave scratch buffers.
- **Looping Audio Files (`crates/myekraken-audio/src/file_source.rs`):**
  - Uses `symphonia` (`all-codecs`, `all-formats`) on a dedicated decoder thread to decode and linearly resample local audio files to match the host output device sample rate, dynamically resizing `SampleBuffer<f32>` if variable packet sizes grow, and looping seamlessly at EOF.
  - Feeds `cpal` default audio output while tapping stereo PCM into `RealtimeSampleSink` without blocking the audio callback.
- **macOS ScreenCaptureKit FFI Bridge (`swift/MacScreenCapBridge/`, `crates/myekraken-audio/build.rs`, `macos_screencap.rs`):**
  - `build.rs` compiles `MacScreenCapBridge.swift` with `xcrun swiftc -O -parse-as-library -emit-library -static -import-objc-header myekraken_screencap_ffi.h` and links `ScreenCaptureKit`, `CoreGraphics`, `CoreMedia`, `CoreAudio`, `Foundation`, and `/usr/lib/swift`.
  - Exports C ABI functions (`mk_sc_has_permission`, `mk_sc_request_permission`, `mk_sc_list_sources`, `mk_sc_free_source_list`, `mk_sc_start_system`, `mk_sc_start_application`, `mk_sc_stop`).
  - `mk_sc_stop` flips an `Atomic<Bool>`, stops `SCStream`, and executes `sampleQueue.sync {}` before returning so Rust can safely drop the boxed `CallbackContext` with zero use-after-free window; Rust callbacks wrap execution in `std::panic::catch_unwind`.

---

## 2. Lock-Free Real-Time Audio Transport (`myekraken-core::ring_buffer`)

### Executive Summary
Captured audio flows from OS audio threads to the FFT analyzer and `wgpu` renderer through lock-free, preallocated shared buffers—delivering both continuous mono PCM for spectral analysis and exact 320-sample stereo frames for direct waveform visualization.

### Purpose
Isolate real-time audio callbacks from CPU/GPU jitter while guaranteeing zero data races, zero heap allocations on the hot path, and immediate invalidation on overflows, sample-rate changes, or stop.

### Technical Overview (`crates/myekraken-core/src/ring_buffer.rs`)
- **`AudioRingBuffer` (SPSC):**
  - Fixed-capacity `Vec<f32>` using `UnsafeCell` slots guarded by atomic `write_counter` (producer-only) and `read_counter` (consumer-only).
  - Enforces **drop-newest** overflow semantics (writing only up to `capacity - unread`, incrementing `dropped_counter` and `discontinuity_counter`).
  - Sample-rate changes and `reset()` advance an atomic `discard_floor` via CAS-max so `available_count()` drops immediately to `0`.
- **`StereoWaveformSnapshotStore` & `RealtimeAudioHub`:**
  - `RealtimeAudioHub` sanitizes non-finite input samples to `0.0`, downmixes stereo to mono into `analysis_ring`, and assembles exact **320-sample stereo frames** into `StereoWaveformSnapshotStore`.
  - `StereoWaveformSnapshotStore` packs 1,290 `AtomicU64` words in a lock-free seqlock with explicit `fence(Ordering::Release)` (writer) and `fence(Ordering::Acquire)` (reader) barriers.
  - `clear(min_discontinuity)` advances `min_valid_discontinuity` via a CAS-max loop so stopped or stale audio immediately returns a zeroed `StereoWaveformFrame`.

---

## 3. Spectral, Onset & AGC Analysis Engine (`myekraken-core::analyzer`)

### Executive Summary
A dedicated background Rust worker thread runs a 2048-point real FFT (`realfft`) with 50% overlap, turning raw PCM into smoothed `rms`, `peak`, perceptually weighted `bass`/`mid`/`treble` bands, a 32-band logarithmic RTA spectrum, spectral `flux`, and beat `transient` impulses—with built-in Automatic Gain Control (AGC) for consistent sensitivity across quiet mics and loud tracks.

### Purpose
Produce stable, musically expressive control signals matching `SPEC-DSP.md` identically across all operating systems without depending on Apple-only `Accelerate/vDSP`.

### Technical Overview (`crates/myekraken-core/src/analyzer.rs`)
- **FFT Normalization Parity:** Uses `realfft::RealFftPlanner<f32>` (2048-pt real FFT, 1024-sample hop, Hann window) scaled by `2.0 / 2048.0` to match Apple `vDSP` real FFT magnitude scaling verbatim, keeping all downstream constants identical.
- **Unwindowed Levels & AGC:** Computes `rms` and `peak` before Hann windowing, applies a `-54 dBFS` (`0.002`) noise gate and a fast-attack / slow-release (`2.2 s`) peak envelope (`agc_envelope`) with `14×` max gain cap.
- **Perceptual Bands & Ratio Onset Detection:** Computes L2 / Parseval band magnitude (`sqrt(sum(m²))`) across `bass` (`30–250 Hz`), `mid` (`250–4000 Hz`), `treble` (`4000–18000 Hz`), and 32 logarithmic RTA bands (`30 Hz–18 kHz`) with perceptual high-frequency tilt and `pow(..., 0.65)` display shaping. Measures positive spectral flux above an 8-hop `1.25×` moving baseline for volume-independent `transient` detection.
- **Non-Deadlocking Lifecycle:** Uses atomic `running` + `generation` state and a bounded sleep/drain worker thread (`myekraken-audio-analyzer`) that joins cleanly on `stop()` / `Drop`, publishing snapshots into `AudioFeatureSnapshotStore` and telemetry into `AudioAnalyzerMetrics`.

---

## 4. Portable `wgpu` Rendering Pipeline & WGSL Shaders (`myekraken-render`)

### Executive Summary
The visual engine evolves a persistent floating-point intensity field through up to four alias-free WGSL compute passes—applying optional pre-flame UV translation warps, neighborhood feedback/decay, audio wave seeding with seed-time intensity tables, and centered display folding with 256-stop palette colorization—into a live `Rgba8Unorm` texture presented directly inside `egui`.

### Purpose
Deliver bit-consistent, high-FPS Cthugha visuals across macOS (Metal), Windows (Direct3D 12 / Vulkan), and Linux (Vulkan) from a single shader source (`visualizer.wgsl`).

### Technical Overview (`crates/myekraken-render/src/lib.rs`, `visualizer.wgsl`, `crates/myekraken-core/src/wave_sim.rs`)
- **Alias-Free 4-Pass Execution (`WgpuVisualizerRenderer`):**
  - Maintains three `Rgba16Float` simulation textures (`A`, `B`, `scratch`) and one `Rgba8Unorm` `present_output` texture (`STORAGE_BINDING | TEXTURE_BINDING | COPY_SRC`).
  - With translation (`translation_id != 0`): `A → translate_kernel → B → feedback_kernel → scratch → wave_kernel → B → present_kernel → present_output`.
  - Without translation (`TranslationMap::None`): `A → feedback_kernel → scratch → wave_kernel → B → present_kernel → present_output`.
  - Swaps retained index `A ↔ B` after encoding.
  - Without `retro_grid`, the simulation runs at drawable resolution up to `MAX_SIMULATION_PIXELS` (`2560×1600`); larger drawables (4K/5K/6K full screen) scale the simulation down, preserving aspect, and `present_kernel` upsamples it with the linear sampler.
  - Palette and intensity-table buffers are re-uploaded only when their contents change.
- **Dynamic Retro Grid & Sub-Texel Dithering:**
  - When `retro_grid` is enabled, simulation textures resize to `400 × clamp(round(400 / aspect), 180, 320)` (preserving circular proportions for aspect ratios `1.25:1`–`2.22:1`, including `16:10` → `400×250`).
  - `resolve_advected_uv` applies unbiased golden-ratio temporal dithering to sub-texel advection steps before nearest-neighbor sampling so slow animation speeds and quiet audio never freeze motion.
- **Waveform AGC & Persistent Wave Physics:**
  - Before upload, `WgpuVisualizerRenderer` normalizes the 320-sample stereo waveform with a `-55 dBFS` noise gate and soft `tanh` AGC (up to `14×` gain) and steps `WaveSimulationState` (`scanSweep`, `lightning`, `fireFlies`, `zippy`, `pyro`, `warp`) using `speed_multiplier`-scaled `dt` (`0.10×–2.00×`).
- **WGSL Compute Kernels (`visualizer.wgsl`):**
  - `translate_kernel`: All 7 translation warps anchored at `(center_x, center_y)` with audio-surged, speed-scaled warp strength.
  - `feedback_kernel`: All 10 feedback dynamics (`flameUp`, `flameSide`, `water`, `skyline`, `weird`, `rippleShear`, `fade`, `solarFlame`, `oilShimmer`, `chromeCell`) with exponential speed-compensated decay `pow(base_decay, speed)` and diffusion `1 - pow(1 - raw_diffusion, speed)`.
  - `wave_kernel` / `wave_tiled_kernel`: All 12 waves (including `filledRibbon`) with seed-time 256-entry intensity table lookup and both additive (`max`) and **Classic Overwrite** (`mix`) compositing (shared `wave_commit`). `lissajous`, `lightning` and `pyro` run in `wave_tiled_kernel` (`wave_uses_tiled_kernel`): each 8×8 workgroup builds the frame's primitive geometry once in workgroup memory and flags only the primitives whose reach overlaps the tile, so pixels skip primitives that cannot change their result. The other 9 waves use the barrier-free `wave_kernel`.
  - `present_kernel`: All 9 centered `DisplayTransform` UV folds around `(0.5, 0.5)`, 256-stop RGBA palette mapping, black-preserving `palette_modulation`, and post-palette RGB `gamma` (`0.40–2.20`, default `1.00`) output shaping.

---

## 5. Curated Effect Registries, Palettes & Presets (`myekraken-core::presets`)

### Executive Summary
Effects are organized into six compact registries with deterministic shader IDs, 12 pure-black-anchored palettes, 11 curated built-in presets, deterministic `SplitMix64` randomization with per-field locks, and schema v3 JSON persistence with automatic v1/v2 migration.

### Purpose
Guarantee every selectable option produces a distinct visual change while preserving backward-compatible preset files across versions and platforms.

### Technical Overview (`crates/myekraken-core/src/presets.rs`)
- **Curated Registries:** `12` `WaveEffect`s, `10` `FeedbackEffect`s, `7` `TranslationMap`s (`None == 0`), `9` `DisplayTransform`s, `6` `ColorTable`s, `12` `Palette`s (`black` exact `(0, 0, 0, 1)` at index `0`).
- **11 Built-In Presets:** Fixed deterministic UUIDs protected from deletion (`Classic Fire`, `Orbital Vortex`, `Lissajous Kaleidoscope`, `Pyro Burst`, `Warp Tunnel`, `Zippy Plasma`, `Skyline Lightning`, `Blue Fire`, `Metallic Lightning`, `Solar Flare`, `Oil Shimmer`).
- **Atomic Persistence & Migration (`PresetStore`):** Writes user presets atomically via `tempfile::NamedTempFile::persist` into the platform local data directory (`presets.json`) and migrates legacy v1/v2 enum raw values cleanly on load.
- **Track-Transition Auto-Selection (`AutomaticSelectionController`):** Watches live audio energy across real time (`dt`), arms after sustained silence between tracks (configurable `Silence Gap`, default `2.0 s`, range `0.5–5.0 s`), stays quiet during extended pauses without repeatedly firing, and triggers a single randomization of unlocked main effects the instant the next song begins (respecting global Lock).

---

## 6. Cross-Platform `egui` UI, Diagnostics HUD & Packaging (`myekraken-app`)

### Executive Summary
The desktop application renders the `wgpu` visualizer edge-to-edge behind a collapsible right-hand `egui` inspector, a persistent top-left floating Diagnostics HUD (with live 32-band RTA spectrum), bottom-left quick toggles, native OS file picker (`rfd`), and single-key Cthugha controls.

### Purpose
Deliver one consistent, responsive desktop interface across macOS, Windows, and Linux with zero GPU readback overhead on the live presentation path.

### Technical Overview (`crates/myekraken-app/src/main.rs`, `Scripts/bundle-macos-rust.sh`)
- **Zero-Copy Texture Presentation:** Registers `WgpuVisualizerRenderer::present_view()` (a linear `Rgba16Float` texture with `view_formats: &[]`, written by `present_kernel` via exact `linear_from_srgb` encoding so `egui-wgpu`'s `gamma_from_linear_rgba` fragment shader reproduces exact sRGB palette colors with zero double-gamma lift, zero dark-shadow banding, and zero D3D12 `view_formats` format-casting) directly with `eframe::egui_wgpu::Renderer::register_native_texture`, drawing the live GPU texture full-bleed inside `egui::CentralPanel`.
- **Safe Viewport & Shortcut Handling:** Captures global shortcuts (`⌘I`/`Ctrl+I`, `⌘D`/`Ctrl+D`, `⌘,`/`Ctrl+,`, `⌘1`/`Ctrl+1`, `⌘F`/`Ctrl+F`/`F11`, `⌘R`/`Ctrl+R`) and single-key Cthugha canvas keys (`w`, `f`, `!`, `p`, `t`, `d`, `s`, `o`, `c`, `b`, `L`, `Space`) while deferring `ViewportCommand::Fullscreen` outside `ctx.input(...)` closures to prevent `egui::Context` `RwLock` reentrancy deadlocks.
- **Split Inspector, Advanced Parameters & Diagnostics HUD:** On startup, MyeKraken automatically selects and starts the OS preferred system-audio source (ScreenCaptureKit System Audio on macOS when authorized, or loopback/monitor/default input on Windows/Linux). The right-hand **Inspector** panel includes grouped audio source controls (with macOS Screen & System Audio permission button + auto-refresh/auto-start on window focus), preset CRUD, **Change on New Song** / Lock / Randomize, the 7 lockable main Effects controls (`Wave`, `Feedback`, `Translation`, `Display`, `Table`, `Palette`, `Palette Modulation`) plus **Classic Overwrite** and **Classic 320×200 Grid** toggles—each with descriptive hover help popovers—and an **Advanced** toggle button (`⌘,`/`Ctrl+,`) that opens a companion **Advanced Parameters** panel (`Animation Speed`, `Audio Influence`, `Intensity`, `Warp`, `Rotation`, `Diffusion`, `Decay`, `Symmetry`, `Attractor Center X/Y` with Reset, `Display Gamma` `0.40–2.20` with Reset, and `Track Transition` `Silence Gap` `0.5–5.0 s` with Reset; all preserved during randomization). The floating translucent Diagnostics HUD displays FPS, source, audio sequence, RMS/Peak, live 32-band RTA bar meter, `B / M / T / F / Beat` readouts, analyzer latency/drops/discontinuities/backlog, and simulation/canvas resolutions.
- **macOS App Bundle (`Scripts/bundle-macos-rust.sh`):** Compiles `myekraken-app` in `--release`, builds `build/MyeKraken.app` with `Config/Info.plist`, compiles `MyeKraken/Resources/Assets.xcassets` via `actool` into `AppIcon.icns` + `Assets.car`, and signs with `designated => identifier "com.myekraken.MyeKraken"` and `Config/MyeKraken.entitlements`.

---

## 7. Automated Verification (`cargo test --workspace`)

### Executive Summary
A 13-test automated workspace suite validates real-time concurrency invariants, spectral DSP and AGC behavior, local WAV file playback and stop-reset cleanup, preset migration, and live offscreen `wgpu` compute output across every single curated wave, feedback, translation, display transform, intensity table, palette, overwrite carving, and retro-grid mode.

### Purpose
Catch regressions in thread safety, DSP math, WGSL shader validation, or visual distinctness automatically on every build.

### Technical Overview
- **`crates/myekraken-core/tests/core_tests.rs` (7 tests):** Ring buffer wraparound/drop-newest/discontinuities, multi-threaded concurrent overflow/reset stress, `RealtimeAudioHub` stereo assembly/NaN sanitization/reset invalidation, `AudioAnalyzer` sine band isolation/AGC/impulse/silence/restart safety, built-in presets & registry counts, v1/v2→v3 preset migration/determinism/locks/CRUD, and `AutomaticSelectionController` debounce & lock behavior.
- **`crates/myekraken-audio/tests/audio_tests.rs` (2 tests):** `SavedFileStore` atomic persistence/deduplication/pruning, and `AudioCoordinator` error handling + live `FileAudioSource` WAV decoding into `RealtimeAudioHub` + clean stop invalidation.
- **`crates/myekraken-render/tests/gpu_acceptance_tests.rs` (4 headless `wgpu` GPU suites):** Verifies intra-stage pairwise distinctness and finiteness across all `10` feedbacks, `12` waves, `7` translations (plus `.none` identity), `9` displays (plus horizontal/vertical/quadrant symmetry), `6` seed-time color tables (confirming pure-black unseeded backgrounds), and `12` palettes (confirming exact black index `0` and black-preserving `palette_modulation`), plus Classic Overwrite dark carving, Retro Grid nearest-neighbor upscaling, sub-texel retro advection, `simulation_dimensions` clamping, center offset, audio influence, and speed scaling.
