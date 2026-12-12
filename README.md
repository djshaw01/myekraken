# MyeKraken

**MyeKraken** is a cross-platform real-time audio visualizer inspired by the classic Cthugha aesthetic, built cleanly from scratch in **Rust**, **wgpu (WGSL)**, **egui/eframe**, **cpal**, **symphonia**, **realfft**, and a small **Swift ScreenCaptureKit FFI bridge** on macOS.

## Executive Summary

MyeKraken transforms live microphone input, system/application audio, or local audio files (`WAV`, `MP3`, `FLAC`, `AAC`, `OGG`, `M4A`, `AIFF`) into fluid, persistent real-time visuals at 60+ FPS. Rather than dozens of redundant variants, it pairs a curated set of orthogonal composable stages—**12 wave generators**, **10 feedback dynamics**, **7 procedural translation warps**, **9 centered display transforms**, **6 seed-time intensity tables**, and **12 pure-black-anchored color palettes** (including classic Cthugha-inspired **Blue Fire**, **Solar**, **Metallic Chrome**, and **Oil Slick** ramps)—with continuous real-time controls for **Animation Speed**, **Audio Influence**, **Attractor Center (X/Y)**, **Display Gamma**, **Intensity**, **Warp**, **Rotation**, **Diffusion**, **Decay**, and **Symmetry**, plus **Classic Overwrite** seeding and a **Classic 320×200 Grid** retro pixel mode. Built-in perceptual Automatic Gain Control (AGC), a floating 32-band spectrum Diagnostics HUD, 11 curated built-in presets, and live single-key Cthugha controls make it responsive across everything from quiet room microphones to full-volume music playback.

For a full architectural and facility-by-facility breakdown, see [TECHNICAL.md](TECHNICAL.md) and the three portable specification documents ([SPEC-DSP.md](SPEC-DSP.md), [SPEC-RENDERING.md](SPEC-RENDERING.md), [SPEC-PORTING.md](SPEC-PORTING.md)).

---

## Prebuilt Releases (GitHub Actions)

Merging a pull request into `main` automatically runs [.github/workflows/release.yml](.github/workflows/release.yml) (also runnable manually via **Actions → Release Build → Run workflow** as a draft release) and publishes signed/checksummed installers with `SHA256SUMS.txt`:

- **macOS (Universal — Apple Silicon & Intel, Metal):** `MyeKraken-<ver>-macos-universal.dmg` (drag `MyeKraken.app` to Applications)
- **Windows x64 / ARM64:** `MyeKraken-<ver>-windows-x64.msi` and `MyeKraken-<ver>-windows-arm64.msi` (WiX v5 MSI installers)
- **Linux x86_64 / ARM64 (Debian / Ubuntu):** `myekraken_<ver>_amd64.deb` and `myekraken_<ver>_arm64.deb` — install locally with `sudo apt install ./myekraken_<ver>_amd64.deb` (or `_arm64.deb`)

*(For macOS Apple Developer ID signing & notarization in CI, configure optional repository secrets `APPLE_CERT_P12_BASE64`, `APPLE_CERT_PASSWORD`, `APPLE_SIGNING_IDENTITY`, `APPLE_NOTARY_KEY_BASE64`, `APPLE_NOTARY_KEY_ID`, and `APPLE_NOTARY_ISSUER_ID`; without them, CI uses ad-hoc designated-requirement signing.)*

---

## Build & Run by Platform

All platforms require **Rust 1.85 or later** (Edition 2024) and **Git**. Verify your Rust toolchain at any time with `rustc --version` and `cargo --version`.

---

### macOS (15.0+ — Apple Silicon or Intel, Metal via `wgpu`)

#### 1. Install Prerequisites
- **Xcode Command Line Tools** (provides `swiftc` for the ScreenCaptureKit bridge, `actool` for `AppIcon.icns`, `codesign`, and `make`):
  - Run `xcode-select --install`
- **Rust 1.85+ & Cargo** (choose either option):
  - **Recommended (`rustup`):** Run `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh` and restart your terminal (or run `source "$HOME/.cargo/env"`).
  - **Homebrew:** Run `brew install rust`.

#### 2. Clone the Repository
- Run `git clone https://github.com/djshaw01/myekraken.git`
- Run `cd myekraken`

#### 3. Build, Test & Run
Building the signed `.app` bundle packages the release binary with `Config/Info.plist`, the compiled Blue Fire Kraken `AppIcon.icns`, and a stable designated-requirement ad-hoc signature so macOS Microphone and Screen & System Audio Recording permissions persist across rebuilds:

- **Build & sign `build/MyeKraken.app`:** Run `make build` (or `./Scripts/bundle-macos-rust.sh`)
- **Launch the app:** Run `open build/MyeKraken.app` (or `make run`)
- **Run all automated unit, audio, and headless GPU tests (14 suites):** Run `make test` (or `cargo test --workspace --locked`)
- **Run dependency & CVE security audit:** Run `make audit` (or `python3 Scripts/audit-crates.py`)
- **Clean build artifacts:** Run `make clean`
- **Quick dev run without `.app` bundle:** Run `cargo run --release --locked -p myekraken-app` *(note: macOS Screen & System Audio Recording requires running the signed `build/MyeKraken.app` bundle)*

---

### Windows (10/11 — x86_64 or ARM64, Direct3D 12 / Vulkan via `wgpu`)

#### 1. Install Prerequisites
- **Git for Windows:**
  - Install via `winget install Git.Git` or download from https://git-scm.com/download/win
- **Visual Studio Build Tools (MSVC C++ linker & Windows SDK):**
  - **x86_64 Windows:** Install with the C++ workload included via `winget install Microsoft.VisualStudio.2022.BuildTools --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"`
  - **ARM64 Windows:** Include the ARM64 MSVC component via `winget install Microsoft.VisualStudio.2022.BuildTools --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.Tools.ARM64 --includeRecommended"`
  - *(Note: Running `winget install Microsoft.VisualStudio.2022.BuildTools` without `--override` installs only the empty installer shell with no C++ linker. If you already ran it without `--override`, open **Visual Studio Installer** from the Start Menu, click **Modify** on **Visual Studio Build Tools 2022**, check **Desktop development with C++** — and on ARM64 Windows also check **MSVC v143 - VS 2022 C++ ARM64/ARM64EC build tools (Latest)** under Individual Components — then click **Modify** and open a **new** PowerShell window.)*
- **Rust 1.85+ & Cargo (`rustup`):**
  - Install via `winget install Rustlang.Rustup` or download `rustup-init.exe` from https://rustup.rs and accept the default MSVC toolchain.
  - Open a **new** PowerShell or Command Prompt window and confirm `rustc --version` reports `1.85.0` or newer.
- **GPU Drivers:**
  - Direct3D 12 is built into Windows 10/11; ensure your NVIDIA, AMD, or Intel graphics driver is up to date (Vulkan is also supported automatically by `wgpu`).

#### 2. Clone the Repository
In PowerShell or Command Prompt:
- Run `git clone https://github.com/djshaw01/myekraken.git`
- Run `cd myekraken`

#### 3. Build, Test & Run
- **Run all automated unit, audio, and headless GPU tests:** Run `cargo test --workspace --locked`
- **Run dependency & CVE security audit:** Run `python Scripts\audit-crates.py`
- **Build optimized release executable (`target\release\myekraken.exe`):** Run `cargo build --release --locked -p myekraken-app`
- **Build & launch directly:** Run `cargo run --release --locked -p myekraken-app` (or double-click `target\release\myekraken.exe`)
- **Clean build artifacts:** Run `cargo clean`

---

### Linux (x86_64 or ARM64, Vulkan via `wgpu`)

#### 1. Install Prerequisites
Install a C compiler, `pkg-config`, ALSA development headers (required by `cpal` / `alsa-sys`), Vulkan GPU drivers, and `xdg-desktop-portal` (used by `rfd` / `ashpd` for the native **Add File…** picker):

- **Ubuntu / Debian:**
  - Run `sudo apt update`
  - Run `sudo apt install -y curl git build-essential pkg-config libasound2-dev libxkbcommon-dev libwayland-dev mesa-vulkan-drivers vulkan-tools xdg-desktop-portal`
  - *(If using an NVIDIA GPU, install your distro's proprietary NVIDIA Vulkan driver instead of relying on Mesa.)*
- **Fedora / RHEL-family:**
  - Run `sudo dnf install -y git gcc gcc-c++ pkgconf-pkg-config alsa-lib-devel libxkbcommon-devel wayland-devel mesa-vulkan-drivers vulkan-tools xdg-desktop-portal`
- **Arch Linux / Manjaro:**
  - Run `sudo pacman -S --needed git base-devel pkgconf alsa-lib libxkbcommon wayland vulkan-icd-loader xdg-desktop-portal` *(plus your GPU's Vulkan driver package such as `vulkan-radeon`, `vulkan-intel`, or `nvidia-utils`)*
- **Rust 1.85+ & Cargo (`rustup`):**
  - Run `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`
  - Load Cargo into your current shell with `source "$HOME/.cargo/env"` and confirm `rustc --version` is `1.85.0` or newer.

#### 2. Clone the Repository
- Run `git clone https://github.com/djshaw01/myekraken.git`
- Run `cd myekraken`

#### 3. Build, Test & Run
- **Run all automated unit, audio, and headless GPU tests:** Run `cargo test --workspace --locked` *(or `make test`)*
- **Run dependency & CVE security audit:** Run `python3 Scripts/audit-crates.py` *(or `make audit`)*
- **Build optimized release binary (`target/release/myekraken`):** Run `cargo build --release --locked -p myekraken-app` *(or `make build`)*
- **Build & launch directly:** Run `cargo run --release --locked -p myekraken-app` *(or `make run`)*
- **Clean build artifacts:** Run `cargo clean` *(or `make clean`)*

#### Troubleshooting Linux Vulkan / Wayland
- Confirm Vulkan is working with `vulkaninfo --summary`. If no hardware GPU is present (e.g. a VM), `mesa-vulkan-drivers` includes the Lavapipe software Vulkan driver.
- If running under Wayland and you prefer XWayland, launch with `WINIT_UNIX_BACKEND=x11 cargo run --release --locked -p myekraken-app`.

---

## Supply-Chain Security & Auditing

All direct crate dependencies in `Cargo.toml` are exact-pinned (`=x.y.z`), `Cargo.lock` commits SHA-256 checksums for every resolved `crates.io` dependency, and all standard build/test commands enforce `--locked` so unreviewed dependency drift fails fast.

- **Zero-install audit (pinning + SHA-256 lockfile + live OSV/RustSec CVE check):** Run `make audit` (or `python3 Scripts/audit-crates.py`)
- **Optional full RustSec & policy CLI tools:** Install once with `cargo install cargo-audit --locked` and `cargo install cargo-deny --locked`; `make audit` automatically runs both against `deny.toml` when present.
- **Automated CI checks:** `.github/workflows/security-audit.yml` runs lockfile/OSV scanning, `cargo-audit`, and `cargo-deny` on every push, PR, and weekly schedule.
- See [security-audit.md](security-audit.md) for the latest dependency security audit synopsis.

---

## Audio Sources & Permissions

MyeKraken supports audio capture from the **Audio Source** panel in the inspector:

- **Input Devices (macOS, Windows, Linux):** Microphones, line inputs, USB interfaces, and loopback/virtual devices via `cpal`.
  - **macOS:** Prompts for **Microphone** access on first use.
  - **Windows:** Ensure microphone access is enabled under **Settings → Privacy & security → Microphone**. To visualize desktop playback on Windows, enable **Stereo Mix** in Windows Sound Control Panel or route output through a virtual loopback device (e.g., VB-Cable) and select it as an Input Device. *(Native WASAPI loopback capture is specified in [SPEC-PORTING.md](SPEC-PORTING.md) for a future milestone.)*
  - **Linux:** Selects ALSA / PipeWire / PulseAudio input sources exposed through `cpal`. On PipeWire/PulseAudio desktops, you can route a desktop monitor source to MyeKraken using `pavucontrol` or `qpwgraph`.
- **System Audio & Applications (macOS):** Captures full system output or a single running app via ScreenCaptureKit through `swift/MacScreenCapBridge`. Launch the signed `build/MyeKraken.app`, click **Enable System Audio…** in the inspector, and enable **MyeKraken** under **System Settings → Privacy & Security → Screen & System Audio Recording** (top list), then switch back to MyeKraken (sources auto-refresh on focus).
- **Audio Files (macOS, Windows, Linux):** Click **Add File…** in the Audio Source section to open any local `WAV`, `MP3`, `FLAC`, `M4A`, `AAC`, `OGG`, or `AIFF` file and loop it with real-time speaker playback and audio tapping via `symphonia` + `cpal`.

---

## Controls & Keyboard Shortcuts

### Global Shortcuts
| Shortcut (macOS) | Shortcut (Windows / Linux) | Action |
|---|---|---|
| `⌘I` | `Ctrl+I` | Toggle Inspector (and Advanced Parameters if open) |
| `⌘D` | `Ctrl+D` | Toggle Floating Diagnostics HUD |
| `⌘,` | `Ctrl+,` | Toggle Advanced Parameters Panel |
| `⌘1` | `Ctrl+1` | Toggle Audio Start / Stop |
| `⌘F` (or `F11`) | `Ctrl+F` (or `F11`) | Toggle Full Screen |
| `⌘R` | `Ctrl+R` | Randomize Unlocked Main Effects |

### Live Canvas Shortcuts (When not editing text)
| Key | Action |
|---|---|
| `w` | Next Wave effect |
| `f` | Next Feedback dynamic |
| `!` | Next Translation warp |
| `p` | Next Palette |
| `t` | Next Intensity Table |
| `d` | Next Display Transform |
| `s` | Toggle Palette Modulation |
| `o` | Toggle Classic Overwrite |
| `c` | Toggle Classic 320×200 Grid |
| `b` | Toggle Bottom Quick-Action Buttons |
| `L` | Toggle Lock (unlocking triggers a fresh random combination) |
| `Space` | Randomize unlocked fields |

---

## Documentation

- [TECHNICAL.md](TECHNICAL.md) — Architecture and facility-by-facility technical reference
- [security-audit.md](security-audit.md) — Crate dependency, CVE, and supply-chain hardening audit synopsis
- [SPEC-DSP.md](SPEC-DSP.md) — Lock-free audio transport, FFT, perceptual AGC, and onset detection specification
- [SPEC-RENDERING.md](SPEC-RENDERING.md) — 4-pass GPU compute pipeline, shaders, wave physics, palettes, and presets specification
- [SPEC-PORTING.md](SPEC-PORTING.md) — Cross-platform Rust/`wgpu` porting architecture, OS audio mapping, and macOS ScreenCaptureKit Swift FFI bridge spec
- [cthugha-clean-room-review.md](cthugha-clean-room-review.md) — Clean-room behavioral specification
- [myekraken-conceptualization.md](myekraken-conceptualization.md) — Original product conceptualization

---

## License

MyeKraken is licensed under the [MIT License](LICENSE).

