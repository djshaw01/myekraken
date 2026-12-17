pub mod cpal_input;
pub mod file_source;
pub mod playlist;

pub use playlist::{parse_m3u, PlaylistPlaybackStatus, PlaylistPlayerState, PlaylistTrack};
#[cfg(target_os = "macos")]
pub mod macos_screencap;

use directories::ProjectDirs;
use myekraken_core::{AudioDiscontinuityReason, AudioDiscontinuitySink, RealtimeSampleSink};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use thiserror::Error;
use uuid::Uuid;

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AudioSourceDescriptor {
    InputDevice { name: String },
    SystemAudio { display_id: u32, name: String },
    Application { bundle_id: String, name: String },
    File { id: Uuid, name: String, path: PathBuf },
}

impl AudioSourceDescriptor {
    pub fn display_name(&self) -> String {
        match self {
            Self::InputDevice { name } => name.clone(),
            Self::SystemAudio { name, .. } => name.clone(),
            Self::Application { name, .. } => format!("App: {name}"),
            Self::File { name, .. } => format!("File: {name}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AppStatus {
    Idle,
    RequestingPermission,
    Running,
    Failed(String),
}

#[derive(Clone, Debug)]
pub enum AudioSourceEvent {
    Stopped(String),
}

#[derive(Debug, Error)]
pub enum AudioSourceError {
    #[error("{0}")]
    Unavailable(String),
    #[error("{0}")]
    PermissionDenied(String),
    #[error("{0}")]
    Unsupported(String),
    #[error("{0}")]
    Failed(String),
}

pub trait AudioSource: Send {
    fn stop(&mut self);
}

pub struct AudioCoordinator {
    active: Option<Box<dyn AudioSource>>,
    generation: u64,
    status: AppStatus,
    selected: Option<AudioSourceDescriptor>,
    pending_error: Arc<Mutex<Option<(u64, String)>>>,
}

impl Default for AudioCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioCoordinator {
    pub fn new() -> Self {
        Self {
            active: None,
            generation: 0,
            status: AppStatus::Idle,
            selected: None,
            pending_error: Arc::new(Mutex::new(None)),
        }
    }

    pub fn status(&self) -> AppStatus {
        self.status.clone()
    }

    pub fn selected(&self) -> Option<&AudioSourceDescriptor> {
        self.selected.as_ref()
    }

    /// Polls any asynchronous error emitted by the active capture backend.
    pub fn poll_events(&mut self) -> Option<String> {
        let taken = self.pending_error.lock().ok().and_then(|mut g| g.take());
        if let Some((token, msg)) = taken {
            if token == self.generation {
                if let Some(mut old) = self.active.take() {
                    old.stop();
                }
                self.status = AppStatus::Failed(msg.clone());
                return Some(msg);
            }
        }
        None
    }

    pub fn select<S>(&mut self, descriptor: AudioSourceDescriptor, sink: Arc<S>) -> AppStatus
    where
        S: RealtimeSampleSink + AudioDiscontinuitySink + 'static,
    {
        self.generation = self.generation.wrapping_add(1);
        let token = self.generation;
        if let Some(mut old) = self.active.take() {
            old.stop();
        }
        sink.reset(AudioDiscontinuityReason::SourceChanged);
        self.selected = Some(descriptor.clone());
        self.status = AppStatus::RequestingPermission;

        let err_slot = Arc::clone(&self.pending_error);
        let on_event: Arc<dyn Fn(AudioSourceEvent) + Send + Sync> = Arc::new(move |ev| {
            let AudioSourceEvent::Stopped(msg) = ev;
            if let Ok(mut guard) = err_slot.lock() {
                *guard = Some((token, msg));
            }
        });

        let sample_sink: Arc<dyn RealtimeSampleSink> = sink;
        let result: Result<Box<dyn AudioSource>, AudioSourceError> = match &descriptor {
            AudioSourceDescriptor::InputDevice { name } => {
                cpal_input::CpalInputSource::start(name, sample_sink, on_event)
                    .map(|s| Box::new(s) as Box<dyn AudioSource>)
            }
            AudioSourceDescriptor::File { path, .. } => {
                file_source::FileAudioSource::start(path, sample_sink, on_event)
                    .map(|s| Box::new(s) as Box<dyn AudioSource>)
            }
            #[cfg(target_os = "macos")]
            AudioSourceDescriptor::SystemAudio { display_id, .. } => {
                macos_screencap::MacScreenCapSource::start_system(*display_id, sample_sink, on_event)
                    .map(|s| Box::new(s) as Box<dyn AudioSource>)
            }
            #[cfg(target_os = "macos")]
            AudioSourceDescriptor::Application { bundle_id, .. } => {
                macos_screencap::MacScreenCapSource::start_application(
                    bundle_id,
                    sample_sink,
                    on_event,
                )
                .map(|s| Box::new(s) as Box<dyn AudioSource>)
            }
            #[cfg(not(target_os = "macos"))]
            AudioSourceDescriptor::SystemAudio { .. }
            | AudioSourceDescriptor::Application { .. } => Err(AudioSourceError::Unsupported(
                "System/Application loopback capture for this OS is not enabled in this build."
                    .into(),
            )),
        };

        match result {
            Ok(src) => {
                self.active = Some(src);
                self.status = AppStatus::Running;
            }
            Err(err) => {
                self.status = AppStatus::Failed(err.to_string());
            }
        }
        self.status.clone()
    }

    pub fn select_playlist_track<S>(
        &mut self,
        path: &Path,
        display_name: &str,
        sink: Arc<S>,
        paused: Arc<std::sync::atomic::AtomicBool>,
        finished: Arc<std::sync::atomic::AtomicBool>,
    ) -> AppStatus
    where
        S: RealtimeSampleSink + AudioDiscontinuitySink + 'static,
    {
        self.generation = self.generation.wrapping_add(1);
        let token = self.generation;
        if let Some(mut old) = self.active.take() {
            old.stop();
        }
        sink.reset(AudioDiscontinuityReason::SourceChanged);
        self.selected = Some(AudioSourceDescriptor::File {
            id: Uuid::new_v4(),
            name: display_name.to_string(),
            path: path.to_path_buf(),
        });
        self.status = AppStatus::RequestingPermission;

        let err_slot = Arc::clone(&self.pending_error);
        let on_event: Arc<dyn Fn(AudioSourceEvent) + Send + Sync> = Arc::new(move |ev| {
            let AudioSourceEvent::Stopped(msg) = ev;
            if let Ok(mut guard) = err_slot.lock() {
                *guard = Some((token, msg));
            }
        });

        let sample_sink: Arc<dyn RealtimeSampleSink> = sink;
        match file_source::FileAudioSource::start_with_options(
            path,
            sample_sink,
            on_event,
            false,
            paused,
            finished,
        ) {
            Ok(src) => {
                self.active = Some(Box::new(src));
                self.status = AppStatus::Running;
            }
            Err(err) => {
                self.status = AppStatus::Failed(err.to_string());
            }
        }
        self.status.clone()
    }

    pub fn stop<S: AudioDiscontinuitySink>(&mut self, sink: &S) {
        self.generation = self.generation.wrapping_add(1);
        if let Some(mut old) = self.active.take() {
            old.stop();
        }
        sink.reset(AudioDiscontinuityReason::Stopped);
        self.status = AppStatus::Idle;
    }
}

#[derive(Clone, Debug, Default)]
pub struct DiscoveredSources {
    pub inputs: Vec<AudioSourceDescriptor>,
    pub system: Vec<AudioSourceDescriptor>,
    pub applications: Vec<AudioSourceDescriptor>,
    pub files: Vec<AudioSourceDescriptor>,
    pub screen_capture_authorized: bool,
}

impl DiscoveredSources {
    /// Selects the preferred system-audio capture source for the current OS:
    /// 1. Native OS system-audio loopback (`discovered.system`, e.g., macOS ScreenCaptureKit).
    /// 2. On Windows/Linux, a known OS loopback/monitor input device (e.g., Stereo Mix,
    ///    PipeWire/PulseAudio Monitor, VB-Cable), falling back to the OS default input device.
    pub fn preferred_system_audio(&self) -> Option<AudioSourceDescriptor> {
        #[cfg(target_os = "macos")]
        {
            self.preferred_system_audio_with_fallback(false, None)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let default_name = cpal_input::default_input_device_name();
            self.preferred_system_audio_with_fallback(true, default_name.as_deref())
        }
    }

    /// Deterministic selection logic for startup system audio (exposed for cross-platform testing).
    pub fn preferred_system_audio_with_fallback(
        &self,
        allow_input_fallback: bool,
        default_input_name: Option<&str>,
    ) -> Option<AudioSourceDescriptor> {
        if let Some(sys) = self.system.first() {
            return Some(sys.clone());
        }
        if !allow_input_fallback {
            return None;
        }
        const LOOPBACK_HINTS: &[&str] = &[
            "stereo mix",
            "what u hear",
            "wave out",
            "loopback",
            "cable output",
            "voicemeeter",
            "monitor",
        ];
        if let Some(loopback) = self.inputs.iter().find(|dev| {
            let lower = dev.display_name().to_lowercase();
            LOOPBACK_HINTS.iter().any(|hint| lower.contains(hint))
        }) {
            return Some(loopback.clone());
        }
        if let Some(default_name) = default_input_name {
            if let Some(found) = self
                .inputs
                .iter()
                .find(|dev| dev.display_name() == default_name)
            {
                return Some(found.clone());
            }
        }
        self.inputs.first().cloned()
    }
}

pub fn discover_sources(file_store: &SavedFileStore) -> DiscoveredSources {
    let inputs = cpal_input::list_input_devices();
    let files = file_store.all_descriptors();

    #[cfg(target_os = "macos")]
    let (screen_capture_authorized, system, applications) = {
        let auth = macos_screencap::has_permission();
        if auth {
            let (sys, apps) = macos_screencap::list_sources();
            (true, sys, apps)
        } else {
            (false, Vec::new(), Vec::new())
        }
    };

    #[cfg(not(target_os = "macos"))]
    let (screen_capture_authorized, system, applications) = (true, Vec::new(), Vec::new());

    DiscoveredSources {
        inputs,
        system,
        applications,
        files,
        screen_capture_authorized,
    }
}

pub fn has_screen_capture_permission() -> bool {
    #[cfg(target_os = "macos")]
    {
        macos_screencap::has_permission()
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

pub fn request_screen_capture_permission() -> bool {
    #[cfg(target_os = "macos")]
    {
        macos_screencap::request_permission()
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StoredFileEntry {
    name: String,
    path: PathBuf,
}

pub struct SavedFileStore {
    path: PathBuf,
    entries: HashMap<Uuid, StoredFileEntry>,
}

impl SavedFileStore {
    pub fn default_path() -> PathBuf {
        if let Some(dirs) = ProjectDirs::from("com", "myekraken", "MyeKraken") {
            dirs.data_local_dir().join("files.json")
        } else {
            PathBuf::from(".myekraken/files.json")
        }
    }

    pub fn load(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref().to_path_buf();
        let entries = fs::read(&path)
            .ok()
            .and_then(|d| serde_json::from_slice(&d).ok())
            .unwrap_or_default();
        Self { path, entries }
    }

    pub fn register(&mut self, file_path: PathBuf) -> AudioSourceDescriptor {
        let name = file_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("Audio File")
            .to_string();
        if let Some((&existing_id, _)) = self
            .entries
            .iter()
            .find(|(_, entry)| entry.path == file_path)
        {
            return AudioSourceDescriptor::File {
                id: existing_id,
                name,
                path: file_path,
            };
        }
        let id = Uuid::new_v4();
        self.entries.insert(
            id,
            StoredFileEntry {
                name: name.clone(),
                path: file_path.clone(),
            },
        );
        self.persist();
        AudioSourceDescriptor::File {
            id,
            name,
            path: file_path,
        }
    }

    pub fn all_descriptors(&self) -> Vec<AudioSourceDescriptor> {
        let mut out: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, e)| e.path.exists())
            .map(|(&id, e)| AudioSourceDescriptor::File {
                id,
                name: e.name.clone(),
                path: e.path.clone(),
            })
            .collect();
        out.sort_by_key(|d| d.display_name().to_lowercase());
        out
    }

    fn persist(&self) {
        if let Some(parent) = self.path.parent() {
            if fs::create_dir_all(parent).is_err() {
                return;
            }
            if let Ok(data) = serde_json::to_vec_pretty(&self.entries) {
                if let Ok(mut tmp) = tempfile::NamedTempFile::new_in(parent) {
                    if tmp.write_all(&data).is_ok() {
                        let _ = tmp.persist(&self.path);
                    }
                }
            }
        }
    }
}
