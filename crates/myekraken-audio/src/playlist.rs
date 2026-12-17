use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const SUPPORTED_EXTENSIONS: &[&str] = &["mp3", "ogg", "flac", "m4a"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaylistTrack {
    pub path: PathBuf,
    pub display_name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaylistPlaybackStatus {
    Stopped,
    Playing,
    Paused,
}

#[derive(Debug, Clone)]
pub struct PlaylistPlayerState {
    pub playlist_name: Option<String>,
    pub tracks: Vec<PlaylistTrack>,
    pub play_order: Vec<usize>,
    pub current_pos: usize,
    pub status: PlaylistPlaybackStatus,
    pub shuffle: bool,
    pub error_message: Option<String>,
    rng_state: u64,
}

impl Default for PlaylistPlayerState {
    fn default() -> Self {
        Self::new()
    }
}

impl PlaylistPlayerState {
    pub fn new() -> Self {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        Self {
            playlist_name: None,
            tracks: Vec::new(),
            play_order: Vec::new(),
            current_pos: 0,
            status: PlaylistPlaybackStatus::Stopped,
            shuffle: false,
            error_message: None,
            rng_state: seed ^ 0xA076_1D64_78BD_642F,
        }
    }

    fn next_rand(&mut self) -> u64 {
        let mut x = self.rng_state;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    fn shuffle_slice(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_rand() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }

    pub fn load_playlist(&mut self, name: Option<String>, tracks: Vec<PlaylistTrack>) {
        self.playlist_name = name;
        self.tracks = tracks;
        self.play_order = (0..self.tracks.len()).collect();
        self.current_pos = 0;
        self.status = PlaylistPlaybackStatus::Stopped;
        self.error_message = None;

        if self.shuffle && self.play_order.len() > 1 {
            let mut order = std::mem::take(&mut self.play_order);
            self.shuffle_slice(&mut order);
            self.play_order = order;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    pub fn current_track(&self) -> Option<&PlaylistTrack> {
        let idx = *self.play_order.get(self.current_pos)?;
        self.tracks.get(idx)
    }

    pub fn next_track(&mut self) -> Option<&PlaylistTrack> {
        if self.play_order.is_empty() {
            return None;
        }
        self.current_pos = (self.current_pos + 1) % self.play_order.len();
        self.current_track()
    }

    pub fn prev_track(&mut self) -> Option<&PlaylistTrack> {
        if self.play_order.is_empty() {
            return None;
        }
        if self.current_pos == 0 {
            self.current_pos = self.play_order.len() - 1;
        } else {
            self.current_pos -= 1;
        }
        self.current_track()
    }

    pub fn toggle_shuffle(&mut self) {
        self.shuffle = !self.shuffle;

        if self.play_order.len() <= 1 {
            return;
        }

        let current_track_idx = self.play_order.get(self.current_pos).copied();

        if self.shuffle {
            let mut remaining: Vec<usize> = (0..self.tracks.len())
                .filter(|&i| Some(i) != current_track_idx)
                .collect();
            self.shuffle_slice(&mut remaining);

            self.play_order.clear();
            if let Some(curr) = current_track_idx {
                self.play_order.push(curr);
            }
            self.play_order.extend(remaining);
            self.current_pos = 0;
        } else {
            self.play_order = (0..self.tracks.len()).collect();
            self.current_pos = current_track_idx.unwrap_or(0);
        }
    }

    pub fn stop(&mut self) {
        self.status = PlaylistPlaybackStatus::Stopped;
    }
}

/// Cross-platform `.m3u` / `.m3u8` parser supporting `#EXTINF` titles, LF/CRLF line endings,
/// lossy UTF-8 fallback, Windows-to-Unix separator normalization, and case-insensitive
/// extension filtering for `.mp3`, `.ogg`, `.flac`, and `.m4a`.
pub fn parse_m3u(playlist_path: &Path) -> io::Result<Vec<PlaylistTrack>> {
    let file = File::open(playlist_path)?;
    let mut reader = BufReader::new(file);
    let base_dir = playlist_path.parent().unwrap_or_else(|| Path::new("."));

    let mut tracks = Vec::new();
    let mut pending_title: Option<String> = None;
    let mut buf = Vec::new();

    loop {
        buf.clear();
        let bytes_read = reader.read_until(b'\n', &mut buf)?;
        if bytes_read == 0 {
            break;
        }

        let raw_line = String::from_utf8_lossy(&buf);
        let line = raw_line.trim_end_matches(&['\r', '\n'][..]).trim();

        if line.is_empty() {
            continue;
        }

        if let Some(rest) = line.strip_prefix("#EXTINF:") {
            if let Some((_, title)) = rest.split_once(',') {
                let title = title.trim();
                if !title.is_empty() {
                    pending_title = Some(title.to_string());
                }
            }
            continue;
        }

        if line.starts_with('#') {
            continue;
        }

        let resolved_path = resolve_entry_path(base_dir, line);
        if resolved_path.is_file() && is_supported_audio_file(&resolved_path) {
            let display_name = pending_title.take().unwrap_or_else(|| {
                resolved_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Unknown Track")
                    .to_string()
            });
            tracks.push(PlaylistTrack {
                path: resolved_path,
                display_name,
            });
        } else {
            pending_title = None;
        }
    }

    Ok(tracks)
}

fn resolve_entry_path(base_dir: &Path, entry: &str) -> PathBuf {
    #[cfg(not(windows))]
    let normalized = entry.replace('\\', "/");
    #[cfg(windows)]
    let normalized = entry.to_string();

    let candidate = PathBuf::from(&normalized);
    if candidate.is_absolute() {
        candidate
    } else {
        base_dir.join(candidate)
    }
}

pub fn is_supported_audio_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| {
            let lower = ext.to_ascii_lowercase();
            SUPPORTED_EXTENSIONS.contains(&lower.as_str())
        })
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn supported_extensions_are_case_insensitive() {
        assert!(is_supported_audio_file(Path::new("song.MP3")));
        assert!(is_supported_audio_file(Path::new("song.Ogg")));
        assert!(is_supported_audio_file(Path::new("song.FLAC")));
        assert!(is_supported_audio_file(Path::new("song.m4a")));
        assert!(!is_supported_audio_file(Path::new("song.wav")));
        assert!(!is_supported_audio_file(Path::new("notes.txt")));
    }

    #[test]
    fn shuffle_preserves_current_track() {
        let mut state = PlaylistPlayerState::new();
        let tracks: Vec<PlaylistTrack> = (0..8)
            .map(|i| PlaylistTrack {
                path: PathBuf::from(format!("track_{i}.mp3")),
                display_name: format!("Track {i}"),
            })
            .collect();
        state.load_playlist(Some("test.m3u".into()), tracks);
        state.current_pos = 3;
        let active = state.current_track().unwrap().display_name.clone();

        state.toggle_shuffle();
        assert!(state.shuffle);
        assert_eq!(state.current_pos, 0);
        assert_eq!(state.current_track().unwrap().display_name, active);

        state.toggle_shuffle();
        assert!(!state.shuffle);
        assert_eq!(state.current_pos, 3);
        assert_eq!(state.current_track().unwrap().display_name, active);
    }

    #[test]
    fn parses_extinf_and_windows_separators() {
        let temp_dir = std::env::temp_dir().join("myekraken_m3u_test");
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(temp_dir.join("sub")).unwrap();

        fs::write(temp_dir.join("sub").join("one.mp3"), b"").unwrap();
        fs::write(temp_dir.join("two.FLAC"), b"").unwrap();
        fs::write(temp_dir.join("ignore.txt"), b"").unwrap();

        let m3u = temp_dir.join("list.m3u");
        fs::write(
            &m3u,
            "#EXTM3U\r\n#EXTINF:180,First Song\r\nsub\\one.mp3\r\nignore.txt\r\ntwo.FLAC\n",
        )
        .unwrap();

        let parsed = parse_m3u(&m3u).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].display_name, "First Song");
        assert_eq!(parsed[1].display_name, "two");

        let _ = fs::remove_dir_all(&temp_dir);
    }
}
