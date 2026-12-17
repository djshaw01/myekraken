use crate::{AudioSource, AudioSourceError, AudioSourceEvent};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use myekraken_core::RealtimeSampleSink;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Cross-platform looping local audio file player using `symphonia` (MP3/WAV/FLAC/AAC/OGG)
/// feeding `cpal` default audio output while tapping stereo PCM into `RealtimeSampleSink`.
pub struct FileAudioSource {
    active: Arc<AtomicBool>,
    stream: Option<cpal::Stream>,
    decoder_thread: Option<JoinHandle<()>>,
}

unsafe impl Send for FileAudioSource {}

struct PcmQueue {
    left: Vec<f32>,
    right: Vec<f32>,
    read_pos: usize,
}

impl PcmQueue {
    fn new() -> Self {
        Self {
            left: Vec::with_capacity(65_536),
            right: Vec::with_capacity(65_536),
            read_pos: 0,
        }
    }

    fn available(&self) -> usize {
        self.left.len().saturating_sub(self.read_pos)
    }

    fn compact_if_needed(&mut self) {
        if self.read_pos >= 16_384 {
            self.left.drain(..self.read_pos);
            self.right.drain(..self.read_pos);
            self.read_pos = 0;
        }
    }
}

fn probe_file_sample_rate(path: &Path) -> Result<u32, AudioSourceError> {
    let file = File::open(path)
        .map_err(|e| AudioSourceError::Unavailable(format!("Could not open audio file: {e}")))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| AudioSourceError::Unsupported(format!("Unsupported audio file: {e}")))?;
    let track = probed
        .format
        .default_track()
        .ok_or_else(|| AudioSourceError::Unsupported("Audio file has no playable track.".into()))?;
    let sr = track.codec_params.sample_rate.unwrap_or(48_000);
    Ok(sr)
}

impl FileAudioSource {
    pub fn start(
        path: &Path,
        sink: Arc<dyn RealtimeSampleSink>,
        on_event: Arc<dyn Fn(AudioSourceEvent) + Send + Sync>,
    ) -> Result<Self, AudioSourceError> {
        Self::start_with_options(
            path,
            sink,
            on_event,
            true,
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        )
    }

    pub fn start_with_options(
        path: &Path,
        sink: Arc<dyn RealtimeSampleSink>,
        on_event: Arc<dyn Fn(AudioSourceEvent) + Send + Sync>,
        loop_playback: bool,
        paused: Arc<AtomicBool>,
        finished: Arc<AtomicBool>,
    ) -> Result<Self, AudioSourceError> {
        let file_sr = probe_file_sample_rate(path)?;
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| AudioSourceError::Unavailable("No audio output device found.".into()))?;
        let default_cfg = device
            .default_output_config()
            .map_err(|e| AudioSourceError::Failed(format!("Output config error: {e}")))?;
        let out_channels = default_cfg.channels().max(1) as usize;
        let out_sr = default_cfg.sample_rate().0;

        let active = Arc::new(AtomicBool::new(true));
        let decoder_eof = Arc::new(AtomicBool::new(false));
        let queue = Arc::new(Mutex::new(PcmQueue::new()));

        // Background decoder thread (resamples linearly if file_sr != out_sr).
        let dec_active = Arc::clone(&active);
        let dec_eof = Arc::clone(&decoder_eof);
        let dec_queue = Arc::clone(&queue);
        let dec_path = PathBuf::from(path);
        let decoder_thread = thread::Builder::new()
            .name("myekraken-file-decoder".into())
            .spawn(move || {
                let ratio = (file_sr as f64) / (out_sr as f64);
                while dec_active.load(Ordering::Acquire) {
                    let Ok(file) = File::open(&dec_path) else {
                        break;
                    };
                    let mss = MediaSourceStream::new(Box::new(file), Default::default());
                    let mut hint = Hint::new();
                    if let Some(ext) = dec_path.extension().and_then(|e| e.to_str()) {
                        hint.with_extension(ext);
                    }
                    let Ok(mut probed) = symphonia::default::get_probe().format(
                        &hint,
                        mss,
                        &FormatOptions::default(),
                        &MetadataOptions::default(),
                    ) else {
                        break;
                    };
                    let Some(track) = probed.format.default_track() else {
                        break;
                    };
                    let track_id = track.id;
                    let Ok(mut decoder) = symphonia::default::get_codecs()
                        .make(&track.codec_params, &DecoderOptions::default())
                    else {
                        break;
                    };

                    let mut sample_buf: Option<SampleBuffer<f32>> = None;
                    let mut src_pos = 0.0_f64;

                    while dec_active.load(Ordering::Acquire) {
                        // Throttle decode when buffer already holds > 0.5 s of audio.
                        loop {
                            if !dec_active.load(Ordering::Acquire) {
                                return;
                            }
                            let buffered = dec_queue.lock().map(|q| q.available()).unwrap_or(0);
                            if buffered < (out_sr as usize / 2) {
                                break;
                            }
                            thread::sleep(Duration::from_millis(8));
                        }

                        let packet = match probed.format.next_packet() {
                            Ok(p) => p,
                            Err(_) => break, // EOF -> loop cleanly from start
                        };
                        if packet.track_id() != track_id {
                            continue;
                        }
                        let Ok(decoded) = decoder.decode(&packet) else {
                            continue;
                        };
                        let spec = *decoded.spec();
                        let ch = spec.channels.count().max(1);
                        let needed = decoded.capacity() * ch;
                        let needs_alloc = sample_buf
                            .as_ref()
                            .map(|b| b.capacity() < needed)
                            .unwrap_or(true);
                        if needs_alloc {
                            sample_buf = Some(SampleBuffer::<f32>::new(
                                decoded.capacity() as u64,
                                spec,
                            ));
                        }
                        let sbuf = sample_buf.as_mut().unwrap();
                        sbuf.copy_interleaved_ref(decoded);
                        let samples = sbuf.samples();
                        let frames = samples.len() / ch;
                        if frames == 0 {
                            continue;
                        }

                        if let Ok(mut q) = dec_queue.lock() {
                            q.compact_if_needed();
                            if (ratio - 1.0).abs() < 1e-4 {
                                for f in 0..frames {
                                    let l = samples[f * ch];
                                    let r = if ch > 1 { samples[f * ch + 1] } else { l };
                                    q.left.push(l);
                                    q.right.push(r);
                                }
                            } else {
                                while (src_pos as usize) < frames {
                                    let i0 = src_pos as usize;
                                    let i1 = (i0 + 1).min(frames - 1);
                                    let frac = (src_pos - i0 as f64) as f32;
                                    let l0 = samples[i0 * ch];
                                    let l1 = samples[i1 * ch];
                                    let r0 = if ch > 1 { samples[i0 * ch + 1] } else { l0 };
                                    let r1 = if ch > 1 { samples[i1 * ch + 1] } else { l1 };
                                    q.left.push(l0 + (l1 - l0) * frac);
                                    q.right.push(r0 + (r1 - r0) * frac);
                                    src_pos += ratio;
                                }
                                src_pos -= frames as f64;
                            }
                        }
                    }
                    if !loop_playback {
                        dec_eof.store(true, Ordering::Release);
                        break;
                    }
                }
            })
            .map_err(|e| AudioSourceError::Failed(format!("Could not spawn decoder: {e}")))?;

        let cb_active = Arc::clone(&active);
        let cb_paused = Arc::clone(&paused);
        let cb_eof = Arc::clone(&decoder_eof);
        let cb_finished = Arc::clone(&finished);
        let cb_queue = Arc::clone(&queue);
        let host_counter = Arc::new(AtomicU64::new(1));
        let mut tap_left = vec![0.0_f32; 8192];
        let mut tap_right = vec![0.0_f32; 8192];

        let err_active = Arc::clone(&active);
        let err_cb = move |err: cpal::StreamError| {
            if err_active.swap(false, Ordering::AcqRel) {
                on_event(AudioSourceEvent::Stopped(format!(
                    "File playback error: {err}"
                )));
            }
        };

        let stream_cfg: cpal::StreamConfig = default_cfg.into();
        let stream = device
            .build_output_stream(
                &stream_cfg,
                move |out: &mut [f32], _| {
                    let frames = out.len() / out_channels;
                    if !cb_active.load(Ordering::Acquire) || cb_paused.load(Ordering::Acquire) {
                        out.fill(0.0);
                        return;
                    }
                    let mut filled = 0;
                    if let Ok(mut q) = cb_queue.try_lock() {
                        let avail = q.available().min(frames);
                        for i in 0..avail {
                            let l = q.left[q.read_pos + i];
                            let r = q.right[q.read_pos + i];
                            let base = i * out_channels;
                            out[base] = l;
                            if out_channels > 1 {
                                out[base + 1] = r;
                                for c in 2..out_channels {
                                    out[base + c] = 0.0;
                                }
                            }
                            if i < tap_left.len() {
                                tap_left[i] = l;
                                tap_right[i] = r;
                            }
                        }
                        q.read_pos += avail;
                        filled = avail;
                        if avail == 0 && cb_eof.load(Ordering::Acquire) {
                            cb_finished.store(true, Ordering::Release);
                        }
                    }
                    for i in filled..frames {
                        let base = i * out_channels;
                        for c in 0..out_channels {
                            out[base + c] = 0.0;
                        }
                    }
                    if filled > 0 {
                        let tap_n = filled.min(tap_left.len());
                        let ts = host_counter.fetch_add(1, Ordering::Relaxed);
                        sink.write_stereo(
                            &tap_left[..tap_n],
                            Some(&tap_right[..tap_n]),
                            out_sr as f64,
                            ts,
                        );
                    }
                },
                err_cb,
                None,
            )
            .map_err(|e| AudioSourceError::Failed(format!("Could not open output stream: {e}")))?;

        stream
            .play()
            .map_err(|e| AudioSourceError::Failed(format!("Could not play audio file: {e}")))?;

        Ok(Self {
            active,
            stream: Some(stream),
            decoder_thread: Some(decoder_thread),
        })
    }
}

impl AudioSource for FileAudioSource {
    fn stop(&mut self) {
        self.active.store(false, Ordering::Release);
        self.stream = None;
        if let Some(handle) = self.decoder_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for FileAudioSource {
    fn drop(&mut self) {
        self.stop();
    }
}
