use crate::{AudioSource, AudioSourceDescriptor, AudioSourceError, AudioSourceEvent};
use myekraken_core::RealtimeSampleSink;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::Arc;

type MkScSourceKind = i32;
type MkScStatus = i32;

const MK_SC_KIND_DISPLAY: MkScSourceKind = 1;
const MK_SC_KIND_APPLICATION: MkScSourceKind = 2;

const MK_SC_OK: MkScStatus = 0;
const MK_SC_ERR_PERMISSION_DENIED: MkScStatus = 1;
const MK_SC_ERR_SOURCE_UNAVAILABLE: MkScStatus = 2;
const MK_SC_ERR_UNSUPPORTED_FORMAT: MkScStatus = 3;

#[repr(C)]
struct MkScStream {
    _private: [u8; 0],
}

#[repr(C)]
struct MkScSourceInfo {
    kind: MkScSourceKind,
    display_id: u32,
    process_id: i32,
    id_utf8: *const c_char,
    name_utf8: *const c_char,
}

#[repr(C)]
struct MkScSourceList {
    items: *const MkScSourceInfo,
    count: u32,
}

type MkScAudioCallback =
    extern "C" fn(*mut c_void, *const f32, *const f32, u32, f64, u64);
type MkScEventCallback = extern "C" fn(*mut c_void, MkScStatus, *const c_char);

unsafe extern "C" {
    fn mk_sc_has_permission() -> bool;
    fn mk_sc_request_permission() -> bool;
    fn mk_sc_list_sources(out_list: *mut MkScSourceList) -> MkScStatus;
    fn mk_sc_free_source_list(list: MkScSourceList);
    fn mk_sc_start_system(
        display_id: u32,
        on_audio: MkScAudioCallback,
        on_event: MkScEventCallback,
        user_data: *mut c_void,
        out_stream: *mut *mut MkScStream,
        err_buf: *mut c_char,
        err_buf_len: u32,
    ) -> MkScStatus;
    fn mk_sc_start_application(
        bundle_id_utf8: *const c_char,
        on_audio: MkScAudioCallback,
        on_event: MkScEventCallback,
        user_data: *mut c_void,
        out_stream: *mut *mut MkScStream,
        err_buf: *mut c_char,
        err_buf_len: u32,
    ) -> MkScStatus;
    fn mk_sc_stop(stream: *mut MkScStream);
}

struct CallbackCtx {
    sink: Arc<dyn RealtimeSampleSink>,
    on_event: Arc<dyn Fn(AudioSourceEvent) + Send + Sync>,
}

extern "C" fn audio_trampoline(
    user_data: *mut c_void,
    left: *const f32,
    right: *const f32,
    frame_count: u32,
    sample_rate: f64,
    host_time: u64,
) {
    let _ = std::panic::catch_unwind(|| {
        if user_data.is_null() || left.is_null() || frame_count == 0 {
            return;
        }
        let ctx = unsafe { &*(user_data as *const CallbackCtx) };
        let n = frame_count as usize;
        let l_slice = unsafe { std::slice::from_raw_parts(left, n) };
        let r_slice = if right.is_null() {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(right, n) })
        };
        ctx.sink.write_stereo(l_slice, r_slice, sample_rate, host_time);
    });
}

extern "C" fn event_trampoline(user_data: *mut c_void, _status: MkScStatus, msg: *const c_char) {
    let _ = std::panic::catch_unwind(|| {
        if user_data.is_null() {
            return;
        }
        let ctx = unsafe { &*(user_data as *const CallbackCtx) };
        let text = if msg.is_null() {
            "System audio capture stopped.".to_string()
        } else {
            unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned()
        };
        (ctx.on_event)(AudioSourceEvent::Stopped(text));
    });
}

pub fn has_permission() -> bool {
    unsafe { mk_sc_has_permission() }
}

pub fn request_permission() -> bool {
    unsafe { mk_sc_request_permission() }
}

pub fn list_sources() -> (Vec<AudioSourceDescriptor>, Vec<AudioSourceDescriptor>) {
    let mut list = MkScSourceList {
        items: std::ptr::null(),
        count: 0,
    };
    let status = unsafe { mk_sc_list_sources(&mut list) };
    if status != MK_SC_OK || list.items.is_null() || list.count == 0 {
        return (Vec::new(), Vec::new());
    }
    let slice = unsafe { std::slice::from_raw_parts(list.items, list.count as usize) };
    let mut systems = Vec::new();
    let mut apps = Vec::new();
    for item in slice {
        let id = if item.id_utf8.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(item.id_utf8) }
                .to_string_lossy()
                .into_owned()
        };
        let name = if item.name_utf8.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(item.name_utf8) }
                .to_string_lossy()
                .into_owned()
        };
        if item.kind == MK_SC_KIND_DISPLAY {
            systems.push(AudioSourceDescriptor::SystemAudio {
                display_id: item.display_id,
                name,
            });
        } else if item.kind == MK_SC_KIND_APPLICATION {
            apps.push(AudioSourceDescriptor::Application {
                bundle_id: id,
                name,
            });
        }
    }
    unsafe { mk_sc_free_source_list(list) };
    apps.sort_by_key(|a| a.display_name().to_lowercase());
    (systems, apps)
}

pub struct MacScreenCapSource {
    handle: *mut MkScStream,
    ctx_ptr: *mut CallbackCtx,
}

// SAFETY: `handle` and `ctx_ptr` are exclusively owned and torn down by `stop()`/`Drop`.
unsafe impl Send for MacScreenCapSource {}

impl MacScreenCapSource {
    pub fn start_system(
        display_id: u32,
        sink: Arc<dyn RealtimeSampleSink>,
        on_event: Arc<dyn Fn(AudioSourceEvent) + Send + Sync>,
    ) -> Result<Self, AudioSourceError> {
        let ctx_ptr = Box::into_raw(Box::new(CallbackCtx { sink, on_event }));
        let mut handle: *mut MkScStream = std::ptr::null_mut();
        let mut err_buf = [0 as c_char; 512];
        let status = unsafe {
            mk_sc_start_system(
                display_id,
                audio_trampoline,
                event_trampoline,
                ctx_ptr as *mut c_void,
                &mut handle,
                err_buf.as_mut_ptr(),
                err_buf.len() as u32,
            )
        };
        if status == MK_SC_OK && !handle.is_null() {
            Ok(Self { handle, ctx_ptr })
        } else {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            unsafe { drop(Box::from_raw(ctx_ptr)) };
            Err(map_status(status, msg))
        }
    }

    pub fn start_application(
        bundle_id: &str,
        sink: Arc<dyn RealtimeSampleSink>,
        on_event: Arc<dyn Fn(AudioSourceEvent) + Send + Sync>,
    ) -> Result<Self, AudioSourceError> {
        let c_bundle = CString::new(bundle_id)
            .map_err(|_| AudioSourceError::Unavailable("Invalid bundle ID.".into()))?;
        let ctx_ptr = Box::into_raw(Box::new(CallbackCtx { sink, on_event }));
        let mut handle: *mut MkScStream = std::ptr::null_mut();
        let mut err_buf = [0 as c_char; 512];
        let status = unsafe {
            mk_sc_start_application(
                c_bundle.as_ptr(),
                audio_trampoline,
                event_trampoline,
                ctx_ptr as *mut c_void,
                &mut handle,
                err_buf.as_mut_ptr(),
                err_buf.len() as u32,
            )
        };
        if status == MK_SC_OK && !handle.is_null() {
            Ok(Self { handle, ctx_ptr })
        } else {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            unsafe { drop(Box::from_raw(ctx_ptr)) };
            Err(map_status(status, msg))
        }
    }
}

fn map_status(code: MkScStatus, msg: String) -> AudioSourceError {
    let text = if msg.is_empty() {
        "System audio capture failed.".into()
    } else {
        msg
    };
    match code {
        MK_SC_ERR_PERMISSION_DENIED => AudioSourceError::PermissionDenied(text),
        MK_SC_ERR_SOURCE_UNAVAILABLE => AudioSourceError::Unavailable(text),
        MK_SC_ERR_UNSUPPORTED_FORMAT => AudioSourceError::Unsupported(text),
        _ => AudioSourceError::Failed(text),
    }
}

impl AudioSource for MacScreenCapSource {
    fn stop(&mut self) {
        if !self.handle.is_null() {
            // `mk_sc_stop` drains the Swift serial DispatchQueue before returning, guaranteeing
            // no further callbacks touch `ctx_ptr`.
            unsafe { mk_sc_stop(self.handle) };
            self.handle = std::ptr::null_mut();
        }
        if !self.ctx_ptr.is_null() {
            unsafe { drop(Box::from_raw(self.ctx_ptr)) };
            self.ctx_ptr = std::ptr::null_mut();
        }
    }
}

impl Drop for MacScreenCapSource {
    fn drop(&mut self) {
        self.stop();
    }
}
