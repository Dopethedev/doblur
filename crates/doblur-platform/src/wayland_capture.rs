//! Native persistent 60+ FPS Wayland streaming capture for Linux.
//!
//! Uses a single persistent Wayland connection and a single reused `wl_shm` `memfd` buffer
//! (zero per-frame `memfd_create`, zero registry roundtrips, zero `RgbaImage::put_pixel` loops)
//! running on a dedicated background capture thread.
//!
//! Protocol preference:
//! 1. `ext-image-copy-capture-v1` (official Wayland standard: Niri, COSMIC, Sway, etc.)
//! 2. `zwlr-screencopy-manager-v1` (wlroots standard: Hyprland, Sway, River, Labwc, Niri, etc.)
//!
//! If neither protocol is advertised (e.g., X11 or portal-only GNOME/KDE), [`WaylandStreamCapturer::try_open`]
//! returns `Ok(None)` so `XcapCapturer` falls back seamlessly.

use std::env;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, Receiver, RecvTimeoutError, Sender};
use doblur_core::{CoreError, Frame, FramePool};
use rustix::event::{poll, PollFd, PollFlags, Timespec};
use rustix::fs::{memfd_create, MemfdFlags};
use tracing::{info, warn};
use wayland_client::protocol::wl_buffer::WlBuffer;
use wayland_client::protocol::wl_output::{self, Transform, WlOutput};
use wayland_client::protocol::wl_registry::{self, WlRegistry};
use wayland_client::protocol::wl_shm::{Format, WlShm};
use wayland_client::protocol::wl_shm_pool::WlShmPool;
use wayland_client::{delegate_noop, Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum};
use wayland_protocols::ext::image_capture_source::v1::client::{
    ext_image_capture_source_v1::ExtImageCaptureSourceV1,
    ext_output_image_capture_source_manager_v1::ExtOutputImageCaptureSourceManagerV1,
};
use wayland_protocols::ext::image_copy_capture::v1::client::{
    ext_image_copy_capture_frame_v1::{self as ext_frame, ExtImageCopyCaptureFrameV1},
    ext_image_copy_capture_manager_v1::{ExtImageCopyCaptureManagerV1, Options},
    ext_image_copy_capture_session_v1::{self as ext_session, ExtImageCopyCaptureSessionV1},
};
use wayland_protocols::xdg::xdg_output::zv1::client::{
    zxdg_output_manager_v1::ZxdgOutputManagerV1,
    zxdg_output_v1::{self, ZxdgOutputV1},
};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1::{self as wlr_frame, ZwlrScreencopyFrameV1},
    zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1,
};
use zeroize::{Zeroize, Zeroizing};

use crate::error::PlatformError;

const POLL_TIMEOUT_MS: i64 = 50;
const MAX_SESSION_RECREATES: u32 = 5;

/// Raw RGBA8 frame produced by the background Wayland streaming capture thread.
///
/// Automatically zeroizes any unconsumed pixel data on drop.
pub(crate) struct CapturedRawFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Drop for CapturedRawFrame {
    fn drop(&mut self) {
        self.rgba.zeroize();
    }
}

/// Outcome of polling the native Wayland streaming capturer.
pub(crate) enum WaylandRecvError {
    /// No new frame arrived within the wait budget, but the capture worker is still alive
    /// (e.g. idle / static desktop or DPMS-off output). Caller should keep the stream alive.
    Timeout,
    /// The background capture worker exited or disconnected permanently.
    Disconnected,
    /// Core frame assembly failed.
    Core(CoreError),
}

/// Native persistent Linux Wayland 60+ FPS streaming capturer.
pub(crate) struct WaylandStreamCapturer {
    protocol_name: &'static str,
    rx: Receiver<CapturedRawFrame>,
    stop: Arc<AtomicBool>,
    frame_pool: Arc<RwLock<Option<FramePool>>>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for WaylandStreamCapturer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WaylandStreamCapturer")
            .field("protocol_name", &self.protocol_name)
            .finish()
    }
}

impl WaylandStreamCapturer {
    /// Attempts to open a persistent native Wayland capture stream for `monitor_name` at `target_fps`.
    ///
    /// Returns `Ok(None)` when not running on a Wayland session with `ext-image-copy-capture-v1`
    /// or `zwlr-screencopy-manager-v1`, allowing the caller to fall back cleanly.
    pub(crate) fn try_open(
        monitor_name: &str,
        target_fps: u32,
        frame_pool: Option<FramePool>,
    ) -> Result<Option<Self>, PlatformError> {
        if !is_wayland_session() {
            return Ok(None);
        }

        let target_fps = target_fps.clamp(1, 120);
        let monitor_name_owned = monitor_name.to_string();
        let (init_tx, init_rx) = bounded::<Result<Option<&'static str>, String>>(1);
        let (frame_tx, frame_rx) = bounded::<CapturedRawFrame>(2);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_worker = Arc::clone(&stop);
        let shared_pool = Arc::new(RwLock::new(frame_pool));
        let worker_pool = Arc::clone(&shared_pool);

        let worker = thread::Builder::new()
            .name("doblur-wayland-stream".to_string())
            .spawn(move || {
                run_wayland_worker(
                    &monitor_name_owned,
                    target_fps,
                    init_tx,
                    frame_tx,
                    stop_worker,
                    worker_pool,
                );
            })
            .map_err(|e| PlatformError::CaptureFailed {
                message: format!("failed to spawn Wayland capture thread: {e}"),
            })?;

        match init_rx.recv_timeout(Duration::from_secs(3)) {
            Ok(Ok(Some(protocol_name))) => {
                info!(
                    monitor = monitor_name,
                    protocol = protocol_name,
                    fps = target_fps,
                    "started persistent native Linux Wayland streaming capture"
                );
                Ok(Some(Self {
                    protocol_name,
                    rx: frame_rx,
                    stop,
                    frame_pool: shared_pool,
                    worker: Some(worker),
                }))
            }
            Ok(Ok(None)) => {
                stop.store(true, Ordering::Release);
                let _ = worker.join();
                Ok(None)
            }
            Ok(Err(err)) => {
                stop.store(true, Ordering::Release);
                let _ = worker.join();
                warn!(error = %err, "native Wayland streaming capture unavailable; using fallback");
                Ok(None)
            }
            Err(_) => {
                stop.store(true, Ordering::Release);
                let _ = worker.join();
                Ok(None)
            }
        }
    }

    /// Updates or attaches the shared zero-allocation `FramePool` (e.g. after probing physical
    /// HiDPI capture dimensions).
    pub(crate) fn set_frame_pool(&self, pool: FramePool) {
        if let Ok(mut guard) = self.frame_pool.write() {
            *guard = Some(pool);
        }
    }

    /// Receives the newest captured frame (draining any older queued frame to minimize latency).
    pub(crate) fn next_frame(&self, frame_id: u64) -> Result<Frame, WaylandRecvError> {
        let mut newest: Option<CapturedRawFrame> = None;
        while let Ok(f) = self.rx.try_recv() {
            if let Some(mut stale) = newest.replace(f) {
                if let Ok(guard) = self.frame_pool.read() {
                    if let Some(ref pool) = *guard {
                        pool.release_vec(std::mem::take(&mut stale.rgba));
                    }
                }
            }
        }
        let mut raw = match newest {
            Some(f) => f,
            None => match self.rx.recv_timeout(Duration::from_millis(250)) {
                Ok(f) => f,
                Err(RecvTimeoutError::Disconnected) => return Err(WaylandRecvError::Disconnected),
                Err(RecvTimeoutError::Timeout) => {
                    if self.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                        return Err(WaylandRecvError::Disconnected);
                    }
                    return Err(WaylandRecvError::Timeout);
                }
            },
        };
        let rgba = std::mem::take(&mut raw.rgba);
        Frame::from_rgba(raw.width, raw.height, rgba, frame_id).map_err(WaylandRecvError::Core)
    }

    /// Returns the Wayland protocol name powering this stream.
    pub(crate) fn protocol_name(&self) -> &'static str {
        self.protocol_name
    }
}

impl Drop for WaylandStreamCapturer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn is_wayland_session() -> bool {
    let session = env::var("XDG_SESSION_TYPE").unwrap_or_default();
    if session.eq_ignore_ascii_case("x11") {
        return false;
    }
    session.eq_ignore_ascii_case("wayland")
        || env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty())
}

/// Bounded Wayland event dispatch using `rustix::event::poll` so the worker wakes every
/// `poll_timeout_ms` to observe `stop` even when the output is idle or DPMS-off.
///
/// Returns `Ok(true)` to continue, `Ok(false)` when `stop` was requested, or `Err` on fatal I/O.
fn dispatch_with_stop(
    queue: &mut EventQueue<WaylandState>,
    state: &mut WaylandState,
    stop: &AtomicBool,
    poll_timeout_ms: i64,
) -> Result<bool, String> {
    if stop.load(Ordering::Acquire) {
        return Ok(false);
    }

    let dispatched = queue
        .dispatch_pending(state)
        .map_err(|e| format!("Wayland dispatch_pending failed: {e}"))?;
    if dispatched > 0 {
        return Ok(!stop.load(Ordering::Acquire));
    }

    queue
        .flush()
        .map_err(|e| format!("Wayland flush failed: {e}"))?;

    if let Some(guard) = queue.prepare_read() {
        let fd = guard.connection_fd();
        let mut poll_fds = [PollFd::new(&fd, PollFlags::IN)];
        let timeout = Timespec {
            tv_sec: poll_timeout_ms / 1000,
            tv_nsec: (poll_timeout_ms % 1000) * 1_000_000,
        };
        match poll(&mut poll_fds, Some(&timeout)) {
            Ok(0) => {
                drop(guard);
                return Ok(!stop.load(Ordering::Acquire));
            }
            Ok(_) => {
                if let Err(err) = guard.read() {
                    match err {
                        wayland_client::backend::WaylandError::Io(ref io_err)
                            if io_err.kind() == std::io::ErrorKind::WouldBlock => {}
                        other => return Err(format!("Wayland socket read failed: {other}")),
                    }
                }
            }
            Err(rustix::io::Errno::INTR) => {
                drop(guard);
                return Ok(!stop.load(Ordering::Acquire));
            }
            Err(err) => {
                drop(guard);
                return Err(format!("Wayland poll failed: {err}"));
            }
        }
    }

    queue
        .dispatch_pending(state)
        .map_err(|e| format!("Wayland dispatch_pending failed: {e}"))?;
    Ok(!stop.load(Ordering::Acquire))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct ShmSpec {
    format: Format,
    width: u32,
    height: u32,
    stride: u32,
}

impl ShmSpec {
    fn byte_len(self) -> Option<usize> {
        let len = u64::from(self.stride).checked_mul(u64::from(self.height))?;
        if self.width == 0
            || self.height == 0
            || u64::from(self.stride) < u64::from(self.width).checked_mul(4)?
            || len > i32::MAX as u64
        {
            return None;
        }
        Some(len as usize)
    }
}

struct PersistentShmBuffer {
    file: File,
    pool: WlShmPool,
    buffer: WlBuffer,
    spec: ShmSpec,
}

impl PersistentShmBuffer {
    fn create(shm: &WlShm, spec: ShmSpec, qh: &QueueHandle<WaylandState>) -> Result<Self, String> {
        let len = spec
            .byte_len()
            .ok_or_else(|| "invalid Wayland SHM buffer dimensions".to_string())?;
        let fd = memfd_create("doblur-wl-shm", MemfdFlags::CLOEXEC)
            .map_err(|e| format!("memfd_create failed: {e}"))?;
        let file = File::from(fd);
        file.set_len(len as u64)
            .map_err(|e| format!("memfd set_len failed: {e}"))?;

        let pool = shm.create_pool(file.as_fd(), len as i32, qh, ());
        let buffer = pool.create_buffer(
            0,
            spec.width as i32,
            spec.height as i32,
            spec.stride as i32,
            spec.format,
            qh,
            (),
        );
        Ok(Self {
            file,
            pool,
            buffer,
            spec,
        })
    }

    /// Reads the captured SHM frame from in-RAM `memfd`, normalizes any compositor buffer
    /// `transform` (y-invert / flip / rotation), and converts it to opaque RGBA8.
    ///
    /// Any temporary stride-padding or pre-transform scratch buffers are zeroized before drop.
    fn read_rgba(
        &self,
        transform: Transform,
        frame_pool: Option<&FramePool>,
    ) -> Result<CapturedRawFrame, String> {
        let len = self
            .spec
            .byte_len()
            .ok_or_else(|| "invalid SHM byte length".to_string())?;
        let width = self.spec.width as usize;
        let height = self.spec.height as usize;
        let stride = self.spec.stride as usize;
        let tight_row = width * 4;

        let mut rgba = if stride == tight_row {
            let mut buf = Zeroizing::new(acquire_rgba_vec(tight_row * height, frame_pool));
            self.file
                .read_exact_at(&mut buf, 0)
                .map_err(|e| format!("SHM read_exact_at failed: {e}"))?;
            buf
        } else {
            // Stride-padded scratch buffer is wrapped in Zeroizing so raw pixels are wiped
            // unconditionally on both normal exit and early error return.
            let mut raw = Zeroizing::new(vec![0u8; len]);
            self.file
                .read_exact_at(&mut raw, 0)
                .map_err(|e| format!("SHM read_exact_at failed: {e}"))?;
            let mut packed = Zeroizing::new(acquire_rgba_vec(tight_row * height, frame_pool));
            let y_invert_fast = matches!(transform, Transform::Flipped180);
            for y in 0..height {
                let src_y = if y_invert_fast { height - 1 - y } else { y };
                let src = &raw[src_y * stride..src_y * stride + tight_row];
                let dst = &mut packed[y * tight_row..(y + 1) * tight_row];
                dst.copy_from_slice(src);
            }
            drop(raw);
            convert_pixel_format_in_place(&mut packed, self.spec.format)?;
            let remaining_transform = if y_invert_fast {
                Transform::Normal
            } else {
                transform
            };
            let (out_w, out_h, mut out_rgba) = apply_buffer_transform(
                packed,
                self.spec.width,
                self.spec.height,
                remaining_transform,
                frame_pool,
            );
            return Ok(CapturedRawFrame {
                width: out_w,
                height: out_h,
                rgba: std::mem::take(&mut *out_rgba),
            });
        };

        convert_pixel_format_in_place(&mut rgba, self.spec.format)?;

        let (out_w, out_h, mut out_rgba) = apply_buffer_transform(
            rgba,
            self.spec.width,
            self.spec.height,
            transform,
            frame_pool,
        );
        Ok(CapturedRawFrame {
            width: out_w,
            height: out_h,
            rgba: std::mem::take(&mut *out_rgba),
        })
    }
}

impl Drop for PersistentShmBuffer {
    fn drop(&mut self) {
        self.buffer.destroy();
        self.pool.destroy();

        // Overwrite the in-RAM memfd with zeros before truncating and closing
        // so unredacted desktop pixels do not linger in freed kernel pages.
        if let Some(total_len) = self.spec.byte_len() {
            if self.file.seek(SeekFrom::Start(0)).is_ok() {
                static ZERO_CHUNK: [u8; 64 * 1024] = [0u8; 64 * 1024];
                let mut remaining = total_len;
                while remaining > 0 {
                    let n = remaining.min(ZERO_CHUNK.len());
                    if self.file.write_all(&ZERO_CHUNK[..n]).is_err() {
                        break;
                    }
                    remaining -= n;
                }
            }
        }
        let _ = self.file.set_len(0);
    }
}

#[inline]
fn acquire_rgba_vec(byte_len: usize, frame_pool: Option<&FramePool>) -> Vec<u8> {
    match frame_pool {
        Some(pool) => pool.acquire_vec(byte_len),
        None => vec![0u8; byte_len],
    }
}

/// Normalizes a tightly-packed RGBA8 buffer with compositor `transform` back to upright `Normal`.
fn apply_buffer_transform(
    mut src: Zeroizing<Vec<u8>>,
    width: u32,
    height: u32,
    transform: Transform,
    frame_pool: Option<&FramePool>,
) -> (u32, u32, Zeroizing<Vec<u8>>) {
    let w = width as usize;
    let h = height as usize;
    let row = w * 4;

    match transform {
        Transform::Normal => (width, height, src),
        Transform::Flipped180 => {
            // Vertical flip (Y-invert) in place.
            for y in 0..(h / 2) {
                let top = y * row;
                let bot = (h - 1 - y) * row;
                let (top_half, bot_half) = src.split_at_mut(bot);
                top_half[top..top + row].swap_with_slice(&mut bot_half[..row]);
            }
            (width, height, src)
        }
        Transform::Flipped => {
            // Horizontal flip in place.
            for y in 0..h {
                let row_slice = &mut src[y * row..(y + 1) * row];
                let (pixels, _) = row_slice.as_chunks_mut::<4>();
                pixels.reverse();
            }
            (width, height, src)
        }
        Transform::_180 => {
            // 180° rotation = reverse pixel order in place.
            let (pixels, _) = src.as_chunks_mut::<4>();
            pixels.reverse();
            (width, height, src)
        }
        Transform::_90 | Transform::_270 | Transform::Flipped90 | Transform::Flipped270 => {
            let dst_w = h;
            let dst_h = w;
            let mut dst = Zeroizing::new(acquire_rgba_vec(dst_w * dst_h * 4, frame_pool));
            for by in 0..h {
                for bx in 0..w {
                    let (nx, ny) = match transform {
                        Transform::_90 => (h - 1 - by, bx),
                        Transform::_270 => (by, w - 1 - bx),
                        Transform::Flipped90 => (by, bx),
                        Transform::Flipped270 => (h - 1 - by, w - 1 - bx),
                        _ => (bx, by),
                    };
                    let si = (by * w + bx) * 4;
                    let di = (ny * dst_w + nx) * 4;
                    dst[di..di + 4].copy_from_slice(&src[si..si + 4]);
                }
            }
            // Securely wipe pre-transform pixel buffer (and recycle if pool matches).
            if let Some(pool) = frame_pool {
                pool.release_vec(std::mem::take(&mut *src));
            }
            // Otherwise `src` is a `Zeroizing<Vec<u8>>` and is wiped automatically on drop.
            (height, width, dst)
        }
        _ => (width, height, src),
    }
}

/// Fast single-pass in-place Wayland SHM pixel format conversion to opaque RGBA8.
fn convert_pixel_format_in_place(buf: &mut [u8], format: Format) -> Result<(), String> {
    let (pixels, _) = buf.as_chunks_mut::<4>();
    match format {
        // Little-endian XRGB8888 / ARGB8888 in memory is [B, G, R, A/X].
        Format::Xrgb8888 | Format::Argb8888 => {
            for px in pixels {
                px.swap(0, 2);
                px[3] = 255;
            }
            Ok(())
        }
        // Little-endian XBGR8888 / ABGR8888 in memory is already [R, G, B, A/X].
        Format::Xbgr8888 | Format::Abgr8888 => {
            for px in pixels {
                px[3] = 255;
            }
            Ok(())
        }
        // 10-bit RGB formats (common on HDR/wide-gamut Wayland outputs).
        Format::Xrgb2101010 | Format::Argb2101010 => {
            for px in pixels {
                let word = u32::from_ne_bytes(*px);
                let b = (((word & 0x3FF) * 255) / 1023) as u8;
                let g = ((((word >> 10) & 0x3FF) * 255) / 1023) as u8;
                let r = ((((word >> 20) & 0x3FF) * 255) / 1023) as u8;
                *px = [r, g, b, 255];
            }
            Ok(())
        }
        Format::Xbgr2101010 | Format::Abgr2101010 => {
            for px in pixels {
                let word = u32::from_ne_bytes(*px);
                let r = (((word & 0x3FF) * 255) / 1023) as u8;
                let g = ((((word >> 10) & 0x3FF) * 255) / 1023) as u8;
                let b = ((((word >> 20) & 0x3FF) * 255) / 1023) as u8;
                *px = [r, g, b, 255];
            }
            Ok(())
        }
        other => Err(format!("unsupported Wayland SHM format: {other:?}")),
    }
}

struct TrackedOutput {
    proxy: WlOutput,
    xdg: Option<ZxdgOutputV1>,
    name: String,
    width: i32,
    height: i32,
}

#[derive(Default)]
struct ExtConstraints {
    size: Option<(u32, u32)>,
    format: Option<Format>,
    complete: bool,
    stopped: bool,
}

struct ExtFrameState {
    transform: Transform,
    ready: bool,
    failed: Option<WEnum<ext_frame::FailureReason>>,
}

impl Default for ExtFrameState {
    fn default() -> Self {
        Self {
            transform: Transform::Normal,
            ready: false,
            failed: None,
        }
    }
}

#[derive(Default)]
struct WlrFrameState {
    spec: Option<ShmSpec>,
    y_invert: bool,
    ready: bool,
    failed: bool,
}

#[derive(Default)]
struct WaylandState {
    outputs: Vec<TrackedOutput>,
    xdg_output_mgr: Option<ZxdgOutputManagerV1>,
    shm: Option<WlShm>,
    ext_output_mgr: Option<ExtOutputImageCaptureSourceManagerV1>,
    ext_capture_mgr: Option<ExtImageCopyCaptureManagerV1>,
    wlr_screencopy: Option<ZwlrScreencopyManagerV1>,
    ext_constraints: ExtConstraints,
    ext_frame: ExtFrameState,
    wlr_frame: WlrFrameState,
}

impl WaylandState {
    fn pick_preferred_format(current: Option<Format>, candidate: Format) -> Option<Format> {
        let rank = |f: Format| match f {
            Format::Xbgr8888 | Format::Abgr8888 => 4,
            Format::Xrgb8888 | Format::Argb8888 => 3,
            Format::Xbgr2101010 | Format::Abgr2101010 => 2,
            Format::Xrgb2101010 | Format::Argb2101010 => 1,
            _ => 0,
        };
        let cand_rank = rank(candidate);
        if cand_rank == 0 {
            return current;
        }
        match current {
            Some(prev) if rank(prev) >= cand_rank => Some(prev),
            _ => Some(candidate),
        }
    }
}

impl Dispatch<WlRegistry, ()> for WaylandState {
    fn event(
        state: &mut Self,
        registry: &WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_output" if version >= 2 => {
                    let proxy: WlOutput = registry.bind(name, version.min(4), qh, ());
                    state.outputs.push(TrackedOutput {
                        proxy,
                        xdg: None,
                        name: String::new(),
                        width: 0,
                        height: 0,
                    });
                }
                "zxdg_output_manager_v1" => {
                    state.xdg_output_mgr = Some(registry.bind(name, version.min(3), qh, ()));
                }
                "wl_shm" => {
                    state.shm = Some(registry.bind(name, 1, qh, ()));
                }
                "ext_output_image_capture_source_manager_v1" => {
                    state.ext_output_mgr = Some(registry.bind(name, 1, qh, ()));
                }
                "ext_image_copy_capture_manager_v1" => {
                    state.ext_capture_mgr = Some(registry.bind(name, 1, qh, ()));
                }
                "zwlr_screencopy_manager_v1" => {
                    state.wlr_screencopy = Some(registry.bind(name, version.min(2), qh, ()));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<WlOutput, ()> for WaylandState {
    fn event(
        state: &mut Self,
        proxy: &WlOutput,
        event: wl_output::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some(out) = state
            .outputs
            .iter_mut()
            .find(|o| o.proxy.id() == proxy.id())
        else {
            return;
        };
        match event {
            wl_output::Event::Name { name } if out.name.is_empty() => {
                out.name = name;
            }
            wl_output::Event::Mode { width, height, .. } => {
                out.width = width;
                out.height = height;
            }
            _ => {}
        }
    }
}

impl Dispatch<ZxdgOutputV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        proxy: &ZxdgOutputV1,
        event: zxdg_output_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let zxdg_output_v1::Event::Name { name } = event {
            if let Some(out) = state
                .outputs
                .iter_mut()
                .find(|o| o.xdg.as_ref().is_some_and(|x| x.id() == proxy.id()))
            {
                out.name = name;
            }
        }
    }
}

impl Dispatch<ExtImageCopyCaptureSessionV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &ExtImageCopyCaptureSessionV1,
        event: ext_session::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if state.ext_constraints.complete && !matches!(event, ext_session::Event::Stopped) {
            state.ext_constraints = ExtConstraints::default();
        }
        match event {
            ext_session::Event::BufferSize { width, height } => {
                state.ext_constraints.size = Some((width, height));
            }
            ext_session::Event::ShmFormat {
                format: WEnum::Value(fmt),
            } => {
                state.ext_constraints.format =
                    WaylandState::pick_preferred_format(state.ext_constraints.format, fmt);
            }
            ext_session::Event::Done => {
                state.ext_constraints.complete = true;
            }
            ext_session::Event::Stopped => {
                state.ext_constraints.stopped = true;
            }
            _ => {}
        }
    }
}

impl Dispatch<ExtImageCopyCaptureFrameV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &ExtImageCopyCaptureFrameV1,
        event: ext_frame::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            ext_frame::Event::Transform {
                transform: WEnum::Value(t),
            } => state.ext_frame.transform = t,
            ext_frame::Event::Ready => state.ext_frame.ready = true,
            ext_frame::Event::Failed { reason } => state.ext_frame.failed = Some(reason),
            _ => {}
        }
    }
}

impl Dispatch<ZwlrScreencopyFrameV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &ZwlrScreencopyFrameV1,
        event: wlr_frame::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wlr_frame::Event::Buffer {
                format: WEnum::Value(fmt),
                width,
                height,
                stride,
            } => {
                if let Some(best) =
                    WaylandState::pick_preferred_format(state.wlr_frame.spec.map(|s| s.format), fmt)
                {
                    if best == fmt {
                        state.wlr_frame.spec = Some(ShmSpec {
                            format: fmt,
                            width,
                            height,
                            stride,
                        });
                    }
                }
            }
            wlr_frame::Event::Flags {
                flags: WEnum::Value(flags),
            } => {
                state.wlr_frame.y_invert = flags.contains(wlr_frame::Flags::YInvert);
            }
            wlr_frame::Event::Ready { .. } => {
                state.wlr_frame.ready = true;
            }
            wlr_frame::Event::Failed => {
                state.wlr_frame.failed = true;
            }
            _ => {}
        }
    }
}

delegate_noop!(WaylandState: ignore ZxdgOutputManagerV1);
delegate_noop!(WaylandState: ignore WlShm);
delegate_noop!(WaylandState: ignore WlShmPool);
delegate_noop!(WaylandState: ignore WlBuffer);
delegate_noop!(WaylandState: ignore ExtOutputImageCaptureSourceManagerV1);
delegate_noop!(WaylandState: ignore ExtImageCopyCaptureManagerV1);
delegate_noop!(WaylandState: ignore ExtImageCaptureSourceV1);
delegate_noop!(WaylandState: ignore ZwlrScreencopyManagerV1);

fn run_wayland_worker(
    monitor_name: &str,
    target_fps: u32,
    init_tx: Sender<Result<Option<&'static str>, String>>,
    frame_tx: Sender<CapturedRawFrame>,
    stop: Arc<AtomicBool>,
    frame_pool: Arc<RwLock<Option<FramePool>>>,
) {
    let conn = match Connection::connect_to_env() {
        Ok(c) => c,
        Err(e) => {
            let _ = init_tx.send(Err(format!("Wayland connect failed: {e}")));
            return;
        }
    };

    let mut queue: EventQueue<WaylandState> = conn.new_event_queue();
    let qh = queue.handle();
    let display = conn.display();
    let _registry = display.get_registry(&qh, ());

    let mut state = WaylandState::default();
    if let Err(e) = queue.roundtrip(&mut state) {
        let _ = init_tx.send(Err(format!("Wayland initial roundtrip failed: {e}")));
        return;
    }

    // Bind xdg_output to discover canonical output names (e.g. "HDMI-A-6", "DP-1").
    if let Some(ref xdg_mgr) = state.xdg_output_mgr {
        for out in &mut state.outputs {
            out.xdg = Some(xdg_mgr.get_xdg_output(&out.proxy, &qh, ()));
        }
        if let Err(e) = queue.roundtrip(&mut state) {
            let _ = init_tx.send(Err(format!("Wayland xdg_output roundtrip failed: {e}")));
            return;
        }
    }

    let Some(shm) = state.shm.clone() else {
        let _ = init_tx.send(Ok(None));
        return;
    };

    if state.outputs.is_empty() {
        let _ = init_tx.send(Ok(None));
        return;
    }

    let target_output = match state
        .outputs
        .iter()
        .find(|o| !monitor_name.is_empty() && o.name == monitor_name)
    {
        Some(o) => Some(o.proxy.clone()),
        None => {
            if !monitor_name.is_empty() {
                let available: Vec<&str> = state.outputs.iter().map(|o| o.name.as_str()).collect();
                warn!(
                    requested = monitor_name,
                    available = ?available,
                    "requested monitor did not match any Wayland wl_output; falling back to first output"
                );
            }
            state.outputs.first().map(|o| o.proxy.clone())
        }
    };

    let Some(target_output) = target_output else {
        let _ = init_tx.send(Ok(None));
        return;
    };

    let frame_interval = Duration::from_secs_f64(1.0 / f64::from(target_fps));

    // Prefer standardized `ext-image-copy-capture-v1`, fall back to `zwlr-screencopy-manager-v1`.
    if let (Some(out_mgr), Some(cap_mgr)) =
        (state.ext_output_mgr.clone(), state.ext_capture_mgr.clone())
    {
        let source = out_mgr.create_source(&target_output, &qh, ());
        let session = cap_mgr.create_session(&source, Options::PaintCursors, &qh, ());
        while !state.ext_constraints.complete && !state.ext_constraints.stopped {
            match dispatch_with_stop(&mut queue, &mut state, &stop, POLL_TIMEOUT_MS) {
                Ok(true) => {}
                Ok(false) => {
                    session.destroy();
                    source.destroy();
                    let _ = init_tx.send(Ok(None));
                    return;
                }
                Err(e) => {
                    session.destroy();
                    source.destroy();
                    let _ = init_tx.send(Err(format!(
                        "ext-image-copy-capture init dispatch failed: {e}"
                    )));
                    return;
                }
            }
        }
        if state.ext_constraints.stopped
            || state.ext_constraints.size.is_none()
            || state.ext_constraints.format.is_none()
        {
            session.destroy();
            source.destroy();
            // Fall through to wlr-screencopy if available.
        } else {
            let _ = init_tx.send(Ok(Some("wayland-ext-image-copy-capture-v1")));
            stream_ext_image_copy(
                &mut queue,
                &qh,
                &mut state,
                &shm,
                &out_mgr,
                &cap_mgr,
                &target_output,
                source,
                session,
                frame_interval,
                &frame_tx,
                &stop,
                &frame_pool,
            );
            return;
        }
    }

    if let Some(screencopy) = state.wlr_screencopy.clone() {
        let _ = init_tx.send(Ok(Some("wayland-zwlr-screencopy-v1")));
        stream_wlr_screencopy(
            &mut queue,
            &qh,
            &mut state,
            &shm,
            &screencopy,
            &target_output,
            frame_interval,
            &frame_tx,
            &stop,
            &frame_pool,
        );
        return;
    }

    let _ = init_tx.send(Ok(None));
}

#[allow(clippy::too_many_arguments)]
fn stream_ext_image_copy(
    queue: &mut EventQueue<WaylandState>,
    qh: &QueueHandle<WaylandState>,
    state: &mut WaylandState,
    shm: &WlShm,
    out_mgr: &ExtOutputImageCaptureSourceManagerV1,
    cap_mgr: &ExtImageCopyCaptureManagerV1,
    target_output: &WlOutput,
    mut source: ExtImageCaptureSourceV1,
    mut session: ExtImageCopyCaptureSessionV1,
    frame_interval: Duration,
    frame_tx: &Sender<CapturedRawFrame>,
    stop: &Arc<AtomicBool>,
    frame_pool: &Arc<RwLock<Option<FramePool>>>,
) {
    let mut cached_buf: Option<PersistentShmBuffer> = None;
    let mut next_tick = Instant::now();
    let mut recreate_failures = 0u32;

    while !stop.load(Ordering::Acquire) {
        if state.ext_constraints.stopped {
            recreate_failures += 1;
            if recreate_failures > MAX_SESSION_RECREATES {
                warn!(
                    attempts = MAX_SESSION_RECREATES,
                    "ext-image-copy-capture session stopped repeatedly; ending Wayland stream"
                );
                break;
            }
            warn!(
                attempt = recreate_failures,
                "ext-image-copy-capture session stopped by compositor; attempting to recreate"
            );
            cached_buf = None;
            session.destroy();
            source.destroy();
            sleep_with_stop(Duration::from_millis(100), stop);
            if stop.load(Ordering::Acquire) {
                return;
            }
            state.ext_constraints = ExtConstraints::default();
            source = out_mgr.create_source(target_output, qh, ());
            session = cap_mgr.create_session(&source, Options::PaintCursors, qh, ());
            continue;
        }

        // Always wait until the compositor finishes delivering the full constraint set (`Done`)
        // before allocating or re-allocating SHM buffers.
        if !state.ext_constraints.complete {
            match dispatch_with_stop(queue, state, stop, POLL_TIMEOUT_MS) {
                Ok(true) => continue,
                Ok(false) => break,
                Err(err) => {
                    warn!(error = %err, "Wayland dispatch failed awaiting buffer constraints");
                    break;
                }
            }
        }

        let (Some((width, height)), Some(format)) =
            (state.ext_constraints.size, state.ext_constraints.format)
        else {
            match dispatch_with_stop(queue, state, stop, POLL_TIMEOUT_MS) {
                Ok(true) => continue,
                Ok(false) => break,
                Err(_) => break,
            }
        };
        let Some(stride) = width.checked_mul(4) else {
            break;
        };
        let spec = ShmSpec {
            format,
            width,
            height,
            stride,
        };

        if cached_buf.as_ref().is_none_or(|b| b.spec != spec) {
            match PersistentShmBuffer::create(shm, spec, qh) {
                Ok(buf) => cached_buf = Some(buf),
                Err(err) => {
                    warn!(error = %err, "failed to allocate persistent Wayland SHM buffer");
                    break;
                }
            }
        }

        let Some(ref shm_buf) = cached_buf else {
            break;
        };

        state.ext_frame = ExtFrameState::default();
        let frame_obj = session.create_frame(qh, ());
        frame_obj.attach_buffer(&shm_buf.buffer);
        frame_obj.damage_buffer(0, 0, width as i32, height as i32);
        frame_obj.capture();

        while !state.ext_frame.ready
            && state.ext_frame.failed.is_none()
            && !state.ext_constraints.stopped
        {
            match dispatch_with_stop(queue, state, stop, POLL_TIMEOUT_MS) {
                Ok(true) => {}
                Ok(false) => {
                    frame_obj.destroy();
                    session.destroy();
                    source.destroy();
                    return;
                }
                Err(err) => {
                    warn!(error = %err, "Wayland dispatch failed awaiting ext capture frame");
                    frame_obj.destroy();
                    session.destroy();
                    source.destroy();
                    return;
                }
            }
        }
        frame_obj.destroy();

        if state.ext_frame.ready {
            recreate_failures = 0;
            let pool_opt = frame_pool.read().ok().and_then(|g| g.clone());
            match shm_buf.read_rgba(state.ext_frame.transform, pool_opt.as_ref()) {
                Ok(captured) => push_latest(frame_tx, captured, pool_opt.as_ref()),
                Err(err) => warn!(error = %err, "failed to decode Wayland SHM frame"),
            }
        } else if let Some(WEnum::Value(ext_frame::FailureReason::BufferConstraints)) =
            state.ext_frame.failed
        {
            cached_buf = None;
            let _ = queue.roundtrip(state);
            sleep_with_stop(Duration::from_millis(16), stop);
            continue;
        }

        pace_deadline(&mut next_tick, frame_interval, stop);
    }

    session.destroy();
    source.destroy();
}

#[allow(clippy::too_many_arguments)]
fn stream_wlr_screencopy(
    queue: &mut EventQueue<WaylandState>,
    qh: &QueueHandle<WaylandState>,
    state: &mut WaylandState,
    shm: &WlShm,
    screencopy: &ZwlrScreencopyManagerV1,
    output: &WlOutput,
    frame_interval: Duration,
    frame_tx: &Sender<CapturedRawFrame>,
    stop: &Arc<AtomicBool>,
    frame_pool: &Arc<RwLock<Option<FramePool>>>,
) {
    let mut cached_buf: Option<PersistentShmBuffer> = None;
    let mut next_tick = Instant::now();

    while !stop.load(Ordering::Acquire) {
        state.wlr_frame = WlrFrameState::default();
        // overlay_cursor = 1 so mouse cursor is visible in screen shares / streams.
        let frame_obj = screencopy.capture_output(1, output, qh, ());

        while state.wlr_frame.spec.is_none() && !state.wlr_frame.failed {
            match dispatch_with_stop(queue, state, stop, POLL_TIMEOUT_MS) {
                Ok(true) => {}
                Ok(false) | Err(_) => {
                    frame_obj.destroy();
                    return;
                }
            }
        }

        if state.wlr_frame.failed {
            frame_obj.destroy();
            pace_deadline(&mut next_tick, frame_interval, stop);
            continue;
        }

        let Some(spec) = state.wlr_frame.spec else {
            frame_obj.destroy();
            continue;
        };

        if cached_buf.as_ref().is_none_or(|b| b.spec != spec) {
            match PersistentShmBuffer::create(shm, spec, qh) {
                Ok(buf) => cached_buf = Some(buf),
                Err(err) => {
                    warn!(error = %err, "failed to allocate persistent wlr SHM buffer");
                    frame_obj.destroy();
                    break;
                }
            }
        }

        let Some(ref shm_buf) = cached_buf else {
            frame_obj.destroy();
            break;
        };

        frame_obj.copy(&shm_buf.buffer);
        while !state.wlr_frame.ready && !state.wlr_frame.failed {
            match dispatch_with_stop(queue, state, stop, POLL_TIMEOUT_MS) {
                Ok(true) => {}
                Ok(false) | Err(_) => {
                    frame_obj.destroy();
                    return;
                }
            }
        }
        frame_obj.destroy();

        if state.wlr_frame.ready {
            let transform = if state.wlr_frame.y_invert {
                Transform::Flipped180
            } else {
                Transform::Normal
            };
            let pool_opt = frame_pool.read().ok().and_then(|g| g.clone());
            match shm_buf.read_rgba(transform, pool_opt.as_ref()) {
                Ok(captured) => push_latest(frame_tx, captured, pool_opt.as_ref()),
                Err(err) => warn!(error = %err, "failed to decode wlr-screencopy frame"),
            }
        }

        pace_deadline(&mut next_tick, frame_interval, stop);
    }
}

/// Non-blocking latest-frame push (never stalls compositor capture if consumer lags,
/// and recycles any dropped buffer back to the zero-alloc `FramePool`).
#[inline]
fn push_latest(
    tx: &Sender<CapturedRawFrame>,
    frame: CapturedRawFrame,
    frame_pool: Option<&FramePool>,
) {
    if let Err(err) = tx.try_send(frame) {
        let mut dropped = err.into_inner();
        if let Some(pool) = frame_pool {
            pool.release_vec(std::mem::take(&mut dropped.rgba));
        }
        // Otherwise `dropped` falls out of scope and `CapturedRawFrame::drop` zeroizes `rgba`.
    }
}

/// Sleeps up to `dur` in <= 50 ms increments so `stop` is observed promptly.
fn sleep_with_stop(dur: Duration, stop: &AtomicBool) {
    let deadline = Instant::now() + dur;
    while !stop.load(Ordering::Acquire) {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let step = (deadline - now).min(Duration::from_millis(50));
        thread::sleep(step);
    }
}

/// Drift-free frame pacer that wakes promptly on `stop`.
#[inline]
fn pace_deadline(next_tick: &mut Instant, interval: Duration, stop: &AtomicBool) {
    *next_tick += interval;
    let now = Instant::now();
    if *next_tick > now {
        sleep_with_stop(*next_tick - now, stop);
    } else if now.saturating_duration_since(*next_tick) > interval * 2 {
        *next_tick = now;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_transforms_preserve_and_rotate_pixels_correctly() {
        // 2x2 image:
        // [A, B]
        // [C, D]
        let a = [10u8, 0, 0, 255];
        let b = [20u8, 0, 0, 255];
        let c = [30u8, 0, 0, 255];
        let d = [40u8, 0, 0, 255];
        let make = || [a, b, c, d].concat();

        let (w, h, yinv) =
            apply_buffer_transform(Zeroizing::new(make()), 2, 2, Transform::Flipped180, None);
        assert_eq!((w, h), (2, 2));
        assert_eq!(&*yinv, &[c, d, a, b].concat());

        let (w, h, flip) =
            apply_buffer_transform(Zeroizing::new(make()), 2, 2, Transform::Flipped, None);
        assert_eq!((w, h), (2, 2));
        assert_eq!(&*flip, &[b, a, d, c].concat());

        let (w, h, rot180) =
            apply_buffer_transform(Zeroizing::new(make()), 2, 2, Transform::_180, None);
        assert_eq!((w, h), (2, 2));
        assert_eq!(&*rot180, &[d, c, b, a].concat());

        // 2x1 -> rotated 90° becomes 1x2
        let (w, h, rot90) =
            apply_buffer_transform(Zeroizing::new([a, b].concat()), 2, 1, Transform::_90, None);
        assert_eq!((w, h), (1, 2));
        assert_eq!(&*rot90, &[a, b].concat());
    }
}
