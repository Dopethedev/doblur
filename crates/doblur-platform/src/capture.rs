use std::thread::{self, JoinHandle};
use std::time::Duration;

use crossbeam_channel::{bounded, Receiver, Sender};
use doblur_core::{Frame, FramePool};
#[cfg(not(target_os = "linux"))]
use tracing::info;
use tracing::warn;
use xcap::{FrameReceiver, Monitor, VideoRecorder};
use zeroize::Zeroize;

use crate::error::PlatformError;
use crate::traits::{MonitorInfo, ScreenCapturer};
#[cfg(target_os = "linux")]
use crate::wayland_capture::{WaylandRecvError, WaylandStreamCapturer};

/// Enumerates all connected displays using `xcap`.
pub fn list_monitors() -> Result<Vec<MonitorInfo>, PlatformError> {
    let monitors = Monitor::all().map_err(|e| PlatformError::CaptureFailed {
        message: e.to_string(),
    })?;

    let mut infos = Vec::with_capacity(monitors.len());
    for (index, mon) in monitors.iter().enumerate() {
        let id = mon.id().unwrap_or(index as u32);
        let name = mon
            .friendly_name()
            .or_else(|_| mon.name())
            .unwrap_or_else(|_| format!("Monitor {index}"));
        let x = mon.x().unwrap_or(0);
        let y = mon.y().unwrap_or(0);
        let width = mon.width().unwrap_or(0);
        let height = mon.height().unwrap_or(0);
        let is_primary = mon.is_primary().unwrap_or(index == 0);

        infos.push(MonitorInfo {
            index,
            id,
            name,
            x,
            y,
            width,
            height,
            is_primary,
        });
    }
    Ok(infos)
}

struct StreamingRecorder {
    _recorder: VideoRecorder,
    receiver: FrameReceiver,
}

/// Dedicated worker thread owning `xcap::Monitor` and `xcap::VideoRecorder` locally.
///
/// On Windows (`HMONITOR` `*mut c_void`) and macOS (`SCStream` Objective-C pointers), `xcap`
/// monitor/recorder handles are `!Send`. Owning them strictly on a single worker thread keeps
/// `XcapCapturer: Send` across Linux, macOS, and Windows with zero `unsafe` code.
struct XcapWorker {
    req_tx: Option<Sender<u64>>,
    resp_rx: Receiver<Result<Frame, PlatformError>>,
    streaming: bool,
    handle: Option<JoinHandle<()>>,
}

impl XcapWorker {
    fn spawn(
        target_idx: usize,
        monitor_id: u32,
        monitor_name: String,
        target_fps: u32,
    ) -> Result<Self, PlatformError> {
        let (init_tx, init_rx) = bounded::<Result<bool, PlatformError>>(1);
        let (req_tx, req_rx) = bounded::<u64>(1);
        let (resp_tx, resp_rx) = bounded::<Result<Frame, PlatformError>>(1);

        let handle = thread::Builder::new()
            .name("doblur-xcap-capture".to_string())
            .spawn(move || {
                let monitors = match Monitor::all() {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = init_tx.send(Err(PlatformError::CaptureFailed {
                            message: format!("failed to enumerate displays: {e}"),
                        }));
                        return;
                    }
                };
                if monitors.is_empty() {
                    let _ = init_tx.send(Err(PlatformError::MonitorNotFound {
                        index: target_idx,
                        available: 0,
                    }));
                    return;
                }

                let available = monitors.len();
                let monitor = monitors
                    .iter()
                    .position(|m| m.id().ok() == Some(monitor_id))
                    .or_else(|| (target_idx < available).then_some(target_idx))
                    .and_then(|idx| monitors.into_iter().nth(idx));

                let Some(monitor) = monitor else {
                    let _ = init_tx.send(Err(PlatformError::MonitorNotFound {
                        index: target_idx,
                        available,
                    }));
                    return;
                };

                #[cfg(target_os = "linux")]
                let mut stream: Option<StreamingRecorder> = {
                    let _ = (&monitor_name, target_fps);
                    // Avoid blocking on XDG Portal dialogs on Wayland; allow xcap VideoRecorder on X11.
                    let is_wayland = std::env::var("XDG_SESSION_TYPE")
                        .map(|v| v.eq_ignore_ascii_case("wayland"))
                        .unwrap_or(false)
                        || std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
                    if is_wayland {
                        None
                    } else {
                        match monitor.video_recorder() {
                            Ok((recorder, receiver)) => match recorder.start() {
                                Ok(()) => Some(StreamingRecorder {
                                    _recorder: recorder,
                                    receiver,
                                }),
                                Err(err) => {
                                    warn!(error = %err, "xcap X11 VideoRecorder start failed; falling back to capture_image");
                                    None
                                }
                            },
                            Err(err) => {
                                warn!(error = %err, "xcap X11 VideoRecorder unavailable; falling back to capture_image");
                                None
                            }
                        }
                    }
                };

                #[cfg(not(target_os = "linux"))]
                let mut stream = match monitor.video_recorder() {
                    Ok((recorder, receiver)) => match recorder.start() {
                        Ok(()) => {
                            info!(
                                monitor = %monitor_name,
                                fps = target_fps,
                                "started persistent high-FPS xcap VideoRecorder stream"
                            );
                            Some(StreamingRecorder {
                                _recorder: recorder,
                                receiver,
                            })
                        }
                        Err(err) => {
                            warn!(error = %err, "xcap VideoRecorder start failed; falling back to capture_image");
                            None
                        }
                    },
                    Err(err) => {
                        warn!(error = %err, "xcap VideoRecorder unavailable; falling back to capture_image");
                        None
                    }
                };

                if init_tx.send(Ok(stream.is_some())).is_err() {
                    return;
                }

                while let Ok(frame_id) = req_rx.recv() {
                    let result = capture_from_monitor(&monitor, &mut stream, frame_id);
                    if resp_tx.send(result).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| PlatformError::CaptureFailed {
                message: format!("failed to spawn xcap capture worker thread: {e}"),
            })?;

        let streaming = match init_rx.recv() {
            Ok(Ok(streaming)) => streaming,
            Ok(Err(err)) => {
                drop(req_tx);
                let _ = handle.join();
                return Err(err);
            }
            Err(_) => {
                drop(req_tx);
                let _ = handle.join();
                return Err(PlatformError::CaptureFailed {
                    message: "xcap capture worker exited during initialization".to_string(),
                });
            }
        };

        Ok(Self {
            req_tx: Some(req_tx),
            resp_rx,
            streaming,
            handle: Some(handle),
        })
    }

    fn capture_frame(&mut self, frame_id: u64) -> Result<Frame, PlatformError> {
        let Some(ref req_tx) = self.req_tx else {
            return Err(PlatformError::CaptureFailed {
                message: "xcap capture worker is shut down".to_string(),
            });
        };
        if req_tx.send(frame_id).is_err() {
            return Err(PlatformError::CaptureFailed {
                message: "xcap capture worker thread disconnected".to_string(),
            });
        }
        self.resp_rx
            .recv()
            .map_err(|_| PlatformError::CaptureFailed {
                message: "xcap capture worker thread terminated before returning frame".to_string(),
            })?
    }
}

impl Drop for XcapWorker {
    fn drop(&mut self) {
        // Close request channel first so the worker exits its recv loop and drops
        // OS capture handles on the owning thread before join completes.
        self.req_tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn capture_from_monitor(
    monitor: &Monitor,
    stream: &mut Option<StreamingRecorder>,
    frame_id: u64,
) -> Result<Frame, PlatformError> {
    if let Some(ref active_stream) = stream {
        let mut newest = None;
        while let Ok(f) = active_stream.receiver.try_recv() {
            if let Some(mut stale) = newest.replace(f) {
                stale.raw.zeroize();
            }
        }
        let recv_result = match newest {
            Some(f) => Ok(f),
            None => active_stream
                .receiver
                .recv_timeout(Duration::from_millis(100)),
        };

        match recv_result {
            Ok(xframe) => {
                let frame = Frame::from_rgba(xframe.width, xframe.height, xframe.raw, frame_id)?;
                return Ok(frame);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                warn!("xcap VideoRecorder stream disconnected; switching seamlessly to capture_image()");
                *stream = None;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                return Err(PlatformError::CaptureFailed {
                    message: "video stream frame timeout".to_string(),
                });
            }
        }
    }

    let img = monitor
        .capture_image()
        .map_err(|e| PlatformError::CaptureFailed {
            message: e.to_string(),
        })?;
    let width = img.width();
    let height = img.height();
    let raw = img.into_raw();
    let frame = Frame::from_rgba(width, height, raw, frame_id)?;
    Ok(frame)
}

/// Cross-platform screen capturer powered by `xcap` (Linux X11 & Wayland PipeWire, macOS, Windows).
///
/// Uses native Wayland streaming on Linux Wayland, and `xcap::VideoRecorder` persistent streaming
/// on Windows/macOS/X11, falling back cleanly to `Monitor::capture_image()` if streaming is unsupported.
pub struct XcapCapturer {
    info: MonitorInfo,
    #[cfg(target_os = "linux")]
    wayland_stream: Option<WaylandStreamCapturer>,
    xcap_worker: Option<XcapWorker>,
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<XcapCapturer>();
};

impl std::fmt::Debug for XcapCapturer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("XcapCapturer");
        ds.field("info", &self.info);
        #[cfg(target_os = "linux")]
        ds.field("wayland_stream", &self.wayland_stream.is_some());
        ds.field(
            "streaming",
            &self.xcap_worker.as_ref().is_some_and(|w| w.streaming),
        )
        .finish()
    }
}

impl XcapCapturer {
    /// Opens the display at `monitor_index` (0-based; if `None`, selects primary monitor or 0).
    pub fn open(monitor_index: Option<usize>) -> Result<Self, PlatformError> {
        Self::open_with_pool(monitor_index, 30, None)
    }

    /// Opens the display with a target streaming FPS (tries persistent streaming first).
    pub fn open_with_fps(
        monitor_index: Option<usize>,
        target_fps: u32,
    ) -> Result<Self, PlatformError> {
        Self::open_with_pool(monitor_index, target_fps, None)
    }

    /// Opens the display with a target streaming FPS and an optional shared zero-allocation
    /// [`FramePool`] for recycling frame buffers across capture and output.
    pub fn open_with_pool(
        monitor_index: Option<usize>,
        target_fps: u32,
        frame_pool: Option<FramePool>,
    ) -> Result<Self, PlatformError> {
        let monitors = list_monitors()?;
        if monitors.is_empty() {
            return Err(PlatformError::MonitorNotFound {
                index: monitor_index.unwrap_or(0),
                available: 0,
            });
        }

        let target_idx = match monitor_index {
            Some(idx) if idx < monitors.len() => idx,
            Some(idx) => {
                return Err(PlatformError::MonitorNotFound {
                    index: idx,
                    available: monitors.len(),
                });
            }
            None => monitors.iter().position(|m| m.is_primary).unwrap_or(0),
        };

        let info = monitors
            .into_iter()
            .nth(target_idx)
            .ok_or(PlatformError::MonitorNotFound {
                index: target_idx,
                available: 0,
            })?;

        // On Linux Wayland, prefer our persistent native `ext-image-copy-capture-v1` /
        // `zwlr-screencopy-v1` streaming backend (zero portal prompt, reused SHM pool, 60+ FPS).
        // If unavailable (e.g., X11 or portal-only GNOME/KDE), fall back cleanly to xcap.
        #[cfg(target_os = "linux")]
        let wayland_stream =
            match WaylandStreamCapturer::try_open(&info.name, target_fps, frame_pool.clone()) {
                Ok(stream) => stream,
                Err(err) => {
                    warn!(error = %err, "native Wayland 60 FPS stream init failed; using fallback");
                    None
                }
            };
        #[cfg(not(target_os = "linux"))]
        let _ = frame_pool;

        #[cfg(target_os = "linux")]
        let xcap_worker = if wayland_stream.is_some() {
            None
        } else {
            Some(XcapWorker::spawn(
                target_idx,
                info.id,
                info.name.clone(),
                target_fps,
            )?)
        };

        #[cfg(not(target_os = "linux"))]
        let xcap_worker = Some(XcapWorker::spawn(
            target_idx,
            info.id,
            info.name.clone(),
            target_fps,
        )?);

        Ok(Self {
            info,
            #[cfg(target_os = "linux")]
            wayland_stream,
            xcap_worker,
        })
    }

    /// Attaches or replaces the shared zero-allocation [`FramePool`] used by the capture stream
    /// (for example, after probing true physical HiDPI capture dimensions).
    pub fn set_frame_pool(&mut self, pool: FramePool) {
        #[cfg(target_os = "linux")]
        if let Some(ref wl) = self.wayland_stream {
            wl.set_frame_pool(pool);
            return;
        }
        let _ = pool;
    }
}

impl ScreenCapturer for XcapCapturer {
    fn monitor_info(&self) -> &MonitorInfo {
        &self.info
    }

    fn capture_frame(&mut self, frame_id: u64) -> Result<Frame, PlatformError> {
        #[cfg(target_os = "linux")]
        if let Some(ref wl) = self.wayland_stream {
            match wl.next_frame(frame_id) {
                Ok(frame) => return Ok(frame),
                Err(WaylandRecvError::Timeout) => {
                    // Keep the persistent Wayland stream alive across transient idle/DPMS pauses
                    // instead of permanently downgrading to slow fallback capture.
                    return Err(PlatformError::CaptureFailed {
                        message: "Wayland streaming capture timed out waiting for frame (compositor idle)".to_string(),
                    });
                }
                Err(WaylandRecvError::Disconnected) => {
                    warn!(
                        "native Wayland stream worker exited; switching to capture_image fallback"
                    );
                    self.wayland_stream = None;
                }
                Err(WaylandRecvError::Core(err)) => {
                    return Err(PlatformError::Core(err));
                }
            }
        }

        if self.xcap_worker.is_none() {
            self.xcap_worker = Some(XcapWorker::spawn(
                self.info.index,
                self.info.id,
                self.info.name.clone(),
                30,
            )?);
        }

        if let Some(ref mut worker) = self.xcap_worker {
            return worker.capture_frame(frame_id);
        }

        Err(PlatformError::CaptureFailed {
            message: "no active capture backend".to_string(),
        })
    }

    fn backend_name(&self) -> &str {
        #[cfg(target_os = "linux")]
        if let Some(ref wl) = self.wayland_stream {
            return wl.protocol_name();
        }
        if self.xcap_worker.as_ref().is_some_and(|w| w.streaming) {
            return "xcap-video-recorder (streaming)";
        }
        #[cfg(target_os = "linux")]
        {
            "xcap-linux (X11/Wayland PipeWire)"
        }
        #[cfg(target_os = "macos")]
        {
            "xcap-macos (CoreGraphics/ScreenCaptureKit)"
        }
        #[cfg(target_os = "windows")]
        {
            "xcap-windows (DXGI/WGC)"
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
        {
            "xcap"
        }
    }
}
