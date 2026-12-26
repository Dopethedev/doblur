//! Strictly local Unix-domain-socket IPC (`doblur ctl <command>`) for Wayland compositor
//! shortcuts (Niri, Hyprland, Sway, GNOME, KDE) and Stream Deck / macro buttons.
//!
//! Zero TCP sockets, zero network listeners, owner-UID (`0600`) verified on both server and client,
//! bounded to 512-byte single-line commands, and never transmits or logs any secret text.

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::{Arc, RwLock};
#[cfg(unix)]
use std::thread::JoinHandle;

use anyhow::Result;
use doblur_core::{MaskStyle, PanicController, PanicMode, Rect, SessionAuditCounters};
use doblur_detect::LayeredDetector;

use crate::config::{AppConfig, NotificationCorner, ProfileName};
use crate::session::{
    apply_live_notification_mask, apply_live_profile_switch, ProfileSwitchContext,
    LIVE_STATUS_FAIL_CLOSED, LIVE_STATUS_REDACTING,
};

/// Maximum accepted command line length in bytes over the local IPC socket.
#[cfg(unix)]
const MAX_IPC_COMMAND_BYTES: u64 = 512;

/// Maximum accepted reply length in bytes on the client side.
#[cfg(unix)]
const MAX_IPC_REPLY_BYTES: u64 = 4096;

/// Shared lock-free / `RwLock` control handles bridged between [`crate::session::LiveSession`]
/// and the local [`IpcServer`].
#[derive(Clone)]
#[cfg_attr(not(unix), allow(dead_code))]
pub struct IpcControls {
    pub panic_controller: PanicController,
    pub live_status: Arc<AtomicU8>,
    pub live_fps_x10: Arc<AtomicU32>,
    pub audit_counters: Arc<SessionAuditCounters>,
    pub detector: Arc<LayeredDetector>,
    pub active_profile: Arc<RwLock<ProfileName>>,
    pub custom_blocklist: Arc<RwLock<Vec<String>>>,
    pub mask_style: Arc<RwLock<MaskStyle>>,
    pub strict_window_fail_closed: Arc<AtomicBool>,
    pub notification_enabled: Arc<AtomicBool>,
    pub notification_corner: Arc<RwLock<NotificationCorner>>,
    pub notification_mask: Arc<RwLock<Option<Rect>>>,
    pub force_rescan: Arc<AtomicBool>,
    pub ocr_active: bool,
    pub physical_dims: (u32, u32),
    pub base_config: AppConfig,
}

impl fmt::Debug for IpcControls {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IpcControls")
            .field("panic_active", &self.panic_controller.is_active())
            .field("ocr_active", &self.ocr_active)
            .field("physical_dims", &self.physical_dims)
            .finish_non_exhaustive()
    }
}

#[cfg_attr(not(unix), allow(dead_code))]
impl IpcControls {
    /// Updates the OS notification corner mask immediately in the running pipeline.
    pub fn set_notification_mask(&self, enabled: bool, corner: NotificationCorner) {
        apply_live_notification_mask(
            enabled,
            corner,
            &self.base_config,
            self.physical_dims,
            &self.notification_enabled,
            &self.notification_corner,
            &self.notification_mask,
        );
    }

    /// Toggles the OS notification corner mask on/off and returns the new enabled state.
    pub fn toggle_notification_mask(&self) -> bool {
        let next = !self.notification_enabled.load(Ordering::Acquire);
        let corner = self
            .notification_corner
            .read()
            .map(|g| *g)
            .unwrap_or(self.base_config.notification_mask.corner);
        self.set_notification_mask(next, corner);
        next
    }

    /// Hot-switches the active security profile while preserving the live custom blocklist,
    /// atomically synchronizing detection rules, strict fail-closed state, irreversible mask
    /// enforcement, OS notification masking, and triggering an immediate full-frame rescan.
    pub fn switch_profile(&self, profile: ProfileName) -> Result<()> {
        apply_live_profile_switch(
            profile,
            &ProfileSwitchContext {
                base_config: &self.base_config,
                detector: &self.detector,
                active_profile: &self.active_profile,
                custom_blocklist: &self.custom_blocklist,
                strict_window_fail_closed: &self.strict_window_fail_closed,
                mask_style: &self.mask_style,
                notification_enabled: &self.notification_enabled,
                notification_corner: &self.notification_corner,
                notification_mask: &self.notification_mask,
                physical_dims: self.physical_dims,
                force_rescan: &self.force_rescan,
            },
        )
    }

    /// Formats a crisp 1-line privacy-safe JSON status payload (zero secret text).
    pub fn status_json(&self) -> String {
        let redactions = self.audit_counters.snapshot().total_redactions;
        let notif = self.notification_enabled.load(Ordering::Acquire);
        let live_st = self.live_status.load(Ordering::Acquire);
        let state = if self.panic_controller.is_active() {
            match self.panic_controller.mode() {
                PanicMode::Blackout => "panic",
                PanicMode::FreezeSafeFrame => "freeze",
            }
        } else if live_st == LIVE_STATUS_FAIL_CLOSED {
            "fail_closed"
        } else if live_st == LIVE_STATUS_REDACTING && redactions > 0 {
            "redacting"
        } else {
            "active"
        };
        let profile = self
            .active_profile
            .read()
            .map(|g| g.as_str())
            .unwrap_or_else(|_| self.base_config.active_profile.as_str());
        let fps = f64::from(self.live_fps_x10.load(Ordering::Acquire)) / 10.0;
        let ocr_active = self.ocr_active;
        format!(
            "{{\"state\":\"{state}\",\"profile\":\"{profile}\",\"redactions\":{redactions},\"fps\":{fps:.1},\"ocr_active\":{ocr_active},\"notif\":{notif}}}"
        )
    }

    /// Executes a single local control command and returns its single-line response (without trailing `\n`).
    pub fn handle_command(&self, raw_line: &str) -> String {
        let trimmed = raw_line.trim();
        let mut parts = trimmed.split_whitespace();
        let Some(cmd) = parts.next() else {
            return "ERR empty command".to_string();
        };

        match cmd {
            "panic" => {
                self.panic_controller.engage_with_mode(PanicMode::Blackout);
                "OK panic".to_string()
            }
            "freeze" => {
                self.panic_controller
                    .engage_with_mode(PanicMode::FreezeSafeFrame);
                "OK freeze".to_string()
            }
            "resume" => {
                self.panic_controller.set_active(false);
                "OK resume".to_string()
            }
            "toggle-panic" => {
                let active = self.panic_controller.toggle_mode(PanicMode::Blackout);
                if active {
                    "OK panic".to_string()
                } else {
                    "OK resume".to_string()
                }
            }
            "toggle-freeze" => {
                let active = self
                    .panic_controller
                    .toggle_mode(PanicMode::FreezeSafeFrame);
                if active {
                    "OK freeze".to_string()
                } else {
                    "OK resume".to_string()
                }
            }
            "toggle-notif" => {
                let enabled = self.toggle_notification_mask();
                if enabled {
                    "OK notif=on".to_string()
                } else {
                    "OK notif=off".to_string()
                }
            }
            "profile" => match parts.next().and_then(ProfileName::parse_name) {
                Some(profile) => match self.switch_profile(profile) {
                    Ok(()) => format!("OK profile={}", profile.as_str()),
                    Err(err) => format!("ERR {err}"),
                },
                None => "ERR expected profile: dev | streamer | strict | ai-agent".to_string(),
            },
            "status" => self.status_json(),
            _ => "ERR unknown command".to_string(),
        }
    }
}

/// Resolves the default local Unix IPC socket path:
/// `$XDG_RUNTIME_DIR/doblur.sock` (fallback `<temp_dir>/doblur-<uid>/doblur.sock`).
pub fn default_socket_path() -> PathBuf {
    #[cfg(unix)]
    {
        if let Some(runtime_dir) = std::env::var_os("XDG_RUNTIME_DIR") {
            if !runtime_dir.is_empty() {
                return PathBuf::from(runtime_dir).join("doblur.sock");
            }
        }
        let uid = rustix::process::getuid().as_raw();
        std::env::temp_dir()
            .join(format!("doblur-{uid}"))
            .join("doblur.sock")
    }
    #[cfg(not(unix))]
    {
        PathBuf::from("doblur.sock")
    }
}

/// Background local Unix-domain-socket server for live session control (`doblur ctl`).
pub struct IpcServer {
    #[cfg(unix)]
    socket_path: PathBuf,
    #[cfg(unix)]
    stop_flag: Arc<AtomicBool>,
    #[cfg(unix)]
    thread: Option<JoinHandle<()>>,
}

impl fmt::Debug for IpcServer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[cfg(unix)]
        {
            f.debug_struct("IpcServer")
                .field("socket_path", &self.socket_path)
                .field("running", &self.thread.is_some())
                .finish()
        }
        #[cfg(not(unix))]
        {
            f.debug_struct("IpcServer")
                .field("supported", &false)
                .finish()
        }
    }
}

#[cfg(unix)]
mod unix_impl {
    use std::fs;
    use std::io::{self, BufRead, BufReader, Read, Write};
    use std::net::Shutdown;
    use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt};
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    use anyhow::{bail, Context, Result};
    use tracing::{debug, info, warn};

    use super::{IpcControls, IpcServer, MAX_IPC_COMMAND_BYTES, MAX_IPC_REPLY_BYTES};

    impl IpcServer {
        /// Starts the local Unix-domain-socket IPC server at `socket_path` with `0o600` permissions.
        pub fn start(socket_path: PathBuf, controls: IpcControls) -> Result<Self> {
            let my_uid = rustix::process::getuid().as_raw();

            // Create and verify the parent directory before touching `socket_path`: must be a
            // real directory (never a symlink) owned by `my_uid` with no group/other permissions.
            if let Some(parent) = socket_path.parent() {
                if !parent.as_os_str().is_empty() {
                    if fs::symlink_metadata(parent).is_err() {
                        let mut builder = fs::DirBuilder::new();
                        builder.recursive(true).mode(0o700);
                        builder.create(parent).with_context(|| {
                            format!("failed to create IPC socket dir {}", parent.display())
                        })?;
                    }
                    let parent_meta = fs::symlink_metadata(parent).with_context(|| {
                        format!("failed to inspect IPC socket dir {}", parent.display())
                    })?;
                    if parent_meta.file_type().is_symlink() || !parent_meta.file_type().is_dir() {
                        bail!(
                            "refusing to use non-directory or symlink IPC socket dir: {}",
                            parent.display()
                        );
                    }
                    if parent_meta.uid() != my_uid {
                        bail!(
                            "refusing to use IPC socket dir {} owned by UID {} (expected {})",
                            parent.display(),
                            parent_meta.uid(),
                            my_uid
                        );
                    }
                    let parent_mode = parent_meta.mode() & 0o777;
                    if (parent_mode & 0o077) != 0 {
                        bail!(
                            "refusing to use IPC socket dir {} with unsafe permissions {:03o} (require 0700)",
                            parent.display(),
                            parent_mode
                        );
                    }
                }
            }

            // Check any existing path at `socket_path` safely without following symlinks.
            if let Ok(meta) = fs::symlink_metadata(&socket_path) {
                if meta.file_type().is_symlink() {
                    bail!(
                        "refusing to bind IPC socket over symlink: {}",
                        socket_path.display()
                    );
                }
                if !meta.file_type().is_socket() {
                    bail!(
                        "refusing to remove non-socket path at IPC location: {}",
                        socket_path.display()
                    );
                }
                if meta.uid() != my_uid {
                    bail!(
                        "refusing to touch IPC socket owned by another UID ({}) at {}",
                        meta.uid(),
                        socket_path.display()
                    );
                }
                match UnixStream::connect(&socket_path) {
                    Ok(_) => {
                        bail!(
                            "another live doblur session is already listening at {}",
                            socket_path.display()
                        );
                    }
                    Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => {
                        fs::remove_file(&socket_path).with_context(|| {
                            format!("failed to clean stale IPC socket {}", socket_path.display())
                        })?;
                    }
                    Err(err) => {
                        return Err(err).with_context(|| {
                            format!(
                                "failed to probe existing IPC socket {}",
                                socket_path.display()
                            )
                        });
                    }
                }
            }

            let listener = UnixListener::bind(&socket_path).with_context(|| {
                format!("failed to bind local IPC socket {}", socket_path.display())
            })?;
            if let Err(err) = fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o600)) {
                let _ = fs::remove_file(&socket_path);
                return Err(err).with_context(|| {
                    format!(
                        "failed to set 0600 permissions on IPC socket {}",
                        socket_path.display()
                    )
                });
            }
            listener
                .set_nonblocking(true)
                .context("failed to configure non-blocking IPC listener")?;

            info!(socket = %socket_path.display(), "local Unix IPC control socket ready");

            let stop_flag = Arc::new(AtomicBool::new(false));
            let stop_worker = Arc::clone(&stop_flag);

            let thread = thread::Builder::new()
                .name("doblur-ipc".to_string())
                .spawn(move || {
                    while !stop_worker.load(Ordering::Acquire) {
                        match listener.accept() {
                            Ok((stream, _addr)) => {
                                handle_client_connection(stream, &controls);
                            }
                            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                                thread::sleep(Duration::from_millis(25));
                            }
                            Err(err) => {
                                debug!(error = %err, "local IPC accept error");
                                thread::sleep(Duration::from_millis(50));
                            }
                        }
                    }
                })
                .context("failed to spawn doblur-ipc thread")?;

            Ok(Self {
                socket_path,
                stop_flag,
                thread: Some(thread),
            })
        }

        /// Stops the IPC listener thread and removes the Unix socket file cleanly.
        pub fn stop(&mut self) {
            self.stop_flag.store(true, Ordering::SeqCst);
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
            let my_uid = rustix::process::getuid().as_raw();
            if let Ok(meta) = fs::symlink_metadata(&self.socket_path) {
                if !meta.file_type().is_symlink()
                    && meta.file_type().is_socket()
                    && meta.uid() == my_uid
                {
                    if let Err(err) = fs::remove_file(&self.socket_path) {
                        warn!(
                            socket = %self.socket_path.display(),
                            error = %err,
                            "failed to remove local IPC socket on shutdown"
                        );
                    }
                }
            }
        }
    }

    impl Drop for IpcServer {
        fn drop(&mut self) {
            self.stop();
        }
    }

    fn handle_client_connection(mut stream: UnixStream, controls: &IpcControls) {
        let timeout = Some(Duration::from_millis(250));
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_read_timeout(timeout);
        let _ = stream.set_write_timeout(timeout);

        let mut raw_buf = Vec::new();
        let read_res = {
            let limited = (&stream).take(MAX_IPC_COMMAND_BYTES + 1);
            let mut reader = BufReader::new(limited);
            reader.read_until(b'\n', &mut raw_buf)
        };

        let response = match read_res {
            Ok(0) => return,
            Ok(_) => {
                let too_long = raw_buf.len() as u64 > MAX_IPC_COMMAND_BYTES;
                let missing_newline_at_limit =
                    raw_buf.len() as u64 >= MAX_IPC_COMMAND_BYTES && !raw_buf.ends_with(b"\n");
                if too_long || missing_newline_at_limit {
                    "ERR invalid or oversized command".to_string()
                } else {
                    match std::str::from_utf8(&raw_buf) {
                        Ok(line) => controls.handle_command(line),
                        Err(_) => "ERR invalid or oversized command".to_string(),
                    }
                }
            }
            Err(_) => "ERR invalid or oversized command".to_string(),
        };

        let _ = stream.write_all(response.as_bytes());
        let _ = stream.write_all(b"\n");
        let _ = stream.flush();
        let _ = stream.shutdown(Shutdown::Write);
        // Drain any already-buffered excess bytes non-blockingly (bounded) so closing the socket
        // after rejecting an oversized command does not send ECONNRESET before the client reads
        // our `ERR ...` reply.
        let _ = stream.set_nonblocking(true);
        let mut drain = [0u8; 512];
        for _ in 0..8 {
            match stream.read(&mut drain) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
        }
    }

    /// Sends a single control command to a running local `doblur` instance via its Unix socket,
    /// verifying socket type and UID ownership before connecting.
    pub fn send_command(socket_path: &Path, command: &str) -> Result<String> {
        let meta = fs::symlink_metadata(socket_path).with_context(|| {
            format!(
                "no running doblur session found (could not stat {})",
                socket_path.display()
            )
        })?;
        if meta.file_type().is_symlink() {
            bail!(
                "refusing to connect to symlink at {}",
                socket_path.display()
            );
        }
        if !meta.file_type().is_socket() {
            bail!(
                "IPC path {} is not a Unix domain socket",
                socket_path.display()
            );
        }
        let my_uid = rustix::process::getuid().as_raw();
        if meta.uid() != my_uid {
            bail!(
                "refusing to connect to IPC socket {} owned by UID {} (expected current UID {})",
                socket_path.display(),
                meta.uid(),
                my_uid
            );
        }

        let mut stream = UnixStream::connect(socket_path).with_context(|| {
            format!(
                "failed to connect to doblur session at {} (is doblur running?)",
                socket_path.display()
            )
        })?;
        let timeout = Some(Duration::from_secs(2));
        stream.set_read_timeout(timeout)?;
        stream.set_write_timeout(timeout)?;

        stream
            .write_all(format!("{}\n", command.trim()).as_bytes())
            .context("failed to write IPC command")?;
        stream.flush().context("failed to flush IPC command")?;
        let _ = stream.shutdown(Shutdown::Write);

        let mut reply = String::new();
        stream
            .take(MAX_IPC_REPLY_BYTES)
            .read_to_string(&mut reply)
            .context("failed to read IPC reply")?;
        let trimmed = reply.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            bail!(
                "received empty reply from doblur IPC socket {}",
                socket_path.display()
            );
        }
        Ok(trimmed.to_string())
    }
}

#[cfg(not(unix))]
mod non_unix_impl {
    use std::path::{Path, PathBuf};

    use anyhow::Result;

    use super::{IpcControls, IpcServer};

    impl IpcServer {
        /// No-op stub on non-Unix platforms (local Unix domain sockets are unavailable).
        pub fn start(_socket_path: PathBuf, _controls: IpcControls) -> Result<Self> {
            Ok(Self {})
        }

        /// Stops the stub IPC server.
        pub fn stop(&mut self) {}
    }

    /// Returns an actionable error on non-Unix platforms.
    pub fn send_command(_socket_path: &Path, _command: &str) -> Result<String> {
        anyhow::bail!(
            "local IPC control (`doblur ctl`) is currently supported on Unix (Linux/macOS) only"
        )
    }
}

#[cfg(unix)]
pub use unix_impl::send_command;

#[cfg(not(unix))]
pub use non_unix_impl::send_command;
