use doblur_core::{Rect, VisibleWindow};
#[cfg(target_os = "linux")]
use tracing::debug;
use xcap::Window;

use crate::error::PlatformError;
use crate::traits::WindowInspector;

/// Cross-platform window inspector using native Wayland compositor IPC (`niri`) where available
/// and `xcap::Window::all()` across Linux, macOS, and Windows.
#[derive(Debug, Default, Clone, Copy)]
pub struct XcapWindowInspector;

impl WindowInspector for XcapWindowInspector {
    fn visible_windows(
        &self,
        monitor_origin: (i32, i32),
    ) -> Result<Vec<VisibleWindow>, PlatformError> {
        #[cfg(target_os = "linux")]
        let mut niri_err: Option<String> = None;

        #[cfg(target_os = "linux")]
        if let Some(socket_path) = std::env::var_os("NIRI_SOCKET").filter(|v| !v.is_empty()) {
            match niri_ipc::query_visible_windows(
                std::path::Path::new(&socket_path),
                monitor_origin,
            ) {
                Ok(wins) => return Ok(wins),
                Err(err) => {
                    debug!(
                        error = %err,
                        "niri IPC window enumeration failed; falling back to xcap"
                    );
                    niri_err = Some(err);
                }
            }
        }

        let windows = match Window::all() {
            Ok(w) => w,
            Err(e) => {
                #[cfg(target_os = "linux")]
                if let Some(err) = niri_err {
                    return Err(PlatformError::WindowInspectionFailed {
                        message: format!("niri IPC failed ({err}) and xcap fallback failed: {e}"),
                    });
                }
                return Err(PlatformError::WindowInspectionFailed {
                    message: e.to_string(),
                });
            }
        };

        let (ox, oy) = monitor_origin;
        let mut visible = Vec::with_capacity(windows.len());

        for win in windows {
            if win.is_minimized().unwrap_or(false) {
                continue;
            }
            let title = win.title().unwrap_or_default();
            let app_name = win.app_name().unwrap_or_default();
            let is_focused = win.is_focused().unwrap_or(false);
            let width = win.width().unwrap_or(0);
            let height = win.height().unwrap_or(0);

            let rect = if width == 0 || height == 0 {
                // Never silently drop a named window just because geometry is unavailable
                // (e.g. Wayland compositors where xcap returns Err(NotSupported) for bounds):
                // emit a 0x0 sentinel rect so SensitiveAppMatcher fails closed (full-screen blackout).
                if title.is_empty() && app_name.is_empty() {
                    continue;
                }
                Rect::new(0, 0, 0, 0)
            } else {
                let scale = win
                    .current_monitor()
                    .ok()
                    .and_then(|m| m.scale_factor().ok())
                    .filter(|&s| s.is_finite() && s > 0.0)
                    .unwrap_or(1.0);
                let rel_x = win.x().unwrap_or(0).saturating_sub(ox);
                let rel_y = win.y().unwrap_or(0).saturating_sub(oy);
                let x = (rel_x as f32 * scale).round() as i32;
                let y = (rel_y as f32 * scale).round() as i32;
                let sw = (width as f32 * scale).round().max(1.0) as u32;
                let sh = (height as f32 * scale).round().max(1.0) as u32;
                Rect::new(x, y, sw, sh)
            };

            visible.push(VisibleWindow {
                title,
                app_name,
                rect,
                is_focused,
            });
        }

        #[cfg(target_os = "linux")]
        if let Some(err) = niri_err {
            if visible.is_empty() {
                return Err(PlatformError::WindowInspectionFailed {
                    message: format!(
                        "niri IPC failed ({err}) and xcap fallback returned 0 visible windows"
                    ),
                });
            }
        }

        Ok(visible)
    }

    fn backend_name(&self) -> &str {
        #[cfg(target_os = "linux")]
        if std::env::var_os("NIRI_SOCKET").is_some_and(|v| !v.is_empty()) {
            return "niri-ipc-window-inspector";
        }
        "xcap-window-inspector"
    }
}

#[cfg(target_os = "linux")]
mod niri_ipc {
    use std::collections::HashMap;
    use std::fs;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    use std::os::unix::net::UnixStream;
    use std::path::Path;
    use std::time::Duration;

    use doblur_core::{Rect, VisibleWindow};
    use serde::Deserialize;
    use zeroize::Zeroizing;

    const IPC_TIMEOUT: Duration = Duration::from_millis(50);
    const MAX_IPC_LINE_BYTES: u64 = 2 * 1024 * 1024;

    #[derive(Deserialize)]
    struct Reply<T> {
        #[serde(rename = "Ok")]
        ok: Option<T>,
    }

    #[derive(Deserialize)]
    struct WorkspacesPayload {
        #[serde(rename = "Workspaces")]
        workspaces: Vec<NiriWorkspace>,
    }

    #[derive(Deserialize)]
    struct NiriWorkspace {
        id: u64,
        output: Option<String>,
        #[serde(default)]
        is_active: bool,
    }

    #[derive(Deserialize)]
    struct WindowsPayload {
        #[serde(rename = "Windows")]
        windows: Vec<NiriWindow>,
    }

    #[derive(Deserialize)]
    struct NiriWindow {
        title: Option<String>,
        app_id: Option<String>,
        workspace_id: Option<u64>,
        #[serde(default)]
        is_focused: bool,
        layout: Option<NiriWindowLayout>,
    }

    #[derive(Deserialize)]
    struct NiriWindowLayout {
        tile_pos_in_workspace_view: Option<[f64; 2]>,
        window_offset_in_tile: Option<[f64; 2]>,
        window_size: Option<[i32; 2]>,
        tile_size: Option<[f64; 2]>,
    }

    #[derive(Deserialize)]
    struct OutputsPayload {
        #[serde(rename = "Outputs")]
        outputs: HashMap<String, NiriOutput>,
    }

    #[derive(Deserialize)]
    struct NiriOutput {
        logical: Option<NiriLogicalOutput>,
    }

    #[derive(Deserialize)]
    struct NiriLogicalOutput {
        x: i32,
        y: i32,
        scale: f64,
    }

    fn validate_socket_path(socket_path: &Path) -> Result<(), String> {
        let meta = fs::symlink_metadata(socket_path)
            .map_err(|e| format!("niri socket metadata check failed: {e}"))?;
        if !meta.file_type().is_socket() {
            return Err("niri IPC path is not a Unix domain socket".to_string());
        }
        let current_uid = rustix::process::getuid().as_raw();
        if meta.uid() != current_uid {
            return Err(format!(
                "niri IPC socket uid {} does not match current user uid {current_uid}",
                meta.uid()
            ));
        }
        Ok(())
    }

    fn read_bounded_line<R: Read>(stream: R) -> Result<Zeroizing<String>, String> {
        let mut line = Zeroizing::new(String::new());
        let mut reader = BufReader::new(stream.take(MAX_IPC_LINE_BYTES + 1));
        let bytes_read = reader
            .read_line(&mut line)
            .map_err(|e| format!("niri read failed: {e}"))?;
        if bytes_read == 0 || line.is_empty() {
            return Err("niri IPC returned empty reply".to_string());
        }
        if (bytes_read as u64) > MAX_IPC_LINE_BYTES || (line.len() as u64) > MAX_IPC_LINE_BYTES {
            return Err(format!(
                "niri IPC reply exceeded maximum allowed size ({MAX_IPC_LINE_BYTES} bytes)"
            ));
        }
        if !line.ends_with('\n') {
            return Err("niri IPC reply was truncated or missing trailing newline".to_string());
        }
        Ok(line)
    }

    fn request_line(socket_path: &Path, request: &[u8]) -> Result<Zeroizing<String>, String> {
        validate_socket_path(socket_path)?;
        let mut stream =
            UnixStream::connect(socket_path).map_err(|e| format!("niri connect failed: {e}"))?;
        let _ = stream.set_read_timeout(Some(IPC_TIMEOUT));
        let _ = stream.set_write_timeout(Some(IPC_TIMEOUT));
        stream
            .write_all(request)
            .map_err(|e| format!("niri write failed: {e}"))?;
        let _ = stream.flush();

        read_bounded_line(stream)
    }

    pub(super) fn query_visible_windows(
        socket_path: &Path,
        monitor_origin: (i32, i32),
    ) -> Result<Vec<VisibleWindow>, String> {
        let ws_line = request_line(socket_path, b"\"Workspaces\"\n")?;
        let win_line = request_line(socket_path, b"\"Windows\"\n")?;
        let out_line = request_line(socket_path, b"\"Outputs\"\n").ok();
        parse_niri_visible_windows(
            ws_line.as_str(),
            win_line.as_str(),
            out_line.as_deref().map(String::as_str),
            monitor_origin,
        )
    }

    pub(super) fn parse_niri_visible_windows(
        workspaces_json: &str,
        windows_json: &str,
        outputs_json: Option<&str>,
        monitor_origin: (i32, i32),
    ) -> Result<Vec<VisibleWindow>, String> {
        let ws_reply: Reply<WorkspacesPayload> = serde_json::from_str(workspaces_json)
            .map_err(|e| format!("failed to parse niri Workspaces JSON: {e}"))?;
        let workspaces = ws_reply
            .ok
            .ok_or_else(|| "niri Workspaces reply was not Ok".to_string())?
            .workspaces;

        let win_reply: Reply<WindowsPayload> = serde_json::from_str(windows_json)
            .map_err(|e| format!("failed to parse niri Windows JSON: {e}"))?;
        let windows = win_reply
            .ok
            .ok_or_else(|| "niri Windows reply was not Ok".to_string())?
            .windows;

        let outputs: HashMap<String, NiriLogicalOutput> = outputs_json
            .and_then(|s| serde_json::from_str::<Reply<OutputsPayload>>(s).ok())
            .and_then(|r| r.ok)
            .map(|p| {
                p.outputs
                    .into_iter()
                    .filter_map(|(name, out)| out.logical.map(|logical| (name, logical)))
                    .collect()
            })
            .unwrap_or_default();

        // If `monitor_origin` matches a specific niri output, prefer filtering to its active
        // workspace; otherwise include active workspaces across all outputs.
        let matched_output: Option<String> = outputs.iter().find_map(|(name, logical)| {
            if (logical.x, logical.y) == monitor_origin {
                Some(name.clone())
            } else {
                None
            }
        });

        let active_workspaces: HashMap<u64, Option<String>> = workspaces
            .into_iter()
            .filter(|ws| {
                ws.is_active
                    && match (&matched_output, &ws.output) {
                        (Some(target), Some(ws_out)) => target == ws_out,
                        _ => true,
                    }
            })
            .map(|ws| (ws.id, ws.output))
            .collect();

        let (ox, oy) = monitor_origin;
        let mut visible = Vec::with_capacity(windows.len());

        for win in windows {
            let output_name = match win.workspace_id {
                Some(ws_id) => match active_workspaces.get(&ws_id) {
                    Some(out) => out.as_deref(),
                    None => continue,
                },
                None if win.is_focused => None,
                None => continue,
            };

            let title = win.title.unwrap_or_default();
            let app_name = win.app_id.unwrap_or_default();
            if title.is_empty() && app_name.is_empty() {
                continue;
            }

            let (out_x, out_y, scale) = output_name
                .and_then(|name| outputs.get(name))
                .map(|l| {
                    let s = if l.scale.is_finite() && l.scale > 0.0 {
                        l.scale
                    } else {
                        1.0
                    };
                    (l.x, l.y, s)
                })
                .unwrap_or((ox, oy, 1.0));

            let rect = compute_niri_rect(win.layout.as_ref(), out_x - ox, out_y - oy, scale);

            visible.push(VisibleWindow {
                title,
                app_name,
                rect,
                is_focused: win.is_focused,
            });
        }

        Ok(visible)
    }

    fn compute_niri_rect(
        layout: Option<&NiriWindowLayout>,
        origin_dx: i32,
        origin_dy: i32,
        scale: f64,
    ) -> Rect {
        let Some(layout) = layout else {
            return Rect::new(0, 0, 0, 0);
        };
        let Some([tx, ty]) = layout.tile_pos_in_workspace_view else {
            // Geometry unavailable or scrolled off-view on the active workspace:
            // emit 0x0 sentinel rect so SensitiveAppMatcher fails closed!
            return Rect::new(0, 0, 0, 0);
        };
        if !tx.is_finite() || !ty.is_finite() {
            return Rect::new(0, 0, 0, 0);
        }

        let [off_x, off_y] = layout.window_offset_in_tile.unwrap_or([0.0, 0.0]);
        let (w, h) = match layout.window_size {
            Some([ww, hh]) if ww > 0 && hh > 0 => (f64::from(ww), f64::from(hh)),
            _ => match layout.tile_size {
                Some([tw, th]) if tw.is_finite() && th.is_finite() && tw > 0.0 && th > 0.0 => {
                    (tw, th)
                }
                _ => return Rect::new(0, 0, 0, 0),
            },
        };

        let rx = ((f64::from(origin_dx) + tx + off_x) * scale).round() as i32;
        let ry = ((f64::from(origin_dy) + ty + off_y) * scale).round() as i32;
        let rw = (w * scale).round().max(1.0) as u32;
        let rh = (h * scale).round().max(1.0) as u32;
        Rect::new(rx, ry, rw, rh)
    }

    #[cfg(test)]
    #[allow(clippy::unwrap_used)]
    mod tests {
        use super::*;

        #[test]
        fn parses_niri_windows_filters_active_workspace_and_handles_null_geometry() {
            let ws_json = r#"{"Ok":{"Workspaces":[
                {"id":2,"idx":2,"name":null,"output":"HDMI-A-6","is_urgent":false,"is_active":false,"is_focused":false,"active_window_id":null},
                {"id":1,"idx":1,"name":null,"output":"HDMI-A-6","is_urgent":false,"is_active":true,"is_focused":true,"active_window_id":2}
            ]}}"#;
            let win_json = r#"{"Ok":{"Windows":[
                {"id":2,"title":"Bitwarden","app_id":"bitwarden","workspace_id":1,"is_focused":true,"layout":{"tile_pos_in_workspace_view":null,"window_offset_in_tile":[0.0,0.0],"window_size":[1880,1006],"tile_size":[1880.0,1006.0]}},
                {"id":3,"title":"Floating Terminal","app_id":"alacritty","workspace_id":1,"is_focused":false,"layout":{"tile_pos_in_workspace_view":[100.0,50.0],"window_offset_in_tile":[5.0,10.0],"window_size":[800,600],"tile_size":[800.0,600.0]}},
                {"id":9,"title":"Hidden on WS 2","app_id":"1password","workspace_id":2,"is_focused":false,"layout":{"tile_pos_in_workspace_view":[0.0,0.0],"window_size":[500,500]}}
            ]}}"#;
            let out_json = r#"{"Ok":{"Outputs":{"HDMI-A-6":{"name":"HDMI-A-6","logical":{"x":0,"y":0,"width":1920,"height":1080,"scale":1.5}}}}}"#;

            let wins =
                parse_niri_visible_windows(ws_json, win_json, Some(out_json), (0, 0)).unwrap();
            assert_eq!(
                wins.len(),
                2,
                "inactive workspace 2 window must be filtered"
            );

            // Window 2 has null tile_pos_in_workspace_view -> fail-closed 0x0 sentinel rect.
            assert_eq!(wins[0].app_name, "bitwarden");
            assert_eq!(wins[0].rect, Rect::new(0, 0, 0, 0));
            assert!(wins[0].is_focused);

            // Window 3 has explicit geometry scaled by 1.5x.
            assert_eq!(wins[1].app_name, "alacritty");
            assert_eq!(wins[1].rect, Rect::new(158, 90, 1200, 900));
        }

        #[test]
        fn read_bounded_line_rejects_oversized_and_unterminated_replies() {
            // Valid newline-terminated JSON line succeeds and is wrapped in Zeroizing<String>.
            let ok = read_bounded_line(b"{\"Ok\":\"ok\"}\n".as_slice()).unwrap();
            assert_eq!(ok.as_str(), "{\"Ok\":\"ok\"}\n");

            // Missing trailing newline must be rejected.
            let no_nl = read_bounded_line(b"{\"Ok\":\"truncated\"}".as_slice());
            assert!(no_nl.is_err());

            // Oversized reply (> MAX_IPC_LINE_BYTES) must be rejected without reading unbounded data.
            let oversized = vec![b'a'; (MAX_IPC_LINE_BYTES as usize) + 16];
            let err = read_bounded_line(oversized.as_slice()).unwrap_err();
            assert!(
                err.contains("exceeded maximum allowed size"),
                "unexpected error message: {err}"
            );

            // Exactly MAX_IPC_LINE_BYTES ending with '\n' is allowed.
            let mut max_ok = vec![b'a'; (MAX_IPC_LINE_BYTES as usize) - 1];
            max_ok.push(b'\n');
            let line = read_bounded_line(max_ok.as_slice()).unwrap();
            assert_eq!(line.len(), MAX_IPC_LINE_BYTES as usize);
        }

        #[test]
        fn validate_socket_path_rejects_regular_files() {
            let err = validate_socket_path(Path::new("/etc/passwd")).unwrap_err();
            assert!(
                err.contains("not a Unix domain socket"),
                "unexpected error: {err}"
            );
        }
    }
}
