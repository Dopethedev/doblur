//! `doblur-platform` — Cross-platform screen capture (`xcap`), window inspection,
//! virtual camera output (`virtualcam`), and local redacted frame stream hooks.

pub mod capture;
pub mod diagnostics;
pub mod error;
pub mod sink;
pub mod traits;
pub mod vcam;
#[cfg(target_os = "linux")]
mod wayland_capture;
pub mod windows;

pub use capture::{list_monitors, XcapCapturer};
pub use diagnostics::{run_platform_diagnostics, PlatformDiagnostics};
pub use error::PlatformError;
pub use sink::{CallbackOutputSink, LocalFrameStreamHook, MultiOutputSink, RedactedFramePacket};
pub use traits::{MonitorInfo, ScreenCapturer, VideoOutputSink, WindowInspector};
pub use vcam::{virtual_cam_setup_hint, VirtualCamSink};
pub use windows::XcapWindowInspector;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::{Arc, Mutex};

    use doblur_core::{Frame, OutputFrame, RedactionMetadata};

    use super::*;

    #[test]
    fn multi_output_sink_fans_out_redacted_frames() {
        let received_a = Arc::new(Mutex::new(Vec::<u64>::new()));
        let received_b = Arc::new(Mutex::new(Vec::<u64>::new()));

        let a_clone = Arc::clone(&received_a);
        let b_clone = Arc::clone(&received_b);

        let mut multi = MultiOutputSink::new();
        multi.add_sink(Box::new(CallbackOutputSink::new("preview", move |pkt| {
            a_clone.lock().unwrap().push(pkt.metadata.frame_id);
        })));
        multi.add_sink(Box::new(CallbackOutputSink::new(
            "ai-agent-hook",
            move |pkt| {
                b_clone.lock().unwrap().push(pkt.metadata.frame_id);
            },
        )));
        assert_eq!(multi.len(), 2);

        let output = OutputFrame {
            frame: Frame::new_blank(64, 64, 99).unwrap(),
            metadata: RedactionMetadata {
                frame_id: 99,
                ..RedactionMetadata::default()
            },
            boxes: Vec::new(),
        };
        multi.send_frame(&output).unwrap();

        assert_eq!(*received_a.lock().unwrap(), vec![99]);
        assert_eq!(*received_b.lock().unwrap(), vec![99]);
    }

    #[test]
    fn setup_hint_is_non_empty() {
        assert!(!virtual_cam_setup_hint().is_empty());
    }
}
