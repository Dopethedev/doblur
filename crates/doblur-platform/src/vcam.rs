use doblur_core::OutputFrame;
#[cfg(all(feature = "virtualcam", not(target_os = "linux")))]
use zeroize::Zeroize;

use crate::error::PlatformError;
use crate::traits::VideoOutputSink;

/// Returns an actionable, OS-specific one-line command to enable virtual camera output.
pub const fn virtual_cam_setup_hint() -> &'static str {
    #[cfg(target_os = "linux")]
    {
        "Linux: install v4l2loopback-dkms and run:\n  sudo modprobe v4l2loopback devices=1 video_nr=10 card_label=\"doblur Virtual Camera\" exclusive_caps=1"
    }
    #[cfg(target_os = "macos")]
    {
        "macOS: install OBS Studio (for OBS Virtual Camera) or grant Camera Extension access in System Settings -> Privacy & Security"
    }
    #[cfg(target_os = "windows")]
    {
        "Windows: install OBS Studio (Virtual Camera) or ensure Windows 11 Media Foundation virtual camera runtime is enabled"
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        "Install a supported virtual camera driver for your OS"
    }
}

/// Converts a pair of RGBA8 pixels (8 bytes) into a packed BT.601 limited-range YUYV 4:2:2
/// macropixel (`[Y0, U, Y1, V]`, 4 bytes).
#[cfg(any(test, all(feature = "virtualcam", target_os = "linux")))]
#[inline(always)]
fn rgba_pair_to_yuyv(src: &[u8; 8], dst: &mut [u8; 4]) {
    let r0 = i32::from(src[0]);
    let g0 = i32::from(src[1]);
    let b0 = i32::from(src[2]);
    let r1 = i32::from(src[4]);
    let g1 = i32::from(src[5]);
    let b1 = i32::from(src[6]);

    let y0 = ((66 * r0 + 129 * g0 + 25 * b0 + 128) >> 8) + 16;
    let y1 = ((66 * r1 + 129 * g1 + 25 * b1 + 128) >> 8) + 16;

    // Average chroma across the two horizontally adjacent pixels (4:2:2 subsampling)
    // without intermediate rounding loss.
    let r_sum = r0 + r1;
    let g_sum = g0 + g1;
    let b_sum = b0 + b1;
    let u = ((-38 * r_sum - 74 * g_sum + 112 * b_sum + 256) >> 9) + 128;
    let v = ((112 * r_sum - 94 * g_sum - 18 * b_sum + 256) >> 9) + 128;

    dst[0] = y0.clamp(0, 255) as u8;
    dst[1] = u.clamp(0, 255) as u8;
    dst[2] = y1.clamp(0, 255) as u8;
    dst[3] = v.clamp(0, 255) as u8;
}

/// Converts RGBA8 pixels (`src_w` × `src_h`) into packed BT.601 YUYV 4:2:2 (`dst_w` × `dst_h`).
///
/// Odd `dst_w` or `src_w` values are clamped down to an even width (`& !1`) because YUYV packs
/// two horizontal pixels per 4-byte macropixel (`[Y0, U, Y1, V]`). Any destination pixels outside
/// the clamped source region are filled with BT.601 black (`[16, 128, 16, 128]`).
#[cfg(any(test, all(feature = "virtualcam", target_os = "linux")))]
pub(crate) fn rgba_to_yuyv(
    rgba: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    yuyv_out: &mut [u8],
) {
    const BLACK_YUYV_PAIR: [u8; 4] = [16, 128, 16, 128];

    let even_dst_w = dst_w & !1;
    if even_dst_w == 0 || dst_h == 0 {
        return;
    }

    let Some(dst_row_bytes) = even_dst_w.checked_mul(2) else {
        return;
    };
    let effective_dst_h = dst_h.min(yuyv_out.len() / dst_row_bytes);
    if effective_dst_h == 0 {
        return;
    }

    let src_row_bytes = src_w.saturating_mul(4);
    let copy_w = src_w.min(even_dst_w) & !1;
    let copy_h = rgba
        .len()
        .checked_div(src_row_bytes)
        .map_or(0, |rows| src_h.min(effective_dst_h).min(rows));

    // Contiguous fast path: exact even width and matching row count.
    if src_w == even_dst_w && copy_w == even_dst_w && copy_h == effective_dst_h {
        let src_bytes = copy_h.saturating_mul(src_row_bytes);
        let dst_bytes = copy_h.saturating_mul(dst_row_bytes);
        let (src_pairs, _) = rgba[..src_bytes].as_chunks::<8>();
        let (dst_pairs, _) = yuyv_out[..dst_bytes].as_chunks_mut::<4>();
        for (dst, src) in dst_pairs.iter_mut().zip(src_pairs) {
            rgba_pair_to_yuyv(src, dst);
        }
        return;
    }

    let copy_src_bytes = copy_w.saturating_mul(4);
    let copy_dst_bytes = copy_w.saturating_mul(2);

    for y in 0..copy_h {
        let src_start = y * src_row_bytes;
        let dst_start = y * dst_row_bytes;
        let src_row = &rgba[src_start..src_start + copy_src_bytes];
        let dst_row = &mut yuyv_out[dst_start..dst_start + dst_row_bytes];

        let (src_pairs, _) = src_row.as_chunks::<8>();
        let (dst_pairs, _) = dst_row[..copy_dst_bytes].as_chunks_mut::<4>();
        for (dst, src) in dst_pairs.iter_mut().zip(src_pairs) {
            rgba_pair_to_yuyv(src, dst);
        }

        if copy_dst_bytes < dst_row_bytes {
            let (pad_pairs, _) = dst_row[copy_dst_bytes..].as_chunks_mut::<4>();
            for pair in pad_pairs {
                *pair = BLACK_YUYV_PAIR;
            }
        }
    }

    for y in copy_h..effective_dst_h {
        let dst_start = y * dst_row_bytes;
        let dst_row = &mut yuyv_out[dst_start..dst_start + dst_row_bytes];
        let (pad_pairs, _) = dst_row.as_chunks_mut::<4>();
        for pair in pad_pairs {
            *pair = BLACK_YUYV_PAIR;
        }
    }
}

#[cfg(all(feature = "virtualcam", target_os = "linux"))]
mod linux_v4l2 {
    use std::ffi::c_void;
    use std::fs::{self, File};
    use std::hash::{Hash, Hasher};
    use std::io::{self, Write};
    use std::os::unix::fs::FileTypeExt;
    use std::path::Path;

    use doblur_core::OutputFrame;
    use rustix::fs::{Mode, OFlags};
    use tracing::info;
    use zeroize::Zeroize;

    use super::{rgba_to_yuyv, virtual_cam_setup_hint};
    use crate::error::PlatformError;

    // ── Linux V4L2 UAPI constants (`linux/videodev2.h`) ──
    const V4L2_BUF_TYPE_VIDEO_OUTPUT: u32 = 2;
    const V4L2_PIX_FMT_YUYV: u32 = u32::from_le_bytes(*b"YUYV");
    const V4L2_FIELD_NONE: u32 = 1;
    const V4L2_COLORSPACE_SRGB: u32 = 8;
    const V4L2_CAP_VIDEO_OUTPUT: u32 = 0x0000_0002;
    const V4L2_CAP_DEVICE_CAPS: u32 = 0x8000_0000;

    // ── Linux V4L2 UAPI struct layouts (`linux/videodev2.h`) ──
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    pub(super) struct V4l2Capability {
        pub(super) driver: [u8; 16],
        pub(super) card: [u8; 32],
        pub(super) bus_info: [u8; 32],
        pub(super) version: u32,
        pub(super) capabilities: u32,
        pub(super) device_caps: u32,
        pub(super) reserved: [u32; 3],
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    pub(super) struct V4l2PixFormat {
        pub(super) width: u32,
        pub(super) height: u32,
        pub(super) pixelformat: u32,
        pub(super) field: u32,
        pub(super) bytesperline: u32,
        pub(super) sizeimage: u32,
        pub(super) colorspace: u32,
        pub(super) priv_: u32,
        pub(super) flags: u32,
        pub(super) ycbcr_enc: u32,
        pub(super) quantization: u32,
        pub(super) xfer_func: u32,
    }

    #[repr(C)]
    pub(super) union V4l2FormatUnion {
        pub(super) pix: V4l2PixFormat,
        pub(super) raw_data: [u8; 200],
        _align: *mut c_void,
    }

    #[repr(C)]
    pub(super) struct V4l2Format {
        pub(super) typ: u32,
        pub(super) fmt: V4l2FormatUnion,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct V4l2Fract {
        numerator: u32,
        denominator: u32,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct V4l2Outputparm {
        capability: u32,
        outputmode: u32,
        timeperframe: V4l2Fract,
        extendedmode: u32,
        writebuffers: u32,
        reserved: [u32; 4],
    }

    #[repr(C)]
    union V4l2StreamparmUnion {
        output: V4l2Outputparm,
        raw_data: [u8; 200],
    }

    #[repr(C)]
    pub(super) struct V4l2Streamparm {
        typ: u32,
        parm: V4l2StreamparmUnion,
    }

    const _: () = assert!(std::mem::size_of::<V4l2Capability>() == 104);
    const _: () = assert!(std::mem::size_of::<V4l2PixFormat>() == 48);
    const _: () = assert!(std::mem::size_of::<V4l2Streamparm>() == 204);
    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::size_of::<V4l2Format>() == 208);
    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::align_of::<V4l2Format>() == 8);
    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::offset_of!(V4l2Format, fmt) == 8);

    pub(super) const VIDIOC_QUERYCAP: rustix::ioctl::Opcode =
        rustix::ioctl::opcode::read::<V4l2Capability>(b'V', 0);
    pub(super) const VIDIOC_S_FMT: rustix::ioctl::Opcode =
        rustix::ioctl::opcode::read_write::<V4l2Format>(b'V', 5);
    pub(super) const VIDIOC_S_PARM: rustix::ioctl::Opcode =
        rustix::ioctl::opcode::read_write::<V4l2Streamparm>(b'V', 22);

    #[allow(unsafe_code)]
    fn v4l2_querycap(file: &File) -> io::Result<V4l2Capability> {
        // SAFETY: `VIDIOC_QUERYCAP` is `_IOR('V', 0, struct v4l2_capability)` and
        // `V4l2Capability` is a 104-byte POD struct matching `linux/videodev2.h`.
        unsafe {
            let getter = rustix::ioctl::Getter::<VIDIOC_QUERYCAP, V4l2Capability>::new();
            rustix::ioctl::ioctl(file, getter).map_err(io::Error::from)
        }
    }

    #[allow(unsafe_code)]
    fn v4l2_set_format(file: &File, pix: V4l2PixFormat) -> io::Result<V4l2PixFormat> {
        let mut fmt = V4l2Format {
            typ: V4L2_BUF_TYPE_VIDEO_OUTPUT,
            fmt: V4l2FormatUnion {
                raw_data: [0u8; 200],
            },
        };
        fmt.fmt.pix = pix;
        // SAFETY: `VIDIOC_S_FMT` is `_IOWR('V', 5, struct v4l2_format)` and `V4l2Format`
        // matches `linux/videodev2.h`. On success for `V4L2_BUF_TYPE_VIDEO_OUTPUT`,
        // `fmt.fmt.pix` contains the negotiated `v4l2_pix_format`.
        unsafe {
            let updater = rustix::ioctl::Updater::<VIDIOC_S_FMT, V4l2Format>::new(&mut fmt);
            rustix::ioctl::ioctl(file, updater).map_err(io::Error::from)?;
            Ok(fmt.fmt.pix)
        }
    }

    #[allow(unsafe_code)]
    fn v4l2_set_fps(file: &File, fps: u32) -> io::Result<()> {
        let mut parm = V4l2Streamparm {
            typ: V4L2_BUF_TYPE_VIDEO_OUTPUT,
            parm: V4l2StreamparmUnion {
                raw_data: [0u8; 200],
            },
        };
        parm.parm.output = V4l2Outputparm {
            timeperframe: V4l2Fract {
                numerator: 1,
                denominator: fps.max(1),
            },
            ..Default::default()
        };
        // SAFETY: `VIDIOC_S_PARM` is `_IOWR('V', 22, struct v4l2_streamparm)` and
        // `V4l2Streamparm` is a 204-byte POD struct matching `linux/videodev2.h`.
        unsafe {
            let updater = rustix::ioctl::Updater::<VIDIOC_S_PARM, V4l2Streamparm>::new(&mut parm);
            rustix::ioctl::ioctl(file, updater).map_err(io::Error::from)
        }
    }

    fn c_bytes_to_string(bytes: &[u8]) -> String {
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        String::from_utf8_lossy(&bytes[..end]).trim().to_string()
    }

    fn effective_caps(cap: &V4l2Capability) -> u32 {
        if cap.capabilities & V4L2_CAP_DEVICE_CAPS != 0 {
            cap.device_caps
        } else {
            cap.capabilities
        }
    }

    fn is_v4l2_loopback_driver(cap: &V4l2Capability) -> bool {
        let driver = c_bytes_to_string(&cap.driver);
        driver == "v4l2 loopback"
            || driver.contains("v4l2 loopback")
            || driver.contains("v4l2loopback")
    }

    fn fourcc_to_string(fourcc: u32) -> String {
        let bytes = fourcc.to_le_bytes();
        if bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
            String::from_utf8_lossy(&bytes).into_owned()
        } else {
            format!("0x{fourcc:08x}")
        }
    }

    /// Opens a direct `/dev/video*` character device with `O_RDWR | O_NOFOLLOW | O_CLOEXEC`
    /// (plus `O_NONBLOCK` when probing), rejecting symlinks, regular files, directories, and FIFOs.
    pub(super) fn open_v4l2_char_device(path: &str, nonblock: bool) -> io::Result<File> {
        let meta = fs::symlink_metadata(path)?;
        let ft = meta.file_type();
        if ft.is_symlink() || !ft.is_char_device() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("`{path}` is not a direct V4L2 character device"),
            ));
        }
        let mut flags = OFlags::RDWR | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        if nonblock {
            flags |= OFlags::NONBLOCK;
        }
        let fd = rustix::fs::open(path, flags, Mode::empty()).map_err(io::Error::from)?;
        let file = File::from(fd);
        if !file.metadata()?.file_type().is_char_device() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("opened descriptor for `{path}` is not a character device"),
            ));
        }
        Ok(file)
    }

    /// Discovers writable `v4l2loopback` output devices under `/dev/video*` sorted by device index.
    pub(crate) fn discover_v4l2_loopback_devices() -> Vec<(String, String)> {
        let Ok(entries) = fs::read_dir("/dev") else {
            return Vec::new();
        };

        let mut candidates: Vec<(u32, String)> = entries
            .flatten()
            .filter_map(|entry| {
                let name = entry.file_name();
                let name_str = name.to_str()?;
                let num = name_str.strip_prefix("video")?.parse::<u32>().ok()?;
                Some((num, format!("/dev/{name_str}")))
            })
            .collect();
        candidates.sort_by_key(|(num, _)| *num);

        let mut found = Vec::new();
        for (_, path) in candidates {
            let Ok(file) = open_v4l2_char_device(&path, true) else {
                continue;
            };
            let Ok(cap) = v4l2_querycap(&file) else {
                continue;
            };
            if is_v4l2_loopback_driver(&cap) && (effective_caps(&cap) & V4L2_CAP_VIDEO_OUTPUT != 0)
            {
                let card = c_bytes_to_string(&cap.card);
                found.push((path, card));
            }
        }
        found
    }

    /// Validates an explicit V4L2 device specifier, permitting only numeric shorthand (`"10"`)
    /// or canonical `/dev/video<digits>` paths.
    pub(super) fn validate_device_path(dev: &str) -> Result<String, PlatformError> {
        let trimmed = dev.trim();
        if !trimmed.is_empty()
            && trimmed.bytes().all(|b| b.is_ascii_digit())
            && trimmed.parse::<u32>().is_ok()
        {
            return Ok(format!("/dev/video{trimmed}"));
        }
        if let Some(suffix) = trimmed.strip_prefix("/dev/video") {
            if !suffix.is_empty()
                && suffix.bytes().all(|b| b.is_ascii_digit())
                && suffix.parse::<u32>().is_ok()
            {
                return Ok(trimmed.to_string());
            }
        }
        Err(PlatformError::VirtualCamUnavailable {
            message: format!(
                "invalid V4L2 device `{trimmed}`: only numeric index (e.g. `10`) or canonical `/dev/video<N>` paths are allowed"
            ),
            setup_hint: virtual_cam_setup_hint(),
        })
    }

    pub(super) fn resolve_device_path(device: Option<&str>) -> Result<String, PlatformError> {
        if let Some(dev) = device {
            if !dev.trim().is_empty() {
                return validate_device_path(dev);
            }
        }

        if let Some((path, _)) = discover_v4l2_loopback_devices().into_iter().next() {
            return Ok(path);
        }

        Ok("/dev/video10".to_string())
    }

    struct Fnv1aHasher(u64);

    impl Fnv1aHasher {
        const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
        const PRIME: u64 = 0x0100_0000_01b3;

        fn new() -> Self {
            Self(Self::OFFSET_BASIS)
        }
    }

    impl Hasher for Fnv1aHasher {
        fn finish(&self) -> u64 {
            self.0
        }

        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 ^= u64::from(b);
                self.0 = self.0.wrapping_mul(Self::PRIME);
            }
        }
    }

    /// Fast FNV-1a fingerprint over redaction boxes and security state flags.
    fn boxes_fingerprint(output: &OutputFrame) -> u64 {
        let mut h = Fnv1aHasher::new();
        output.metadata.redaction_count.hash(&mut h);
        output.metadata.fail_closed.hash(&mut h);
        output.metadata.panic_active.hash(&mut h);
        output.boxes.len().hash(&mut h);
        for bx in &output.boxes {
            bx.rect.hash(&mut h);
            bx.category.hash(&mut h);
        }
        h.finish()
    }

    /// Native Linux V4L2 `YUYV` (4:2:2) virtual camera writer for `v4l2loopback`.
    ///
    /// Uses `VIDIOC_S_FMT(V4L2_BUF_TYPE_VIDEO_OUTPUT, V4L2_PIX_FMT_YUYV)` followed by safe
    /// `std::io::Write::write_all` writes for maximum compatibility across Chrome/WebRTC,
    /// Discord, Google Meet, Zoom, OBS Studio, `ffmpeg`, and `v4l2-ctl`.
    pub(super) struct LinuxV4l2YuyvSink {
        file: File,
        device_name: String,
        width: u32,
        height: u32,
        yuyv_scratch: Vec<u8>,
        last_render_epoch: Option<(u64, u32, u32)>,
        last_frame_sig: Option<(u32, u32, u64, bool, bool)>,
        #[cfg(test)]
        encode_count: u64,
    }

    impl std::fmt::Debug for LinuxV4l2YuyvSink {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("LinuxV4l2YuyvSink")
                .field("device_name", &self.device_name)
                .field("width", &self.width)
                .field("height", &self.height)
                .field("yuyv_bytes", &self.yuyv_scratch.len())
                .finish()
        }
    }

    impl LinuxV4l2YuyvSink {
        pub(super) fn open(
            width: u32,
            height: u32,
            fps: f64,
            device: Option<&str>,
        ) -> Result<Self, PlatformError> {
            let even_w = width & !1;
            if even_w < 2 || height == 0 {
                return Err(PlatformError::VirtualCamUnavailable {
                    message: format!(
                        "invalid virtual camera dimensions {width}x{height} (YUYV requires width >= 2 and height >= 1)"
                    ),
                    setup_hint: virtual_cam_setup_hint(),
                });
            }

            let path = resolve_device_path(device)?;
            let file = open_v4l2_char_device(&path, false).map_err(|err| {
                PlatformError::VirtualCamUnavailable {
                    message: format!("failed to open V4L2 device `{path}`: {err}"),
                    setup_hint: virtual_cam_setup_hint(),
                }
            })?;

            let cap = v4l2_querycap(&file).map_err(|err| PlatformError::VirtualCamUnavailable {
                message: format!("VIDIOC_QUERYCAP failed on `{path}`: {err}"),
                setup_hint: virtual_cam_setup_hint(),
            })?;
            if !is_v4l2_loopback_driver(&cap) {
                return Err(PlatformError::VirtualCamUnavailable {
                    message: format!(
                        "refusing to write to non-loopback V4L2 device `{path}` (driver `{}`): only `v4l2loopback` virtual camera devices are permitted",
                        c_bytes_to_string(&cap.driver)
                    ),
                    setup_hint: virtual_cam_setup_hint(),
                });
            }
            if effective_caps(&cap) & V4L2_CAP_VIDEO_OUTPUT == 0 {
                return Err(PlatformError::VirtualCamUnavailable {
                    message: format!(
                        "V4L2 device `{path}` (driver `{}`) does not advertise VIDEO_OUTPUT capability (is another producer already using it?)",
                        c_bytes_to_string(&cap.driver)
                    ),
                    setup_hint: virtual_cam_setup_hint(),
                });
            }

            let bytesperline =
                even_w
                    .checked_mul(2)
                    .ok_or_else(|| PlatformError::VirtualCamUnavailable {
                        message: format!("virtual camera stride overflow for width {even_w}"),
                        setup_hint: virtual_cam_setup_hint(),
                    })?;
            let sizeimage = bytesperline.checked_mul(height).ok_or_else(|| {
                PlatformError::VirtualCamUnavailable {
                    message: format!(
                        "virtual camera frame size overflow for {even_w}x{height} YUYV"
                    ),
                    setup_hint: virtual_cam_setup_hint(),
                }
            })?;

            let requested = V4l2PixFormat {
                width: even_w,
                height,
                pixelformat: V4L2_PIX_FMT_YUYV,
                field: V4L2_FIELD_NONE,
                bytesperline,
                sizeimage,
                colorspace: V4L2_COLORSPACE_SRGB,
                ..Default::default()
            };

            let negotiated = v4l2_set_format(&file, requested).map_err(|err| {
                PlatformError::VirtualCamUnavailable {
                    message: format!(
                        "VIDIOC_S_FMT(YUYV {even_w}x{height}) failed on `{path}`: {err}"
                    ),
                    setup_hint: virtual_cam_setup_hint(),
                }
            })?;

            if negotiated.pixelformat != V4L2_PIX_FMT_YUYV {
                return Err(PlatformError::VirtualCamUnavailable {
                    message: format!(
                        "V4L2 device `{path}` negotiated pixel format `{}` instead of `YUYV`",
                        fourcc_to_string(negotiated.pixelformat)
                    ),
                    setup_hint: virtual_cam_setup_hint(),
                });
            }

            if negotiated.width < 2 || negotiated.width % 2 != 0 || negotiated.height == 0 {
                return Err(PlatformError::VirtualCamUnavailable {
                    message: format!(
                        "V4L2 device `{path}` negotiated invalid YUYV dimensions {}x{}",
                        negotiated.width, negotiated.height
                    ),
                    setup_hint: virtual_cam_setup_hint(),
                });
            }

            let negotiated_stride = negotiated.width.saturating_mul(2);
            if negotiated.bytesperline != 0 && negotiated.bytesperline != negotiated_stride {
                return Err(PlatformError::VirtualCamUnavailable {
                    message: format!(
                        "V4L2 device `{path}` negotiated unsupported padded YUYV stride {} (expected {negotiated_stride})",
                        negotiated.bytesperline
                    ),
                    setup_hint: virtual_cam_setup_hint(),
                });
            }

            // Best-effort framerate hint for consumers / v4l2loopback sustain_framerate.
            let fps_u32 = fps.round().clamp(1.0, u32::MAX as f64) as u32;
            let _ = v4l2_set_fps(&file, fps_u32);

            let frame_bytes = (negotiated.width as usize)
                .checked_mul(negotiated.height as usize)
                .and_then(|px| px.checked_mul(2))
                .ok_or_else(|| PlatformError::VirtualCamUnavailable {
                    message: format!(
                        "YUYV scratch buffer size overflow for {}x{}",
                        negotiated.width, negotiated.height
                    ),
                    setup_hint: virtual_cam_setup_hint(),
                })?;

            let card = c_bytes_to_string(&cap.card);
            let device_name = if card.is_empty() {
                format!("v4l2-yuyv ({path})")
            } else {
                format!("v4l2-yuyv ({path}: {card})")
            };

            info!(
                device = %path,
                card = %card,
                width = negotiated.width,
                height = negotiated.height,
                fps = fps_u32,
                frame_bytes,
                "Opened native Linux V4L2 YUYV virtual camera"
            );

            Ok(Self {
                file,
                device_name,
                width: negotiated.width,
                height: negotiated.height,
                yuyv_scratch: vec![0u8; frame_bytes],
                last_render_epoch: None,
                last_frame_sig: None,
                #[cfg(test)]
                encode_count: 0,
            })
        }

        pub(super) fn send_frame(&mut self, output: &OutputFrame) -> Result<(), PlatformError> {
            let src_w_u32 = output.frame.width();
            let src_h_u32 = output.frame.height();
            let src_w = src_w_u32 as usize;
            let src_h = src_h_u32 as usize;
            let expected_rgba = src_w.saturating_mul(src_h).saturating_mul(4);
            let raw = output.frame.as_slice();
            if raw.len() < expected_rgba {
                return Err(PlatformError::OutputSinkFailed {
                    sink: self.device_name.clone(),
                    message: format!(
                        "frame buffer too small for {src_w}x{src_h} RGBA: expected {expected_rgba} bytes, got {}",
                        raw.len()
                    ),
                });
            }

            let dst_w = self.width as usize;
            let dst_h = self.height as usize;
            let needed = dst_w.saturating_mul(dst_h).saturating_mul(2);

            let (can_reuse_cached, fallback_sig) = if output.metadata.render_epoch != 0 {
                let hit = self.last_render_epoch
                    == Some((output.metadata.render_epoch, src_w_u32, src_h_u32))
                    && self.yuyv_scratch.len() == needed;
                (hit, None)
            } else {
                let sig = (
                    src_w_u32,
                    src_h_u32,
                    boxes_fingerprint(output),
                    output.metadata.panic_active,
                    output.metadata.fail_closed,
                );
                let hit = output.metadata.dirty_tiles == 0
                    && self.last_render_epoch.is_none()
                    && self.last_frame_sig == Some(sig)
                    && self.yuyv_scratch.len() == needed;
                (hit, Some(sig))
            };

            if !can_reuse_cached {
                if self.yuyv_scratch.len() != needed {
                    self.yuyv_scratch.as_mut_slice().zeroize();
                    self.yuyv_scratch.resize(needed, 0);
                }

                rgba_to_yuyv(
                    &raw[..expected_rgba],
                    src_w,
                    src_h,
                    dst_w,
                    dst_h,
                    &mut self.yuyv_scratch,
                );
                if output.metadata.render_epoch != 0 {
                    self.last_render_epoch =
                        Some((output.metadata.render_epoch, src_w_u32, src_h_u32));
                    self.last_frame_sig = None;
                } else {
                    self.last_render_epoch = None;
                    self.last_frame_sig = fallback_sig;
                }
                #[cfg(test)]
                {
                    self.encode_count += 1;
                }
            }

            self.file
                .write_all(&self.yuyv_scratch)
                .map_err(|err| PlatformError::OutputSinkFailed {
                    sink: self.device_name.clone(),
                    message: format!("V4L2 YUYV write failed: {err}"),
                })
        }

        pub(super) fn name(&self) -> &str {
            &self.device_name
        }

        pub(super) fn zeroize_scratch(&mut self) {
            self.yuyv_scratch.as_mut_slice().zeroize();
            self.last_render_epoch = None;
            self.last_frame_sig = None;
        }

        #[cfg(test)]
        pub(super) fn from_file_for_test(file: File, width: u32, height: u32) -> Self {
            let even_w = width & !1;
            let frame_bytes = (even_w as usize) * (height as usize) * 2;
            Self {
                file,
                device_name: "v4l2-yuyv (test)".to_string(),
                width: even_w,
                height,
                yuyv_scratch: vec![0u8; frame_bytes],
                last_render_epoch: None,
                last_frame_sig: None,
                encode_count: 0,
            }
        }

        #[cfg(test)]
        pub(super) fn encode_count(&self) -> u64 {
            self.encode_count
        }

        #[cfg(test)]
        pub(super) fn scratch_bytes(&self) -> &[u8] {
            &self.yuyv_scratch
        }

        #[cfg(test)]
        pub(super) fn scratch_bytes_mut(&mut self) -> &mut [u8] {
            &mut self.yuyv_scratch
        }
    }

    impl Drop for LinuxV4l2YuyvSink {
        fn drop(&mut self) {
            self.zeroize_scratch();
        }
    }

    /// Returns a diagnostic status pair `(ready, detail)` for `doblur doctor` on Linux.
    pub(crate) fn linux_vcam_diagnostics() -> (bool, String) {
        let devices = discover_v4l2_loopback_devices();
        if !devices.is_empty() {
            let summary: Vec<String> = devices
                .into_iter()
                .map(|(path, card)| {
                    if card.is_empty() {
                        path
                    } else {
                        format!("{path} ({card})")
                    }
                })
                .collect();
            return (
                true,
                format!("Native Linux V4L2 YUYV ready on: {}", summary.join(", ")),
            );
        }

        if Path::new("/sys/module/v4l2loopback").exists() {
            (
                false,
                "v4l2loopback kernel module loaded, but no writable VIDEO_OUTPUT /dev/video* device is currently available".to_string(),
            )
        } else {
            (
                false,
                "No v4l2loopback virtual camera device found (load v4l2loopback kernel module)"
                    .to_string(),
            )
        }
    }
}

#[cfg(all(feature = "virtualcam", target_os = "linux"))]
pub(crate) use linux_v4l2::linux_vcam_diagnostics;

/// Virtual Camera output sink backed by native Linux V4L2 `YUYV` (`v4l2loopback`) on Linux,
/// and `virtualcam` (Media Foundation / OBS Virtual Camera) on non-Linux targets.
#[cfg(all(feature = "virtualcam", target_os = "linux"))]
#[derive(Debug)]
pub struct VirtualCamSink {
    inner: linux_v4l2::LinuxV4l2YuyvSink,
}

#[cfg(all(feature = "virtualcam", target_os = "linux"))]
impl VirtualCamSink {
    /// Opens a virtual camera stream at `(width, height, fps)`.
    pub fn open(
        width: u32,
        height: u32,
        fps: f64,
        device: Option<&str>,
    ) -> Result<Self, PlatformError> {
        let inner = linux_v4l2::LinuxV4l2YuyvSink::open(width, height, fps, device)?;
        Ok(Self { inner })
    }
}

#[cfg(all(feature = "virtualcam", target_os = "linux"))]
impl VideoOutputSink for VirtualCamSink {
    fn send_frame(&mut self, output: &OutputFrame) -> Result<(), PlatformError> {
        self.inner.send_frame(output)
    }

    fn name(&self) -> &str {
        self.inner.name()
    }
}

/// Virtual Camera output sink backed by `virtualcam` (Media Foundation / OBS Virtual Camera on
/// Windows; on macOS, `virtualcam` does not ship a CoreMediaIO backend — use the Live Preview
/// Window with OBS/Zoom Window Capture instead).
#[cfg(all(feature = "virtualcam", not(target_os = "linux")))]
pub struct VirtualCamSink {
    camera: virtualcam::Camera,
    device_name: String,
    rgb_scratch: Vec<u8>,
    use_rgb_conversion: bool,
}

#[cfg(all(feature = "virtualcam", not(target_os = "linux")))]
impl std::fmt::Debug for VirtualCamSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VirtualCamSink")
            .field("device_name", &self.device_name)
            .field("use_rgb_conversion", &self.use_rgb_conversion)
            .finish()
    }
}

#[cfg(all(feature = "virtualcam", not(target_os = "linux")))]
impl Drop for VirtualCamSink {
    fn drop(&mut self) {
        self.rgb_scratch.as_mut_slice().zeroize();
    }
}

#[cfg(all(feature = "virtualcam", not(target_os = "linux")))]
impl VirtualCamSink {
    /// Opens a virtual camera stream at `(width, height, fps)`.
    pub fn open(
        width: u32,
        height: u32,
        fps: f64,
        device: Option<&str>,
    ) -> Result<Self, PlatformError> {
        let mut builder =
            virtualcam::Camera::builder(width, height, fps).format(virtualcam::PixelFormat::RGB);
        if let Some(dev) = device {
            builder = builder.device(dev);
        }

        let camera = builder
            .build()
            .map_err(|e| PlatformError::VirtualCamUnavailable {
                message: e.to_string(),
                setup_hint: virtual_cam_setup_hint(),
            })?;

        let device_name = format!("{} ({})", camera.backend(), camera.device());
        Ok(Self {
            camera,
            device_name,
            rgb_scratch: vec![0u8; (width as usize) * (height as usize) * 3],
            use_rgb_conversion: true,
        })
    }
}

#[cfg(all(feature = "virtualcam", not(target_os = "linux")))]
impl VideoOutputSink for VirtualCamSink {
    fn send_frame(&mut self, output: &OutputFrame) -> Result<(), PlatformError> {
        let width = output.frame.width() as usize;
        let height = output.frame.height() as usize;
        let expected_rgba = width.saturating_mul(height).saturating_mul(4);
        let raw = output.frame.as_slice();
        if raw.len() < expected_rgba {
            return Err(PlatformError::OutputSinkFailed {
                sink: self.device_name.clone(),
                message: format!(
                    "frame buffer too small for {width}x{height} RGBA: expected {expected_rgba} bytes, got {}",
                    raw.len()
                ),
            });
        }
        let rgba = &raw[..expected_rgba];
        if self.use_rgb_conversion {
            let needed = width.saturating_mul(height).saturating_mul(3);
            if self.rgb_scratch.len() != needed {
                self.rgb_scratch.as_mut_slice().zeroize();
                self.rgb_scratch.resize(needed, 0);
            }
            let (rgba_blocks, rgba_tail) = rgba.as_chunks::<16>();
            let (rgb_blocks, rgb_tail) = self.rgb_scratch.as_chunks_mut::<12>();
            for (dst, src) in rgb_blocks.iter_mut().zip(rgba_blocks) {
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = src[4];
                dst[4] = src[5];
                dst[5] = src[6];
                dst[6] = src[8];
                dst[7] = src[9];
                dst[8] = src[10];
                dst[9] = src[12];
                dst[10] = src[13];
                dst[11] = src[14];
            }
            let (rgba_rem, _) = rgba_tail.as_chunks::<4>();
            let (rgb_rem, _) = rgb_tail.as_chunks_mut::<3>();
            for (dst, px) in rgb_rem.iter_mut().zip(rgba_rem) {
                dst[0] = px[0];
                dst[1] = px[1];
                dst[2] = px[2];
            }
            self.camera
                .send(&self.rgb_scratch)
                .map_err(|e| PlatformError::OutputSinkFailed {
                    sink: self.device_name.clone(),
                    message: e.to_string(),
                })
        } else {
            self.camera
                .send(rgba)
                .map_err(|e| PlatformError::OutputSinkFailed {
                    sink: self.device_name.clone(),
                    message: e.to_string(),
                })
        }
    }

    fn name(&self) -> &str {
        &self.device_name
    }
}

/// Stub virtual camera sink when built without `--features virtualcam`.
#[cfg(not(feature = "virtualcam"))]
#[derive(Debug)]
pub struct VirtualCamSink;

#[cfg(not(feature = "virtualcam"))]
impl VirtualCamSink {
    /// Returns a clear error explaining how to compile with `--features virtualcam` and load the OS driver.
    pub fn open(
        _width: u32,
        _height: u32,
        _fps: f64,
        _device: Option<&str>,
    ) -> Result<Self, PlatformError> {
        Err(PlatformError::VirtualCamUnavailable {
            message: "doblur was built without `--features virtualcam` (rebuild with `cargo build --release --features virtualcam`)".to_string(),
            setup_hint: virtual_cam_setup_hint(),
        })
    }
}

#[cfg(not(feature = "virtualcam"))]
impl VideoOutputSink for VirtualCamSink {
    fn send_frame(&mut self, _output: &OutputFrame) -> Result<(), PlatformError> {
        Err(PlatformError::VirtualCamUnavailable {
            message: "virtualcam feature is disabled".to_string(),
            setup_hint: virtual_cam_setup_hint(),
        })
    }

    fn name(&self) -> &str {
        "virtualcam-disabled"
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn make_solid_rgba(w: usize, h: usize, r: u8, g: u8, b: u8) -> Vec<u8> {
        let mut buf = Vec::with_capacity(w * h * 4);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&[r, g, b, 255]);
        }
        buf
    }

    #[test]
    fn rgba_to_yuyv_pure_black() {
        let rgba = make_solid_rgba(4, 2, 0, 0, 0);
        let mut yuyv = vec![0xFFu8; 4 * 2 * 2];
        rgba_to_yuyv(&rgba, 4, 2, 4, 2, &mut yuyv);
        for chunk in yuyv.as_chunks::<4>().0 {
            assert_eq!(chunk, &[16, 128, 16, 128]);
        }
    }

    #[test]
    fn rgba_to_yuyv_pure_white() {
        let rgba = make_solid_rgba(4, 2, 255, 255, 255);
        let mut yuyv = vec![0u8; 4 * 2 * 2];
        rgba_to_yuyv(&rgba, 4, 2, 4, 2, &mut yuyv);
        for chunk in yuyv.as_chunks::<4>().0 {
            assert_eq!(chunk, &[235, 128, 235, 128]);
        }
    }

    #[test]
    fn rgba_to_yuyv_primary_red_green_blue() {
        // Pure red (255, 0, 0): BT.601 Y=82, U=90, V=240
        let red = make_solid_rgba(2, 1, 255, 0, 0);
        let mut out = [0u8; 4];
        rgba_to_yuyv(&red, 2, 1, 2, 1, &mut out);
        assert_eq!(out, [82, 90, 82, 240]);

        // Pure green (0, 255, 0): BT.601 Y=144, U=54, V=34
        let green = make_solid_rgba(2, 1, 0, 255, 0);
        rgba_to_yuyv(&green, 2, 1, 2, 1, &mut out);
        assert_eq!(out, [144, 54, 144, 34]);

        // Pure blue (0, 0, 255): BT.601 Y=41, U=240, V=110
        let blue = make_solid_rgba(2, 1, 0, 0, 255);
        rgba_to_yuyv(&blue, 2, 1, 2, 1, &mut out);
        assert_eq!(out, [41, 240, 41, 110]);
    }

    #[test]
    fn rgba_to_yuyv_odd_width_clamping_respects_row_stride() {
        // 5x2 source where row 0 is white (last odd pixel is blue) and row 1 is red (last odd pixel is green).
        let mut rgba = Vec::with_capacity(5 * 2 * 4);
        for x in 0..5 {
            if x < 4 {
                rgba.extend_from_slice(&[255, 255, 255, 255]);
            } else {
                rgba.extend_from_slice(&[0, 0, 255, 255]);
            }
        }
        for x in 0..5 {
            if x < 4 {
                rgba.extend_from_slice(&[255, 0, 0, 255]);
            } else {
                rgba.extend_from_slice(&[0, 255, 0, 255]);
            }
        }

        // Clamped to even width 4 (4*2*2 = 16 bytes), whether dst_w is passed as 4 or odd 5.
        let mut out_even = vec![0u8; 4 * 2 * 2];
        rgba_to_yuyv(&rgba, 5, 2, 4, 2, &mut out_even);
        assert_eq!(&out_even[0..8], &[235, 128, 235, 128, 235, 128, 235, 128]);
        assert_eq!(&out_even[8..16], &[82, 90, 82, 240, 82, 90, 82, 240]);

        let mut out_odd_dst = vec![0u8; 4 * 2 * 2];
        rgba_to_yuyv(&rgba, 5, 2, 5, 2, &mut out_odd_dst);
        assert_eq!(out_odd_dst, out_even);

        // Width 1 clamps to 0 without panicking.
        let one_px = make_solid_rgba(1, 1, 255, 255, 255);
        let mut empty = Vec::new();
        rgba_to_yuyv(&one_px, 1, 1, 1, 1, &mut empty);
    }

    #[cfg(all(feature = "virtualcam", target_os = "linux"))]
    #[test]
    fn linux_v4l2_uapi_layouts_and_opcodes_match_kernel() {
        assert_eq!(std::mem::size_of::<linux_v4l2::V4l2Capability>(), 104);
        assert_eq!(std::mem::size_of::<linux_v4l2::V4l2PixFormat>(), 48);
        assert_eq!(std::mem::size_of::<linux_v4l2::V4l2Streamparm>(), 204);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(std::mem::size_of::<linux_v4l2::V4l2Format>(), 208);
            assert_eq!(std::mem::align_of::<linux_v4l2::V4l2Format>(), 8);
            assert_eq!(linux_v4l2::VIDIOC_QUERYCAP as u64, 0x8068_5600);
            assert_eq!(linux_v4l2::VIDIOC_S_FMT as u64, 0xc0d0_5605);
            assert_eq!(linux_v4l2::VIDIOC_S_PARM as u64, 0xc0cc_5616);
        }
    }

    #[cfg(all(feature = "virtualcam", target_os = "linux"))]
    #[test]
    fn linux_v4l2_sink_zeroizes_yuyv_scratch_on_drop() {
        use std::fs::OpenOptions;
        use zeroize::Zeroize;

        struct DropZeroizeCheck<'a>(&'a mut [u8]);
        impl Drop for DropZeroizeCheck<'_> {
            fn drop(&mut self) {
                self.0.zeroize();
            }
        }

        // Verify Drop-time zeroization clears every byte in place.
        let mut backing = vec![0xA5u8; 64];
        {
            let _guard = DropZeroizeCheck(&mut backing);
        }
        assert!(backing.iter().all(|&b| b == 0));

        // Verify LinuxV4l2YuyvSink implements Drop and zeroize_scratch clears converted pixel data.
        assert!(std::mem::needs_drop::<linux_v4l2::LinuxV4l2YuyvSink>());
        assert!(std::mem::needs_drop::<VirtualCamSink>());

        let dev_null = OpenOptions::new().write(true).open("/dev/null").unwrap();
        let mut sink = linux_v4l2::LinuxV4l2YuyvSink::from_file_for_test(dev_null, 8, 4);
        let white = make_solid_rgba(8, 4, 255, 255, 255);
        rgba_to_yuyv(&white, 8, 4, 8, 4, sink.scratch_bytes_mut());
        assert!(sink.scratch_bytes().iter().any(|&b| b != 0));

        sink.zeroize_scratch();
        assert!(sink.scratch_bytes().iter().all(|&b| b == 0));
        drop(sink);
    }

    #[cfg(all(feature = "virtualcam", target_os = "linux"))]
    #[test]
    fn linux_v4l2_device_path_validation_rejects_unsafe_paths() {
        assert_eq!(
            linux_v4l2::validate_device_path("10").unwrap(),
            "/dev/video10"
        );
        assert_eq!(
            linux_v4l2::validate_device_path(" 0 ").unwrap(),
            "/dev/video0"
        );
        assert_eq!(
            linux_v4l2::validate_device_path("/dev/video10").unwrap(),
            "/dev/video10"
        );

        for bad in [
            "/etc/passwd",
            "/dev/video10/../null",
            "/tmp/fake",
            "/dev/null",
            "/dev/video",
            "/dev/video10/",
            "../dev/video10",
            "-1",
            "video10",
        ] {
            assert!(
                linux_v4l2::validate_device_path(bad).is_err(),
                "expected `{bad}` to be rejected"
            );
        }

        // Regular files must also be rejected by open_v4l2_char_device.
        assert!(linux_v4l2::open_v4l2_char_device("/etc/passwd", true).is_err());
    }

    #[cfg(all(feature = "virtualcam", target_os = "linux"))]
    #[test]
    fn linux_v4l2_static_frame_yuyv_cache_hits_and_invalidates_safely() {
        use std::fs::OpenOptions;

        use doblur_core::{
            DetectionCategory, DetectionSource, Frame, OutputFrame, Rect, RedactionBox,
            RedactionMetadata,
        };

        let dev_null = OpenOptions::new().write(true).open("/dev/null").unwrap();
        let mut sink = linux_v4l2::LinuxV4l2YuyvSink::from_file_for_test(dev_null, 8, 4);

        let make_output = |r: u8,
                           dirty_tiles: usize,
                           render_epoch: u64,
                           boxes: Vec<RedactionBox>,
                           panic_active: bool,
                           fail_closed: bool|
         -> OutputFrame {
            let mut frame = Frame::new_blank(8, 4, 1).unwrap();
            for px in frame.as_mut_slice().as_chunks_mut::<4>().0 {
                *px = [r, 128, 64, 255];
            }
            OutputFrame {
                frame,
                metadata: RedactionMetadata {
                    frame_id: 1,
                    redaction_count: boxes.len(),
                    dirty_tiles,
                    panic_active,
                    fail_closed,
                    render_epoch,
                    ..RedactionMetadata::default()
                },
                boxes,
            }
        };

        let box_a = RedactionBox::new(
            Rect::new(0, 0, 4, 2),
            DetectionCategory::ApiKey,
            0.99,
            DetectionSource::PatternOcr,
        );
        let box_b = RedactionBox::new(
            Rect::new(2, 0, 4, 2),
            DetectionCategory::Jwt,
            0.99,
            DetectionSource::PatternOcr,
        );

        // 1. Standalone render_epoch == 0: initial frame always encodes.
        let out1 = make_output(200, 1, 0, vec![box_a.clone()], false, false);
        sink.send_frame(&out1).unwrap();
        assert_eq!(sink.encode_count(), 1);
        let cached_snapshot = sink.scratch_bytes().to_vec();

        // 2. Identical static frame (render_epoch == 0, dirty_tiles == 0, same sig) -> cache hit.
        let out2 = make_output(200, 0, 0, vec![box_a.clone()], false, false);
        sink.send_frame(&out2).unwrap();
        assert_eq!(sink.encode_count(), 1);
        assert_eq!(sink.scratch_bytes(), cached_snapshot.as_slice());

        // 3. dirty_tiles > 0 -> cache invalidated, re-encodes.
        let out3 = make_output(40, 2, 0, vec![box_a.clone()], false, false);
        sink.send_frame(&out3).unwrap();
        assert_eq!(sink.encode_count(), 2);
        assert_ne!(sink.scratch_bytes(), cached_snapshot.as_slice());

        // 4. Boxes changed even with dirty_tiles == 0 -> cache invalidated, re-encodes.
        let out4 = make_output(40, 0, 0, vec![box_b.clone()], false, false);
        sink.send_frame(&out4).unwrap();
        assert_eq!(sink.encode_count(), 3);

        // 5. panic_active toggled even with dirty_tiles == 0 -> cache invalidated, re-encodes.
        let out5 = make_output(0, 0, 0, vec![box_b.clone()], true, false);
        sink.send_frame(&out5).unwrap();
        assert_eq!(sink.encode_count(), 4);

        // 6. fail_closed toggled even with dirty_tiles == 0 -> cache invalidated, re-encodes.
        let out6 = make_output(0, 0, 0, vec![box_b.clone()], true, true);
        sink.send_frame(&out6).unwrap();
        assert_eq!(sink.encode_count(), 5);

        // 7. Non-zero render_epoch: encodes on first arrival, caches on identical epoch, and
        //    re-encodes immediately whenever render_epoch bumps (even if dirty_tiles == 0 and
        //    boxes/flags are unchanged, e.g. FreezeSafeFrame -> Blackout or live MaskStyle switch).
        let ep1 = make_output(120, 0, 10, vec![box_b.clone()], true, false);
        sink.send_frame(&ep1).unwrap();
        assert_eq!(sink.encode_count(), 6);
        let ep1_snapshot = sink.scratch_bytes().to_vec();

        let ep1_repeat = make_output(120, 0, 10, vec![box_b.clone()], true, false);
        sink.send_frame(&ep1_repeat).unwrap();
        assert_eq!(sink.encode_count(), 6);
        assert_eq!(sink.scratch_bytes(), ep1_snapshot.as_slice());

        let ep2 = make_output(10, 0, 11, vec![box_b.clone()], true, false);
        sink.send_frame(&ep2).unwrap();
        assert_eq!(sink.encode_count(), 7);
        assert_ne!(sink.scratch_bytes(), ep1_snapshot.as_slice());

        // 8. zeroize_scratch clears last_render_epoch so the same epoch re-encodes cleanly.
        sink.zeroize_scratch();
        sink.send_frame(&ep2).unwrap();
        assert_eq!(sink.encode_count(), 8);

        // 9. Transition back to render_epoch == 0 never falsely hits a cached epoch.
        let ep0_again = make_output(10, 0, 0, vec![box_b], true, false);
        sink.send_frame(&ep0_again).unwrap();
        assert_eq!(sink.encode_count(), 9);
    }

    /// Live hardware verification test against `/dev/video10`.
    /// Run explicitly with:
    /// `cargo test -p doblur-platform --features virtualcam live_video10_yuyv_stream -- --ignored --nocapture`
    #[cfg(all(feature = "virtualcam", target_os = "linux"))]
    #[test]
    #[ignore = "requires loaded v4l2loopback device at /dev/video10 and ffmpeg"]
    fn live_video10_yuyv_stream() {
        use std::process::Command;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::thread;
        use std::time::{Duration, Instant};

        use doblur_core::{Frame, OutputFrame, RedactionMetadata};

        let mut sink = VirtualCamSink::open(1920, 1080, 30.0, Some("/dev/video10")).unwrap();
        let mut frame = Frame::new_blank(1920, 1080, 1).unwrap();
        // Paint a colorful gradient/solid pattern so ffmpeg captures a valid non-empty YUYV frame.
        for px in frame.as_mut_slice().as_chunks_mut::<4>().0 {
            px[0] = 64;
            px[1] = 160;
            px[2] = 220;
            px[3] = 255;
        }
        let output = OutputFrame {
            frame,
            metadata: RedactionMetadata {
                frame_id: 1,
                ..RedactionMetadata::default()
            },
            boxes: Vec::new(),
        };

        // Prime the device with a few frames so exclusive_caps flips to CAPTURE immediately.
        for _ in 0..5 {
            sink.send_frame(&output).unwrap();
        }

        let stop = Arc::new(AtomicBool::new(false));
        let stop_producer = Arc::clone(&stop);
        let producer = thread::spawn(move || {
            for _ in 0..90 {
                if stop_producer.load(Ordering::Relaxed) {
                    break;
                }
                sink.send_frame(&output).unwrap();
                thread::sleep(Duration::from_millis(33));
            }
        });

        // Verify v4l2-ctl reports YUYV format while streaming.
        let v4l2_out = Command::new("v4l2-ctl")
            .args(["-d", "/dev/video10", "--all"])
            .output()
            .expect("v4l2-ctl must be installed");
        let v4l2_stdout = String::from_utf8_lossy(&v4l2_out.stdout);
        println!("=== v4l2-ctl -d /dev/video10 --all ===\n{v4l2_stdout}");
        assert!(
            v4l2_stdout.contains("YUYV"),
            "expected YUYV in v4l2-ctl output"
        );

        // Capture 1 frame with ffmpeg and assert fast (< 5s, ideally < 1s) clean exit.
        let capture_path = "/tmp/vcam_yuyv_check.png";
        let start = Instant::now();
        let ffmpeg_output = Command::new("timeout")
            .args([
                "5",
                "ffmpeg",
                "-nostdin",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "v4l2",
                "-i",
                "/dev/video10",
                "-frames:v",
                "1",
                capture_path,
            ])
            .stdin(std::process::Stdio::null())
            .output()
            .expect("ffmpeg must be installed");
        let ffmpeg_status = ffmpeg_output.status;
        let elapsed = start.elapsed();
        println!(
            "=== ffmpeg capture elapsed: {elapsed:?}, status: {ffmpeg_status}, stderr: {} ===",
            String::from_utf8_lossy(&ffmpeg_output.stderr)
        );

        stop.store(true, Ordering::Relaxed);
        producer.join().unwrap();

        let meta = std::fs::metadata(capture_path);
        let _ = std::fs::remove_file(capture_path);

        assert!(
            ffmpeg_status.success(),
            "ffmpeg capture from /dev/video10 failed with {ffmpeg_status}"
        );
        assert!(
            meta.map(|m| m.len() > 0).unwrap_or(false),
            "captured PNG should be non-empty"
        );
    }
}
