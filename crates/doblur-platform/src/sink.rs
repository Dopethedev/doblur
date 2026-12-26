use doblur_core::{OutputFrame, RedactionBox};
use zeroize::Zeroize;

use crate::error::PlatformError;
use crate::traits::VideoOutputSink;

/// Snapshot of a redacted frame forwarded to local consumers (Live Preview GUI, OBS plugins,
/// or AI desktop agents such as Freefall / DeskDive).
///
/// The `Debug` implementation intentionally omits raw pixel bytes, and `Drop` securely zeroizes
/// `rgba` in RAM.
pub struct RedactedFramePacket {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub metadata: doblur_core::RedactionMetadata,
    pub boxes: Vec<RedactionBox>,
}

impl std::fmt::Debug for RedactedFramePacket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RedactedFramePacket")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("rgba_bytes", &self.rgba.len())
            .field("metadata", &self.metadata)
            .field("boxes_count", &self.boxes.len())
            .finish()
    }
}

impl Drop for RedactedFramePacket {
    fn drop(&mut self) {
        self.rgba.zeroize();
    }
}

impl RedactedFramePacket {
    /// Copies the already-redacted safe pixels from `output` into a packet for local subscribers.
    pub fn from_output(output: &OutputFrame) -> Self {
        Self::from_output_reusing(output, None, None)
    }

    /// Builds a packet from `output`, optionally reusing a pooled `Vec<u8>` buffer to eliminate
    /// per-frame heap churn and optionally downscaling frames wider than `max_width` (e.g. 2×
    /// box-filter downscale for >1920px preview frames).
    pub fn from_output_reusing(
        output: &OutputFrame,
        reuse_buf: Option<Vec<u8>>,
        max_width: Option<u32>,
    ) -> Self {
        let src_w = output.frame.width();
        let src_h = output.frame.height();
        let src_stride = output.frame.stride();
        let src_rgba = output.frame.as_slice();
        let expected_src = (src_h as usize).saturating_mul(src_stride);

        let downscale_step = max_width
            .filter(|&mw| mw > 0 && src_w > mw && src_w >= 2 && src_h >= 2)
            .map(|mw| src_w.div_ceil(mw).max(2));

        let (width, height, rgba) = match downscale_step {
            Some(step) if expected_src <= src_rgba.len() && src_stride >= (src_w as usize) * 4 => {
                let step_usize = step as usize;
                let dst_w = (src_w / step).max(1);
                let dst_h = (src_h / step).max(1);
                let dst_w_usize = dst_w as usize;
                let dst_h_usize = dst_h as usize;
                let needed = dst_w_usize.saturating_mul(dst_h_usize).saturating_mul(4);

                let mut buf = reuse_buf.unwrap_or_default();
                if buf.len() > needed {
                    buf[needed..].zeroize();
                }
                buf.resize(needed, 0);

                if step == 2 {
                    for dy in 0..dst_h_usize {
                        let row0_off = (dy * 2) * src_stride;
                        let row1_off = (dy * 2 + 1) * src_stride;
                        let row0 = &src_rgba[row0_off..row0_off + dst_w_usize * 8];
                        let row1 = &src_rgba[row1_off..row1_off + dst_w_usize * 8];
                        let dst_row = &mut buf[dy * dst_w_usize * 4..(dy + 1) * dst_w_usize * 4];
                        let (r0_pairs, _) = row0.as_chunks::<8>();
                        let (r1_pairs, _) = row1.as_chunks::<8>();
                        let (dst_pxs, _) = dst_row.as_chunks_mut::<4>();
                        for ((dst, p0), p1) in dst_pxs.iter_mut().zip(r0_pairs).zip(r1_pairs) {
                            for c in 0..4 {
                                let sum = u16::from(p0[c])
                                    + u16::from(p0[c + 4])
                                    + u16::from(p1[c])
                                    + u16::from(p1[c + 4]);
                                dst[c] = ((sum + 2) >> 2) as u8;
                            }
                        }
                    }
                } else {
                    let area = (step_usize * step_usize) as u32;
                    let half = area / 2;
                    for dy in 0..dst_h_usize {
                        let sy_base = dy * step_usize;
                        let dst_row = &mut buf[dy * dst_w_usize * 4..(dy + 1) * dst_w_usize * 4];
                        for dx in 0..dst_w_usize {
                            let sx_base = dx * step_usize;
                            let mut sums = [0u32; 4];
                            for ky in 0..step_usize {
                                let row_off = (sy_base + ky) * src_stride + sx_base * 4;
                                for kx in 0..step_usize {
                                    let idx = row_off + kx * 4;
                                    sums[0] += u32::from(src_rgba[idx]);
                                    sums[1] += u32::from(src_rgba[idx + 1]);
                                    sums[2] += u32::from(src_rgba[idx + 2]);
                                    sums[3] += u32::from(src_rgba[idx + 3]);
                                }
                            }
                            let dst_idx = dx * 4;
                            dst_row[dst_idx] = ((sums[0] + half) / area) as u8;
                            dst_row[dst_idx + 1] = ((sums[1] + half) / area) as u8;
                            dst_row[dst_idx + 2] = ((sums[2] + half) / area) as u8;
                            dst_row[dst_idx + 3] = ((sums[3] + half) / area) as u8;
                        }
                    }
                }

                (dst_w, dst_h, buf)
            }
            _ => {
                let needed = src_rgba.len();
                let mut buf = reuse_buf.unwrap_or_default();
                if buf.len() > needed {
                    buf[needed..].zeroize();
                }
                buf.clear();
                buf.extend_from_slice(src_rgba);
                (src_w, src_h, buf)
            }
        };

        Self {
            width,
            height,
            rgba,
            metadata: output.metadata,
            boxes: output.boxes.clone(),
        }
    }

    /// Securely zeroizes `self.rgba` and returns the allocated `Vec<u8>` buffer to `pool_tx`
    /// for zero-allocation reuse by the producer (dropping it cleanly if the pool is full).
    pub fn take_rgba_into_pool(&mut self, pool_tx: &crossbeam_channel::Sender<Vec<u8>>) {
        self.rgba.zeroize();
        let buf = std::mem::take(&mut self.rgba);
        if buf.capacity() > 0 {
            let _ = pool_tx.try_send(buf);
        }
    }
}

/// Hook trait for external local redacted frame consumers (OBS plugins, AI agents, preview UI).
pub trait LocalFrameStreamHook: Send {
    fn on_redacted_frame(&mut self, packet: RedactedFramePacket);
}

/// Output sink that forwards verified safe redacted frames to a callback/channel consumer.
pub struct CallbackOutputSink<F>
where
    F: FnMut(RedactedFramePacket) + Send,
{
    sink_name: String,
    callback: F,
}

impl<F> std::fmt::Debug for CallbackOutputSink<F>
where
    F: FnMut(RedactedFramePacket) + Send,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallbackOutputSink")
            .field("sink_name", &self.sink_name)
            .finish_non_exhaustive()
    }
}

impl<F> CallbackOutputSink<F>
where
    F: FnMut(RedactedFramePacket) + Send,
{
    /// Creates a callback-backed output sink.
    pub fn new(name: impl Into<String>, callback: F) -> Self {
        Self {
            sink_name: name.into(),
            callback,
        }
    }
}

impl<F> VideoOutputSink for CallbackOutputSink<F>
where
    F: FnMut(RedactedFramePacket) + Send,
{
    fn send_frame(&mut self, output: &OutputFrame) -> Result<(), PlatformError> {
        (self.callback)(RedactedFramePacket::from_output(output));
        Ok(())
    }

    fn name(&self) -> &str {
        &self.sink_name
    }
}

/// Fans out every verified safe redacted frame to multiple `VideoOutputSink`s simultaneously
/// (e.g., Live Preview Window + Virtual Camera for `--output both`).
pub struct MultiOutputSink {
    sinks: Vec<Box<dyn VideoOutputSink>>,
}

impl std::fmt::Debug for MultiOutputSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<&str> = self.sinks.iter().map(|s| s.name()).collect();
        f.debug_struct("MultiOutputSink")
            .field("sinks", &names)
            .finish()
    }
}

impl Default for MultiOutputSink {
    fn default() -> Self {
        Self::new()
    }
}

impl MultiOutputSink {
    /// Creates an empty multi-sink.
    pub fn new() -> Self {
        Self { sinks: Vec::new() }
    }

    /// Registers an additional output sink.
    pub fn add_sink(&mut self, sink: Box<dyn VideoOutputSink>) {
        self.sinks.push(sink);
    }

    /// Returns the number of registered output sinks.
    pub fn len(&self) -> usize {
        self.sinks.len()
    }

    /// Returns true if no sinks are attached.
    pub fn is_empty(&self) -> bool {
        self.sinks.is_empty()
    }
}

impl VideoOutputSink for MultiOutputSink {
    fn send_frame(&mut self, output: &OutputFrame) -> Result<(), PlatformError> {
        for sink in &mut self.sinks {
            sink.send_frame(output)?;
        }
        Ok(())
    }

    fn name(&self) -> &str {
        "multi-output-sink"
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use crossbeam_channel::bounded;
    use doblur_core::{
        DetectionCategory, DetectionSource, Frame, OutputFrame, Rect, RedactionBox,
        RedactionMetadata,
    };

    use super::*;

    #[test]
    fn redacted_frame_packet_debug_omits_pixels_and_drop_zeroizes() {
        assert!(std::mem::needs_drop::<RedactedFramePacket>());

        let mut frame = Frame::new_blank(8, 4, 7).unwrap();
        frame.as_mut_slice().fill(0xAB);
        let output = OutputFrame {
            frame,
            metadata: RedactionMetadata {
                frame_id: 7,
                redaction_count: 1,
                ..RedactionMetadata::default()
            },
            boxes: vec![RedactionBox::new(
                Rect::new(0, 0, 4, 2),
                DetectionCategory::ApiKey,
                0.95,
                DetectionSource::PatternOcr,
            )],
        };

        let mut pkt = RedactedFramePacket::from_output(&output);
        assert_eq!(pkt.width, 8);
        assert_eq!(pkt.height, 4);
        assert_eq!(pkt.boxes.len(), 1);
        assert_eq!(pkt.boxes[0].category, DetectionCategory::ApiKey);

        let dbg = format!("{pkt:?}");
        assert!(dbg.contains("RedactedFramePacket"));
        assert!(dbg.contains("rgba_bytes: 128"));
        assert!(dbg.contains("boxes_count: 1"));
        assert!(
            !dbg.contains("171"),
            "Debug output must never dump raw pixel values (0xAB == 171): {dbg}"
        );

        // Verify take_rgba_into_pool zeroizes bytes and recycles capacity into bounded pool.
        let (pool_tx, pool_rx) = bounded::<Vec<u8>>(2);
        let orig_cap = pkt.rgba.capacity();
        pkt.take_rgba_into_pool(&pool_tx);
        assert!(pkt.rgba.is_empty());

        let recycled = pool_rx.try_recv().unwrap();
        assert_eq!(recycled.len(), 0);
        assert!(recycled.capacity() >= orig_cap);

        // Reuse recycled allocation without reallocating when building the next packet.
        let reused_ptr = recycled.as_ptr();
        let pkt2 = RedactedFramePacket::from_output_reusing(&output, Some(recycled), None);
        assert_eq!(pkt2.rgba.as_ptr(), reused_ptr);
        assert_eq!(pkt2.rgba.len(), 128);
        assert!(pkt2.rgba.iter().all(|&b| b == 0xAB));
    }

    #[test]
    fn from_output_reusing_downscales_2x_when_wider_than_max_width() {
        // 8x4 frame where each 2x2 block has uniform color:
        // Left half (x < 4): [100, 140, 180, 255]; Right half (x >= 4): [20, 60, 100, 255].
        let mut frame = Frame::new_blank(8, 4, 11).unwrap();
        for y in 0..4 {
            for x in 0..8 {
                let px = if x < 4 {
                    [100, 140, 180, 255]
                } else {
                    [20, 60, 100, 255]
                };
                frame.set_pixel(x, y, px);
            }
        }
        let output = OutputFrame {
            frame,
            metadata: RedactionMetadata {
                frame_id: 11,
                ..RedactionMetadata::default()
            },
            boxes: Vec::new(),
        };

        // max_width = 8 -> no downscale.
        let full = RedactedFramePacket::from_output_reusing(&output, None, Some(8));
        assert_eq!((full.width, full.height), (8, 4));
        assert_eq!(full.rgba.len(), 8 * 4 * 4);

        // max_width = 4 -> exact 2x downscale to 4x2, reusing a pre-allocated buffer.
        let pool_buf = Vec::with_capacity(4 * 2 * 4);
        let pool_ptr = pool_buf.as_ptr();
        let scaled = RedactedFramePacket::from_output_reusing(&output, Some(pool_buf), Some(4));
        assert_eq!((scaled.width, scaled.height), (4, 2));
        assert_eq!(scaled.rgba.len(), 4 * 2 * 4);
        assert_eq!(scaled.rgba.as_ptr(), pool_ptr);

        // Left half pixel (0, 0) and right half pixel (2, 1) match averaged 2x2 colors.
        assert_eq!(&scaled.rgba[0..4], &[100, 140, 180, 255]);
        let right_idx = (4 + 2) * 4;
        assert_eq!(&scaled.rgba[right_idx..right_idx + 4], &[20, 60, 100, 255]);
    }
}
