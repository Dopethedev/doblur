use std::time::Instant;

use crossbeam_channel::{bounded, Receiver, Sender};
use zeroize::Zeroize;

use crate::error::CoreError;
use crate::types::Frame;

/// Pre-allocated, zero-allocation hot-loop pool of RGBA8 `Frame` buffers.
///
/// Returned frames are securely zeroized before re-entering the pool so stale pixel
/// data cannot persist in RAM across frames.
#[derive(Debug, Clone)]
pub struct FramePool {
    tx: Sender<Frame>,
    rx: Receiver<Frame>,
    default_width: u32,
    default_height: u32,
}

impl FramePool {
    /// Creates a pool pre-populated with `capacity` blank frames of `(width, height)`.
    pub fn new(capacity: usize, width: u32, height: u32) -> Result<Self, CoreError> {
        let cap = capacity.max(1);
        let (tx, rx) = bounded(cap);
        for _ in 0..cap {
            let frame = Frame::new_blank(width, height, 0)?;
            let _ = tx.try_send(frame);
        }
        Ok(Self {
            tx,
            rx,
            default_width: width,
            default_height: height,
        })
    }

    /// Acquires a reusable `Frame` matching `(width, height)`, allocating only if the pool
    /// is empty or monitor resolution changed.
    pub fn acquire(&self, width: u32, height: u32, frame_id: u64) -> Result<Frame, CoreError> {
        if let Ok(mut frame) = self.rx.try_recv() {
            if frame.width() == width && frame.height() == height {
                frame.reset_metadata(frame_id, Instant::now());
                return Ok(frame);
            }
            // Resolution changed: drop old frame (zeroizes on drop) and allocate new size.
        }
        Frame::new_blank(width, height, frame_id)
    }

    /// Acquires a pre-allocated, already-zeroized `Vec<u8>` of `byte_len` bytes from the pool
    /// (falling back to a fresh allocation only if the pool is empty or dimensions changed).
    pub fn acquire_vec(&self, byte_len: usize) -> Vec<u8> {
        if let Ok(frame) = self.rx.try_recv() {
            let mut buf = frame.into_zeroized_vec();
            if buf.len() == byte_len {
                return buf;
            }
            buf.zeroize();
        }
        vec![0u8; byte_len]
    }

    /// Clones `src` into a pooled `Frame` without heap allocation whenever the pool has a slot.
    pub fn clone_frame_pooled(&self, src: &Frame) -> Result<Frame, CoreError> {
        let mut dst = self.acquire(src.width(), src.height(), src.frame_id())?;
        dst.copy_from(src)?;
        Ok(dst)
    }

    /// Securely zeroizes a frame and returns it to the pool for reuse.
    pub fn release(&self, mut frame: Frame) {
        frame.zeroize_buffer();
        if frame.width() == self.default_width && frame.height() == self.default_height {
            let _ = self.tx.try_send(frame);
        }
        // If pool is full or dimensions changed, `frame` drops here and is already zeroized.
    }

    /// Securely zeroizes a raw RGBA8 buffer and returns it to the pool if it matches default size.
    pub fn release_vec(&self, mut buf: Vec<u8>) {
        buf.as_mut_slice().zeroize();
        let expected = (self.default_width as usize)
            .saturating_mul(self.default_height as usize)
            .saturating_mul(4);
        if buf.len() == expected {
            if let Ok(frame) = Frame::from_rgba(self.default_width, self.default_height, buf, 0) {
                let _ = self.tx.try_send(frame);
            }
        }
    }

    /// Current number of idle frames available in the pool.
    pub fn available(&self) -> usize {
        self.rx.len()
    }
}
