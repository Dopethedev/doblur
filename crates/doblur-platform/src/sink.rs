use doblur_core::OutputFrame;

use crate::error::PlatformError;
use crate::traits::VideoOutputSink;

/// Snapshot of a redacted frame forwarded to local consumers (Live Preview GUI, OBS plugins,
/// or AI desktop agents such as Freefall / DeskDive).
#[derive(Debug)]
pub struct RedactedFramePacket {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub metadata: doblur_core::RedactionMetadata,
}

impl RedactedFramePacket {
    /// Copies the already-redacted safe pixels from `output` into a packet for local subscribers.
    pub fn from_output(output: &OutputFrame) -> Self {
        Self {
            width: output.frame.width(),
            height: output.frame.height(),
            rgba: output.frame.as_slice().to_vec(),
            metadata: output.metadata,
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
