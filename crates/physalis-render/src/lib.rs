//! CPU path tracing and instrumentation boundaries.

mod error;
mod framebuffer;
mod integrator;
mod medium;
mod recording;
mod scene;

use physalis_math::Vec3;

pub use error::RenderError;
pub use framebuffer::{
    ChannelMetrics, Framebuffer, ImageDiff, ProgressiveFramebuffer, preview_srgb,
};
pub use integrator::{
    RenderConfig, SamplerKind, accumulate_samples, render, render_pixel_trace, render_tile_samples,
    render_tile_samples_cancellable, render_tile_samples_with_cancel_check,
};
pub use recording::{
    BounceTrace, Emission, EmissionSource, Hit, LightSource, MeshEmitter, Miss, Nee, NoOpRecorder,
    OpacityPassThrough, PathRecorder, PixelTrace, PrimaryRay, SampleTrace, Scatter, Subsurface,
    SubsurfaceExit, Terminate, TerminateReason, TraceRecorder, VolumeScatter, VolumeTrace,
};
pub use scene::CompiledScene;

/// A path tracer with a statically dispatched recorder.
pub struct PathTracer<R: PathRecorder = NoOpRecorder> {
    recorder: R,
}

impl<R: PathRecorder> PathTracer<R> {
    /// Creates a tracer that will send path events to the supplied recorder.
    pub const fn new(recorder: R) -> Self {
        Self { recorder }
    }

    /// Returns the recorder and its accumulated state.
    pub fn into_recorder(self) -> R {
        self.recorder
    }
}

impl Default for PathTracer<NoOpRecorder> {
    fn default() -> Self {
        Self::new(NoOpRecorder)
    }
}

/// A post-processing boundary for optional denoising backends.
pub trait Denoiser {
    /// The backend's error type.
    type Error: std::error::Error;

    /// Denoises a row-major linear RGB image into an equally sized output.
    ///
    /// # Errors
    ///
    /// Returns a backend error for invalid dimensions, mismatched buffer
    /// lengths, or a failure while processing the image.
    fn denoise(
        &self,
        width: u32,
        height: u32,
        input: &[Vec3],
        output: &mut [Vec3],
    ) -> Result<(), Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::{NoOpRecorder, PathTracer};

    #[test]
    fn no_op_recording_uses_no_storage() {
        assert_eq!(std::mem::size_of::<NoOpRecorder>(), 0);
        assert_eq!(std::mem::size_of::<PathTracer>(), 0);
    }

    #[test]
    fn tracer_returns_its_recorder() {
        assert_eq!(PathTracer::default().into_recorder(), NoOpRecorder);
    }
}
