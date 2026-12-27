use physalis_math::{Ray, Vec3};

/// The camera ray that starts a path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrimaryRay {
    /// The world-space camera ray.
    pub ray: Ray,
}

/// A ray intersection with a surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// The world-space hit position.
    pub position: Vec3,
    /// The world-space geometric normal.
    pub geometric_normal: Vec3,
}

/// A next-event estimation sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nee {
    /// The world-space direction from the hit toward the sampled light.
    pub direction: Vec3,
    /// The resulting linear RGB contribution after visibility testing.
    pub contribution: Vec3,
}

/// A sampled surface scattering event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scatter {
    /// The continuation direction in world space.
    pub direction: Vec3,
    /// The updated linear RGB path throughput.
    pub throughput: Vec3,
}

/// A subsurface scattering event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Subsurface {
    /// The world-space entry point.
    pub entry: Vec3,
    /// The world-space exit point.
    pub exit: Vec3,
}

/// A ray that left the scene without an intersection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Miss {
    /// The escaping world-space ray.
    pub ray: Ray,
}

/// The reason a path ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminateReason {
    /// The path reached the environment.
    Escaped,
    /// The configured bounce limit was reached.
    DepthLimit,
    /// The path was stopped by Russian roulette.
    RussianRoulette,
    /// The path can no longer contribute radiance.
    NoThroughput,
}

/// The final event for a path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Terminate {
    /// The reason the path ended.
    pub reason: TerminateReason,
    /// The path's accumulated radiance in linear RGB.
    pub radiance: Vec3,
}

/// Observes the decisions and contributions of a traced path.
///
/// Hooks accept event data by value and may accumulate state in the recorder.
/// The tracer selects the recorder at compile time.
pub trait PathRecorder {
    /// Records the camera ray.
    fn on_primary_ray(&mut self, event: PrimaryRay);
    /// Records a surface intersection.
    fn on_hit(&mut self, event: Hit);
    /// Records a next-event estimation sample.
    fn on_nee(&mut self, event: Nee);
    /// Records a sampled surface scattering event.
    fn on_scatter(&mut self, event: Scatter);
    /// Records a subsurface scattering event.
    fn on_subsurface(&mut self, event: Subsurface);
    /// Records a ray that misses the scene.
    fn on_miss(&mut self, event: Miss);
    /// Records the end of the path.
    fn on_terminate(&mut self, event: Terminate);
}

/// A zero-sized recorder for rendering without instrumentation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NoOpRecorder;

impl PathRecorder for NoOpRecorder {
    #[inline(always)]
    fn on_primary_ray(&mut self, _: PrimaryRay) {}

    #[inline(always)]
    fn on_hit(&mut self, _: Hit) {}

    #[inline(always)]
    fn on_nee(&mut self, _: Nee) {}

    #[inline(always)]
    fn on_scatter(&mut self, _: Scatter) {}

    #[inline(always)]
    fn on_subsurface(&mut self, _: Subsurface) {}

    #[inline(always)]
    fn on_miss(&mut self, _: Miss) {}

    #[inline(always)]
    fn on_terminate(&mut self, _: Terminate) {}
}
