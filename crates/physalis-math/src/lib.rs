//! Shared geometric, spectral, and sampling primitives.

mod geometry;
mod rgb;
mod sampler;
mod transform;

pub use geometry::{Aabb, Ray, RaySlabs};
pub use glam::{DVec3, Mat4, Vec2, Vec3};
pub use rgb::Rgb;
pub use sampler::{IndependentSampler, Sampler, SobolSampler};
pub use transform::{Onb, Transform};

/// A position in three-dimensional space.
pub type Point3 = Vec3;
/// A normal in three-dimensional space. Unit length is required by some operations.
pub type Normal3 = Vec3;
