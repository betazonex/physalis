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

/// Returns the next representable float toward positive infinity.
///
/// NaNs and positive infinity are returned unchanged. Either zero steps to
/// the smallest positive subnormal.
#[must_use]
pub fn next_up(value: f32) -> f32 {
    value.next_up()
}

/// Returns the next representable float toward negative infinity.
///
/// NaNs and negative infinity are returned unchanged. Either zero steps to
/// the smallest negative subnormal.
#[must_use]
pub fn next_down(value: f32) -> f32 {
    value.next_down()
}

/// A position in three-dimensional space.
pub type Point3 = Vec3;
/// A normal in three-dimensional space. Unit length is required by some operations.
pub type Normal3 = Vec3;

#[cfg(test)]
mod tests {
    use super::{next_down, next_up};

    #[test]
    fn float_steps_cover_signed_zeros_subnormals_and_infinities() {
        for zero in [0.0, -0.0] {
            assert_eq!(next_up(zero).to_bits(), 1);
            assert_eq!(next_down(zero).to_bits(), 0x8000_0001);
        }
        assert_eq!(next_up(f32::NEG_INFINITY), f32::MIN);
        assert_eq!(next_down(f32::INFINITY), f32::MAX);
        assert_eq!(next_up(f32::MAX), f32::INFINITY);
        assert_eq!(next_down(f32::MIN), f32::NEG_INFINITY);
        assert_eq!(next_up(f32::INFINITY), f32::INFINITY);
        assert_eq!(next_down(f32::NEG_INFINITY), f32::NEG_INFINITY);
        assert_eq!(next_up(-1.0).to_bits(), (-1.0_f32).to_bits() - 1);
        assert_eq!(next_down(1.0).to_bits(), 1.0_f32.to_bits() - 1);
        assert!(next_up(f32::NAN).is_nan() && next_down(f32::NAN).is_nan());
    }
}
