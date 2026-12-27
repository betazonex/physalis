//! Shared math types for Physalis.

pub use glam::Vec3;

/// A ray parameterized as `origin + t * direction`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    /// The ray's starting point.
    pub origin: Vec3,
    /// The ray's direction, which need not be normalized.
    pub direction: Vec3,
}

impl Ray {
    /// Creates a ray from an origin and direction.
    #[must_use]
    pub const fn new(origin: Vec3, direction: Vec3) -> Self {
        Self { origin, direction }
    }

    /// Evaluates the ray at parameter `t`.
    #[must_use]
    pub fn at(self, t: f32) -> Vec3 {
        self.origin + t * self.direction
    }
}

#[cfg(test)]
mod tests {
    use super::{Ray, Vec3};

    #[test]
    fn evaluates_a_ray_with_non_unit_direction() {
        let ray = Ray::new(Vec3::Y, 2.0 * Vec3::X);
        assert_eq!(ray.at(3.0), Vec3::new(6.0, 1.0, 0.0));
    }
}
