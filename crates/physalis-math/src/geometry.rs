use crate::{Point3, Vec3};

/// A ray parameterized as `origin + t * direction` on an inclusive interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    /// The ray's starting point.
    pub origin: Point3,
    /// The ray's direction, which need not be normalized.
    pub direction: Vec3,
    /// Minimum accepted parameter.
    pub tmin: f32,
    /// Maximum accepted parameter.
    pub tmax: f32,
}

impl Ray {
    /// Creates a ray with the interval `[0, +infinity]`.
    #[must_use]
    pub const fn new(origin: Point3, direction: Vec3) -> Self {
        Self::with_interval(origin, direction, 0.0, f32::INFINITY)
    }

    /// Creates a ray with an explicit parameter interval.
    #[must_use]
    pub const fn with_interval(origin: Point3, direction: Vec3, tmin: f32, tmax: f32) -> Self {
        Self {
            origin,
            direction,
            tmin,
            tmax,
        }
    }

    /// Evaluates the ray at parameter `t`.
    #[must_use]
    pub fn at(self, t: f32) -> Point3 {
        self.origin + t * self.direction
    }

    /// Checks geometry and interval validity, allowing infinite interval endpoints.
    #[must_use]
    pub fn is_valid(self) -> bool {
        self.origin.is_finite()
            && self.direction.is_finite()
            && self.direction != Vec3::ZERO
            && self.tmin <= self.tmax
    }
}

/// An axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    /// Minimum corner.
    pub min: Point3,
    /// Maximum corner.
    pub max: Point3,
}

impl Aabb {
    /// The identity for bounding box union.
    pub const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    /// Creates the bounds of a single point.
    #[must_use]
    pub const fn from_point(point: Point3) -> Self {
        Self {
            min: point,
            max: point,
        }
    }

    /// Checks whether any axis has an inverted interval.
    #[must_use]
    pub fn is_empty(self) -> bool {
        !self.min.cmple(self.max).all()
    }

    /// Grows the box to include a point.
    pub fn expand_point(&mut self, point: Point3) {
        *self = self.union(Self::from_point(point));
    }

    /// Returns the bounds of both boxes.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Returns the center of a nonempty box.
    #[must_use]
    pub fn centroid(self) -> Point3 {
        ((self.min.as_dvec3() + self.max.as_dvec3()) * 0.5).as_vec3()
    }

    /// Returns twice the sum of face areas, or zero for an empty box.
    #[must_use]
    pub fn surface_area(self) -> f32 {
        self.surface_area_f64() as f32
    }

    /// Computes surface area in double precision for SAH cost comparisons.
    #[must_use]
    pub fn surface_area_f64(self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        let d = self.max.as_dvec3() - self.min.as_dvec3();
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }

    /// Returns the index of the widest axis, breaking ties in X, Y, Z order.
    #[must_use]
    pub fn longest_axis(self) -> usize {
        let d = self.max.as_dvec3() - self.min.as_dvec3();
        if d.x >= d.y && d.x >= d.z {
            0
        } else if d.y >= d.z {
            1
        } else {
            2
        }
    }

    /// Intersects the box against the ray's inclusive interval using three slabs.
    #[must_use]
    pub fn intersect(self, ray: &Ray) -> Option<(f32, f32)> {
        RaySlabs::new(ray)?.intersect(self, ray.tmax)
    }

    /// Checks intersection up to the smaller of `max_t` and the ray's upper bound.
    #[must_use]
    pub fn hits(self, ray: &Ray, max_t: f32) -> bool {
        RaySlabs::new(ray)
            .and_then(|slabs| slabs.intersect(self, max_t))
            .is_some()
    }
}

/// Precomputed ray data for testing many bounding boxes.
pub struct RaySlabs {
    origin: [f64; 3],
    inverse: [f64; 3],
    tmin: f32,
    tmax: f32,
}

impl RaySlabs {
    /// Precomputes reciprocals, rejecting invalid rays.
    #[must_use]
    pub fn new(ray: &Ray) -> Option<Self> {
        if !ray.is_valid() {
            return None;
        }
        Some(Self {
            origin: ray.origin.to_array().map(f64::from),
            inverse: ray
                .direction
                .to_array()
                .map(|value| f64::from(value).recip()),
            tmin: ray.tmin,
            tmax: ray.tmax,
        })
    }

    /// Intersects a box with an additional upper bound on the ray parameter.
    #[must_use]
    pub fn intersect(&self, bounds: Aabb, max_t: f32) -> Option<(f32, f32)> {
        if bounds.is_empty() || max_t.is_nan() {
            return None;
        }
        let mut enter = f64::from(self.tmin);
        let mut exit = f64::from(self.tmax.min(max_t));
        if enter > exit {
            return None;
        }
        for axis in 0..3 {
            let origin = self.origin[axis];
            let inv = self.inverse[axis];
            let min = f64::from(bounds.min[axis]);
            let max = f64::from(bounds.max[axis]);
            if inv.is_infinite() {
                if origin < min || origin > max {
                    return None;
                }
                continue;
            }
            let (near, far) = if inv.is_sign_negative() {
                (max, min)
            } else {
                (min, max)
            };
            enter = enter.max((near - origin) * inv);
            exit = exit.min((far - origin) * inv);
        }
        // Keep the broad phase conservative when a double-precision triangle
        // hit has been rounded to the single-precision traversal bound.
        if enter as f32 > exit as f32 {
            // Allow for rounding in the subtraction, reciprocal, and multiply
            // on both slab endpoints. Use a magnitude-based bound for either sign.
            let gap = enter - exit;
            let tolerance = 4.0 * f64::EPSILON * enter.abs().max(exit.abs());
            if !gap.is_finite() || gap > tolerance {
                return None;
            }
            return Some((exit as f32, exit as f32));
        }
        Some((enter as f32, exit as f32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_and_slabs_respect_direction_and_interval() {
        let bounds = Aabb {
            min: Vec3::ZERO,
            max: Vec3::ONE,
        };
        let ray = Ray::new(Vec3::new(3.0, 0.0, 0.5), Vec3::new(-2.0, -0.0, 0.0));
        assert_eq!(ray.at(1.5), Vec3::new(0.0, 0.0, 0.5));
        assert_eq!(bounds.intersect(&ray), Some((1.0, 1.5)));
        assert!(!bounds.hits(&ray, 0.99));
        assert!(bounds.hits(&ray, 1.0));
        assert!(!bounds.hits(&Ray::new(ray.origin, Vec3::X), 10.0));
        assert!(!bounds.hits(&Ray::new(Vec3::new(3.0, -0.1, 0.5), -Vec3::X), 10.0));
        assert!(Aabb::EMPTY.intersect(&ray).is_none());
        let tiny = f32::from_bits(1);
        let point = Aabb::from_point(Vec3::new(tiny, 0.0, 0.0));
        assert_eq!(
            point.intersect(&Ray::new(Vec3::ZERO, Vec3::X * tiny)),
            Some((1.0, 1.0))
        );
    }
}
