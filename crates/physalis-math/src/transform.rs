use crate::{Aabb, Mat4, Normal3, Point3, Ray, Vec3};

/// An invertible affine transform with a cached inverse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    matrix: Mat4,
    inverse: Mat4,
}

impl Transform {
    /// The identity transform.
    pub const IDENTITY: Self = Self {
        matrix: Mat4::IDENTITY,
        inverse: Mat4::IDENTITY,
    };

    /// Constructs a transform from a finite affine matrix with a representable inverse.
    #[must_use]
    pub fn from_matrix(matrix: Mat4) -> Option<Self> {
        if !matrix.is_finite() || matrix.row(3) != Mat4::IDENTITY.row(3) {
            return None;
        }
        let wide = matrix.as_dmat4();
        if wide.determinant() == 0.0 {
            return None;
        }
        let inverse = wide.inverse().as_mat4();
        inverse.is_finite().then_some(Self { matrix, inverse })
    }

    /// Creates a translation.
    ///
    /// # Panics
    ///
    /// Panics if the offset is non-finite.
    #[must_use]
    pub fn from_translation(offset: Vec3) -> Self {
        assert!(offset.is_finite());
        Self {
            matrix: Mat4::from_translation(offset),
            inverse: Mat4::from_translation(-offset),
        }
    }

    /// Creates a scale if all factors and their reciprocals are finite and nonzero.
    #[must_use]
    pub fn from_scale(scale: Vec3) -> Option<Self> {
        let reciprocal = scale.recip();
        (scale.is_finite() && reciprocal.is_finite()).then(|| Self {
            matrix: Mat4::from_scale(scale),
            inverse: Mat4::from_scale(reciprocal),
        })
    }

    /// Rotates around the positive X axis by a finite angle in radians.
    ///
    /// # Panics
    ///
    /// Panics if the angle is non-finite.
    #[must_use]
    pub fn from_rotation_x(angle: f32) -> Self {
        Self::rotation(Mat4::from_rotation_x(angle))
    }

    /// Rotates around the positive Y axis by a finite angle in radians.
    ///
    /// # Panics
    ///
    /// Panics if the angle is non-finite.
    #[must_use]
    pub fn from_rotation_y(angle: f32) -> Self {
        Self::rotation(Mat4::from_rotation_y(angle))
    }

    /// Rotates around the positive Z axis by a finite angle in radians.
    ///
    /// # Panics
    ///
    /// Panics if the angle is non-finite.
    #[must_use]
    pub fn from_rotation_z(angle: f32) -> Self {
        Self::rotation(Mat4::from_rotation_z(angle))
    }

    fn rotation(matrix: Mat4) -> Self {
        assert!(matrix.is_finite());
        Self {
            matrix,
            inverse: matrix.transpose(),
        }
    }

    /// Builds a right-handed world-to-view transform looking along local negative Z.
    ///
    /// Returns `None` for a degenerate or non-finite camera frame.
    #[must_use]
    pub fn look_at(position: Point3, target: Point3, up: Vec3) -> Option<Self> {
        let position = position.as_dvec3();
        let backward = (position - target.as_dvec3()).try_normalize()?;
        let right = up.as_dvec3().cross(backward).try_normalize()?;
        let up = backward.cross(right);
        let matrix = Mat4::from_cols(
            right.as_vec3().extend(0.0),
            up.as_vec3().extend(0.0),
            backward.as_vec3().extend(0.0),
            position.as_vec3().extend(1.0),
        );
        Some(Self::from_matrix(matrix)?.inverse())
    }

    /// Returns the forward matrix.
    #[must_use]
    pub const fn matrix(self) -> Mat4 {
        self.matrix
    }

    /// Swaps the forward and inverse mappings.
    #[must_use]
    pub const fn inverse(self) -> Self {
        Self {
            matrix: self.inverse,
            inverse: self.matrix,
        }
    }

    /// Transforms a position, including translation.
    #[must_use]
    pub fn transform_point(self, point: Point3) -> Point3 {
        self.matrix.transform_point3(point)
    }

    /// Transforms a direction.
    #[must_use]
    pub fn transform_vector(self, vector: Vec3) -> Vec3 {
        self.matrix.transform_vector3(vector)
    }

    /// Applies the inverse transpose to a normal. Normalize the result if needed.
    #[must_use]
    pub fn transform_normal(self, normal: Normal3) -> Normal3 {
        self.inverse.transpose().transform_vector3(normal)
    }

    /// Transforms a ray, preserving its parameterization and interval.
    #[must_use]
    pub fn transform_ray(self, ray: Ray) -> Ray {
        Ray::with_interval(
            self.transform_point(ray.origin),
            self.transform_vector(ray.direction),
            ray.tmin,
            ray.tmax,
        )
    }

    /// Bounds all eight transformed corners of the box.
    #[must_use]
    pub fn transform_aabb(self, bounds: Aabb) -> Aabb {
        if bounds.is_empty() {
            return Aabb::EMPTY;
        }
        let mut result = Aabb::EMPTY;
        for x in [bounds.min.x, bounds.max.x] {
            for y in [bounds.min.y, bounds.max.y] {
                for z in [bounds.min.z, bounds.max.z] {
                    result.expand_point(self.transform_point(Vec3::new(x, y, z)));
                }
            }
        }
        result
    }
}

/// A right-handed orthonormal basis with its local Z axis aligned to a normal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Onb {
    x: Vec3,
    y: Vec3,
    z: Normal3,
}

impl Onb {
    /// Builds a basis from a finite unit normal using Duff et al. (2017).
    #[must_use]
    pub fn from_normal(normal: Normal3) -> Self {
        let sign = 1.0_f32.copysign(normal.z);
        let a = -1.0 / (sign + normal.z);
        let b = normal.x * normal.y * a;
        Self {
            x: Vec3::new(
                1.0 + sign * normal.x * normal.x * a,
                sign * b,
                -sign * normal.x,
            ),
            y: Vec3::new(b, sign + normal.y * normal.y * a, -normal.y),
            z: normal,
        }
    }

    /// Expresses a world-space vector in the basis.
    #[must_use]
    pub fn to_local(self, world: Vec3) -> Vec3 {
        Vec3::new(self.x.dot(world), self.y.dot(world), self.z.dot(world))
    }

    /// Expresses a local vector in world space.
    #[must_use]
    pub fn to_world(self, local: Vec3) -> Vec3 {
        self.x * local.x + self.y * local.y + self.z * local.z
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duff_basis_is_orthonormal_at_both_poles_and_off_axis() {
        for normal in [
            Vec3::Z,
            -Vec3::Z,
            Vec3::new(0.0003, -0.00012, -1.0),
            Vec3::new(1.0, 2.0, 0.3),
            Vec3::NEG_X,
        ] {
            let normal = normal.normalize();
            let basis = Onb::from_normal(normal);
            assert_eq!(basis.to_world(Vec3::Z), normal);
            let x = basis.to_world(Vec3::X);
            let y = basis.to_world(Vec3::Y);
            assert!(x.cross(y).abs_diff_eq(normal, 2e-7));
            assert!((x.length() - 1.0).abs() < 2e-7);
            assert!((y.length() - 1.0).abs() < 2e-7);
            assert!(x.dot(y).abs() < 2e-7);
            let v = Vec3::new(0.63, -0.4, 0.8);
            assert!(basis.to_world(basis.to_local(v)).abs_diff_eq(v, 3e-7));
        }
    }

    #[test]
    fn affine_transforms_preserve_ray_parameters_and_transform_normals() {
        let scale = Transform::from_scale(Vec3::new(2.0, 3.0, -4.0)).unwrap();
        let normal = scale.transform_normal(Vec3::new(1.0, 1.0, 0.0));
        let tangent = scale.transform_vector(Vec3::new(1.0, -1.0, 0.0));
        assert!(normal.dot(tangent).abs() < 1e-7);
        let ray = Ray::with_interval(Vec3::X, Vec3::ONE, 0.25, 2.0);
        let transformed = scale.transform_ray(ray);
        assert_eq!(transformed.at(0.5), scale.transform_point(ray.at(0.5)));
        assert_eq!((transformed.tmin, transformed.tmax), (0.25, 2.0));
        assert!(Transform::from_scale(Vec3::ZERO).is_none());

        let bounds = Aabb {
            min: Vec3::ZERO,
            max: Vec3::ONE,
        };
        let scaled = scale.transform_aabb(bounds);
        assert_eq!(scaled.min, Vec3::new(0.0, 0.0, -4.0));
        assert_eq!(scaled.max, Vec3::new(2.0, 3.0, 0.0));
        let rotation = Transform::from_rotation_z(core::f32::consts::FRAC_PI_4);
        let rotated = rotation.transform_aabb(bounds);
        assert!(
            rotated
                .min
                .abs_diff_eq(Vec3::new(-0.5_f32.sqrt(), 0.0, 0.0), 1e-7)
        );
        assert!(
            rotated
                .max
                .abs_diff_eq(Vec3::new(0.5_f32.sqrt(), 2.0_f32.sqrt(), 1.0), 1e-7)
        );
        assert!(rotation.transform_aabb(Aabb::EMPTY).is_empty());
    }
}
