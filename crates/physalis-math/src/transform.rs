use glam::{DMat3, DMat4, DVec4};

use crate::{Aabb, DVec3, Mat4, Normal3, Point3, Ray, Vec3};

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
        let linear_inverse = invert_linear(DMat3::from_mat4(wide))?;
        let translation = -(linear_inverse * wide.w_axis.truncate());
        let inverse = DMat4::from_mat3_translation(linear_inverse, translation).as_mat4();
        if !inverse.is_finite() {
            return None;
        }
        let wide_inverse = inverse.as_dmat4();
        // Rounding the inverse to f32 can make its linear block singular.
        invert_linear(DMat3::from_mat4(wide_inverse))?;
        // Check both products with the stored inverse. Each entry's roundoff
        // allowance scales with the magnitude of the terms in its dot product.
        for (left, right) in [(wide, wide_inverse), (wide_inverse, wide)] {
            let residual = (left * right - DMat4::IDENTITY).abs();
            let magnitudes = left.abs() * right.abs();
            let tolerance = 8.0 * f64::from(f32::EPSILON);
            if !(0..4).all(|column| {
                let bound = magnitudes.col(column).max(DVec4::ONE) * tolerance;
                residual.col(column).cmple(bound).all()
            }) {
                return None;
            }
        }
        Some(Self { matrix, inverse })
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
        if !scale.is_finite() || !reciprocal.is_finite() {
            return None;
        }
        Some(Self {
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
        let basis = Onb::look_at(position, target, up)?;
        let matrix = Mat4::from_cols(
            basis.x.extend(0.0),
            basis.y.extend(0.0),
            basis.z.extend(0.0),
            position.extend(1.0),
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

fn invert_linear(linear: DMat3) -> Option<DMat3> {
    // Equilibrate the columns so different axis scales do not look like
    // near-linear dependence.
    let scale = DVec3::new(
        linear.x_axis.length(),
        linear.y_axis.length(),
        linear.z_axis.length(),
    );
    if scale.min_element() == 0.0 {
        return None;
    }
    let normalizer = DMat3::from_diagonal(scale.recip());
    let normalized = linear * normalizer;
    if normalized.determinant() == 0.0 {
        return None;
    }
    let inverse = normalizer * normalized.inverse();
    let residual = (linear * inverse - DMat3::IDENTITY).abs();
    let rounding = (linear.abs() * inverse.abs()) * (8.0 * f64::EPSILON);
    let error = residual + rounding;
    // A residual with infinity norm below one certifies invertibility.
    // Bounding each entry by 1/4 keeps every row sum below one.
    if !error.is_finite()
        || error
            .x_axis
            .max(error.y_axis)
            .max(error.z_axis)
            .max_element()
            >= 0.25
    {
        return None;
    }
    Some(inverse)
}

/// A right-handed orthonormal basis with its local Z axis aligned to a normal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Onb {
    x: Vec3,
    y: Vec3,
    z: Normal3,
}

impl Onb {
    /// Builds a right-handed view basis with local negative Z pointing toward the target.
    ///
    /// Returns `None` for non-finite, zero-length, or nearly collinear view and up vectors.
    #[must_use]
    pub fn look_at(position: Point3, target: Point3, up: Vec3) -> Option<Self> {
        let backward = position.as_dvec3() - target.as_dvec3();
        let up = up.as_dvec3();
        let right = up.cross(backward);
        let scale = up.length_squared() * backward.length_squared();
        // This compares the squared sine of the angle to an angular tolerance.
        let epsilon = f64::from(f32::EPSILON);
        if !scale.is_finite() || right.length_squared() <= scale * epsilon * epsilon {
            return None;
        }
        let backward = backward.normalize();
        let right = right.normalize();
        Some(Self {
            x: right.as_vec3(),
            y: backward.cross(right).as_vec3(),
            z: backward.as_vec3(),
        })
    }

    /// Builds a right-handed basis from a normal using Duff et al. (2017).
    /// A zero or non-finite normal uses +Z.
    #[must_use]
    pub fn from_normal(normal: Normal3) -> Self {
        let normal = if (normal.length_squared() - 1.0).abs() <= 2.0 * f32::EPSILON {
            normal
        } else {
            normal
                .as_dvec3()
                .try_normalize()
                .unwrap_or(DVec3::Z)
                .as_vec3()
        };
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

    /// Builds a right-handed frame using the projection of the tangent onto the normal plane.
    ///
    /// A zero, non-finite, or nearly parallel tangent falls back to [Self::from_normal].
    /// A zero or non-finite normal uses +Z.
    #[must_use]
    pub fn from_normal_and_tangent(normal: Normal3, tangent: Vec3) -> Self {
        let normal = normal.as_dvec3().try_normalize().unwrap_or(DVec3::Z);
        let tangent = tangent.as_dvec3();
        let projected = tangent - normal * normal.dot(tangent);
        if !projected.is_finite()
            || projected.length_squared()
                <= tangent.length_squared() * f64::from(f32::EPSILON).powi(2)
        {
            return Self::from_normal(normal.as_vec3());
        }
        let x = projected.normalize();
        let y = normal.cross(x).normalize();
        Self {
            x: y.cross(normal).as_vec3(),
            y: y.as_vec3(),
            z: normal.as_vec3(),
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
    fn near_unit_normals_produce_orthonormal_fallbacks() {
        let normal = Vec3::new(1.00009, 0.0, 0.0);
        for tangent in [Vec3::ZERO, Vec3::X, Vec3::splat(f32::INFINITY)] {
            let frame = Onb::from_normal_and_tangent(normal, tangent);
            let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| frame.to_world(axis));
            for axis in [x, y, z] {
                assert!((axis.length() - 1.0).abs() < 1e-6);
            }
            for dot in [x.dot(y), y.dot(z), z.dot(x)] {
                assert!(dot.abs() < 1e-6);
            }
            assert!((x.cross(y).dot(z) - 1.0).abs() < 1e-6);
            assert_eq!(frame, Onb::from_normal(normal));
        }
    }

    #[test]
    fn tangent_frames_are_orthonormal_and_fall_back_safely() {
        let normal = Vec3::new(1.0, -2.0, 3.0).normalize();
        for tangent in [
            Vec3::X,
            Vec3::new(2e30, 3e30, -1e30),
            Vec3::new(1e-38, -2e-39, 3e-39),
            Vec3::ZERO,
            normal,
            -normal,
            normal + Vec3::X * (0.5 * f32::EPSILON),
            Vec3::new(f32::NAN, 0.0, 1.0),
            Vec3::splat(f32::INFINITY),
        ] {
            let frame = Onb::from_normal_and_tangent(normal, tangent);
            let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| frame.to_world(axis));
            assert!(z.abs_diff_eq(normal, 2e-7));
            for axis in [x, y, z] {
                assert!((axis.length() - 1.0).abs() < 2e-7);
            }
            assert!(x.cross(y).abs_diff_eq(z, 2e-7));
            assert!(x.dot(y).abs() < 2e-7 && x.dot(z).abs() < 2e-7 && y.dot(z).abs() < 2e-7);
        }
        for tangent in [Vec3::ZERO, normal, -normal, Vec3::splat(f32::NAN)] {
            let fallback = Onb::from_normal_and_tangent(normal, tangent);
            let reference = Onb::from_normal(normal);
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                assert!(
                    fallback
                        .to_world(axis)
                        .abs_diff_eq(reference.to_world(axis), 1e-6)
                );
            }
        }
        assert_eq!(
            Onb::from_normal_and_tangent(Vec3::Z, Vec3::Y).to_world(Vec3::X),
            Vec3::Y
        );
    }

    #[test]
    fn orthogonal_columns_with_different_scales_are_invertible() {
        let matrix = Mat4::from_cols(
            Vec3::new(0.625, 0.875, 0.0).extend(0.0),
            Vec3::new(-28.0, 20.0, 0.0).extend(0.0),
            Mat4::IDENTITY.z_axis,
            Mat4::IDENTITY.w_axis,
        );
        assert_eq!(matrix.as_dmat4().determinant(), 37.0);
        let transform = Transform::from_matrix(matrix).unwrap();
        let point = Vec3::new(0.25, -0.5, 2.0);
        assert!(
            transform
                .inverse()
                .transform_point(transform.transform_point(point))
                .abs_diff_eq(point, 2e-6)
        );
    }

    #[test]
    fn inverse_that_becomes_singular_after_rounding_is_rejected() {
        let matrix = Mat4::from_cols(
            Vec3::new(1.2, 1.5, 0.0).extend(0.0),
            Vec3::new(1.2, 1.5000001, 0.0).extend(0.0),
            Mat4::IDENTITY.z_axis,
            Mat4::IDENTITY.w_axis,
        );
        assert!(invert_linear(DMat3::from_mat4(matrix.as_dmat4())).is_some());
        assert!(Transform::from_matrix(matrix).is_none());
    }

    #[test]
    fn singular_matrix_with_repeated_non_integer_columns_is_rejected() {
        let a = Vec3::new(0.1, 0.1, 0.2).extend(0.0);
        let b = Vec3::new(0.3, 0.2, 0.1).extend(0.0);
        let matrix = Mat4::from_cols(a, a, b, Mat4::IDENTITY.w_axis);
        assert!(Transform::from_matrix(matrix).is_none());

        let matrix = Mat4::from_translation(Vec3::new(100_000.0, -300_000.0, 0.0))
            * Mat4::from_rotation_z(0.7)
            * Mat4::from_scale(Vec3::new(0.1, 3.0, 2.0));
        assert!(Transform::from_matrix(matrix).is_some());
    }

    #[test]
    fn look_at_rejects_parallel_and_antiparallel_up() {
        let target = Vec3::new(1.0, 3.0, 5.0);
        for up in [target, -target] {
            assert!(Transform::look_at(Vec3::ZERO, target, up).is_none());
        }
    }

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
