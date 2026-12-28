use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

use physalis_math::{Onb, Point3, Ray, Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// A right-handed perspective camera with an optional thin lens.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    /// Optical center of the camera.
    pub position: Point3,
    /// Point along the viewing axis.
    pub target: Point3,
    /// Up direction used to orient the camera frame.
    pub up: Vec3,
    /// Vertical field of view in degrees, between zero and 180.
    pub vertical_fov: f32,
    /// Width divided by height of the view.
    pub aspect_ratio: f32,
    /// Radius of the lens. Zero or omission selects a pinhole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aperture_radius: Option<f32>,
    /// Distance along the viewing axis of the focus plane. Defaults to the target distance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_distance: Option<f32>,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            position: Vec3::Z,
            target: Vec3::ZERO,
            up: Vec3::Y,
            vertical_fov: 45.0,
            aspect_ratio: 1.0,
            aperture_radius: None,
            focus_distance: None,
        }
    }
}

impl Camera {
    /// Checks the camera frame, projection, and optional lens parameters.
    ///
    /// # Errors
    ///
    /// Returns an error for non-finite parameters or invalid camera geometry.
    pub fn validate(self) -> Result<(), &'static str> {
        if !self.position.is_finite()
            || !self.target.is_finite()
            || !self.up.is_finite()
            || !self.vertical_fov.is_finite()
            || !self.aspect_ratio.is_finite()
            || self
                .aperture_radius
                .is_some_and(|radius| !radius.is_finite())
            || self
                .focus_distance
                .is_some_and(|distance| !distance.is_finite())
        {
            return Err("camera parameters must contain only finite floats");
        }
        if self.vertical_fov <= 0.0
            || self.vertical_fov >= 180.0
            || self.aspect_ratio <= 0.0
            || self.aperture_radius.is_some_and(|radius| radius < 0.0)
            || self.focus_distance.is_some_and(|distance| distance <= 0.0)
            || self.frame().is_none()
        {
            return Err("invalid camera frame or projection parameters");
        }
        Ok(())
    }

    fn frame(self) -> Option<(Vec3, Vec3, Vec3)> {
        let frame = Onb::look_at(self.position, self.target, self.up)?;
        Some((
            frame.to_world(Vec3::NEG_Z),
            frame.to_world(Vec3::X),
            frame.to_world(Vec3::Y),
        ))
    }

    /// Generates a normalized ray through a subpixel position in a top-left-origin raster.
    ///
    /// The pixel and lens samples use the unit square. The stored aspect ratio
    /// sets the projection, and the raster dimensions map the pixel to that projection.
    ///
    /// # Panics
    ///
    /// Panics if the raster is empty or the camera frame is degenerate.
    #[must_use]
    pub fn generate_ray(
        &self,
        pixel_x: u32,
        pixel_y: u32,
        width: u32,
        height: u32,
        pixel_sample: [f32; 2],
        lens_sample: [f32; 2],
    ) -> Ray {
        assert!(width > 0 && height > 0, "camera raster must be nonempty");
        let (forward, right, up) = self
            .frame()
            .expect("camera frame must have independent axes");
        let x = 2.0 * (pixel_x as f64 + f64::from(pixel_sample[0])) / f64::from(width) - 1.0;
        let y = 1.0 - 2.0 * (pixel_y as f64 + f64::from(pixel_sample[1])) / f64::from(height);
        let half_height = (f64::from(self.vertical_fov).to_radians() * 0.5).tan();
        let forward = forward.as_dvec3();
        let right = right.as_dvec3();
        let up = up.as_dvec3();
        let direction = forward
            + right * (x * half_height * f64::from(self.aspect_ratio))
            + up * (y * half_height);
        let aperture = self.aperture_radius.unwrap_or(0.0);
        if aperture == 0.0 {
            return Ray::new(self.position, direction.normalize().as_vec3());
        }
        let focus_distance = self.focus_distance.map_or_else(
            || (self.target.as_dvec3() - self.position.as_dvec3()).length(),
            f64::from,
        );
        let disk = concentric_disk(lens_sample) * aperture;
        let offset = right * f64::from(disk.x) + up * f64::from(disk.y);
        let origin = (self.position.as_dvec3() + offset).as_vec3();
        let focal_offset = direction * focus_distance;
        Ray::new(
            origin,
            (self.position.as_dvec3() - origin.as_dvec3() + focal_offset)
                .normalize()
                .as_vec3(),
        )
    }
}

fn concentric_disk(sample: [f32; 2]) -> Vec2 {
    let [x, y] = sample.map(|value| 2.0 * value - 1.0);
    if x == 0.0 && y == 0.0 {
        return Vec2::ZERO;
    }
    let (radius, angle) = if x.abs() > y.abs() {
        (x, FRAC_PI_4 * y / x)
    } else {
        (y, FRAC_PI_2 - FRAC_PI_4 * x / y)
    };
    Vec2::from_angle(angle) * radius
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_rejects_parallel_and_antiparallel_up() {
        let target = Vec3::new(1.0, 3.0, 5.0);
        for up in [target, -target] {
            let camera = Camera {
                position: Vec3::ZERO,
                target,
                up,
                ..Camera::default()
            };
            assert!(camera.validate().is_err());
        }
    }

    #[test]
    fn camera_center_and_corner_reproduce_projection() {
        let camera = Camera {
            vertical_fov: 90.0,
            aspect_ratio: 2.0,
            ..Camera::default()
        };
        let center = camera.generate_ray(1, 0, 3, 1, [0.5; 2], [0.0; 2]);
        assert_eq!(center.origin, camera.position);
        assert_eq!(center.direction, Vec3::NEG_Z);
        let corner = camera.generate_ray(0, 0, 3, 1, [0.0; 2], [0.0; 2]);
        assert!(
            corner
                .direction
                .abs_diff_eq(Vec3::new(-2.0, 1.0, -1.0).normalize(), 1e-7)
        );
    }

    #[test]
    fn thin_lens_rays_converge_at_the_focus_plane() {
        let camera = Camera {
            aperture_radius: Some(0.25),
            focus_distance: Some(3.0),
            ..Camera::default()
        };
        let center = camera.generate_ray(0, 0, 2, 2, [0.25, 0.3], [0.5; 2]);
        let offset = camera.generate_ray(0, 0, 2, 2, [0.25, 0.3], [0.9, 0.1]);
        assert_ne!(center.origin, offset.origin);
        assert!(
            center
                .at(-3.0 / center.direction.z)
                .abs_diff_eq(offset.at(-3.0 / offset.direction.z), 3e-7)
        );
    }
}
