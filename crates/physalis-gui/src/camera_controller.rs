use physalis_math::Mat4;
use physalis_scene::Camera;

pub(crate) struct CameraController {
    current: Camera,
    home: Camera,
}

impl CameraController {
    pub(crate) fn new(camera: Camera) -> Self {
        Self {
            current: camera,
            home: camera,
        }
    }

    pub(crate) fn camera(&self) -> Camera {
        self.current
    }

    pub(crate) fn sync_resolution(&mut self, width: u32, height: u32) -> bool {
        if width == 0 || height == 0 {
            return false;
        }
        let camera = Camera {
            aspect_ratio: width as f32 / height as f32,
            ..self.current
        };
        self.apply(camera)
    }

    pub(crate) fn reset(&mut self) -> bool {
        self.apply(Camera {
            aspect_ratio: self.current.aspect_ratio,
            ..self.home
        })
    }

    pub(crate) fn orbit(&mut self, yaw: f32, pitch: f32) -> bool {
        if !yaw.is_finite() || !pitch.is_finite() || (yaw == 0.0 && pitch == 0.0) {
            return false;
        }
        let camera = self.current;
        let up = camera.up.normalize();
        let offset = camera.position - camera.target;
        let yawed = Mat4::from_axis_angle(up, yaw).transform_vector3(offset);
        let elevation = yawed.normalize().dot(up).clamp(-1.0, 1.0).asin();
        // Keep the view direction away from the pole where the right axis vanishes.
        let limit = std::f32::consts::FRAC_PI_2 - 0.01;
        let pitch = (elevation + pitch).clamp(-limit, limit) - elevation;
        let right = up.cross(yawed).normalize();
        self.apply(Camera {
            position: camera.target + Mat4::from_axis_angle(right, -pitch).transform_vector3(yawed),
            ..camera
        })
    }

    pub(crate) fn pan(&mut self, dx: f32, dy: f32) -> bool {
        let camera = self.current;
        let offset = camera.position - camera.target;
        let back = offset.normalize();
        let right = camera.up.cross(back).normalize();
        let up = back.cross(right);
        // Deltas are fractions of the viewport height.
        let height = 2.0 * offset.length() * (0.5 * camera.vertical_fov.to_radians()).tan();
        let translation = (up * dy - right * dx) * height;
        self.apply(Camera {
            position: camera.position + translation,
            target: camera.target + translation,
            ..camera
        })
    }

    pub(crate) fn dolly(&mut self, stops: f32) -> bool {
        if !stops.is_finite() || stops == 0.0 {
            return false;
        }
        let camera = self.current;
        let offset = camera.position - camera.target;
        let distance = offset.length();
        let home_distance = (self.home.position - self.home.target).length();
        let next = (distance * (-stops).exp2()).clamp(home_distance * 0.01, home_distance * 100.0);
        self.apply(Camera {
            position: camera.target + (next / distance) * offset,
            ..camera
        })
    }

    fn apply(&mut self, camera: Camera) -> bool {
        if camera != self.current && camera.validate().is_ok() {
            self.current = camera;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use physalis_math::Vec3;

    #[test]
    fn orbit_pan_dolly_and_reset_preserve_a_valid_camera() {
        let home = Camera {
            position: Vec3::new(0.0, 0.7, 3.4),
            ..Camera::default()
        };
        let mut controller = CameraController::new(home);
        assert!(controller.orbit(0.5, 100.0));
        let orbited = controller.camera();
        assert_eq!(orbited.target, home.target);
        assert!((orbited.position.length() - home.position.length()).abs() < 1e-5);
        assert!(orbited.validate().is_ok());

        assert!(controller.pan(0.2, -0.3));
        let panned = controller.camera();
        let translation = panned.target - orbited.target;
        assert!(translation.length() > 0.0);
        assert!((panned.position - orbited.position).abs_diff_eq(translation, 1e-6));
        assert!(panned.validate().is_ok());

        assert!(controller.dolly(1.0));
        let dollied = controller.camera();
        assert_eq!(dollied.target, panned.target);
        assert!(
            (dollied.position.distance(dollied.target) * 2.0 - home.position.length()).abs() < 1e-5
        );
        assert!(dollied.validate().is_ok());

        assert!(controller.dolly(1_000.0));
        assert!(controller.camera().validate().is_ok());
        assert!(controller.reset());
        assert_eq!(controller.camera(), home);
    }

    #[test]
    fn aspect_tracks_resolution_and_reset_preserves_it() {
        let mut controller = CameraController::new(Camera::default());
        assert!(controller.sync_resolution(800, 400));
        assert_eq!(controller.camera().aspect_ratio, 2.0);
        controller.orbit(1.0, 0.0);
        assert!(controller.reset());
        assert_eq!(
            controller.camera(),
            Camera {
                aspect_ratio: 2.0,
                ..Camera::default()
            }
        );
        assert!(!controller.sync_resolution(800, 0));
        assert!(!controller.orbit(f32::NAN, 0.0));
        assert!(!controller.pan(f32::INFINITY, 0.0));
        assert!(!controller.dolly(f32::NAN));
        assert_eq!(controller.camera().aspect_ratio, 2.0);
        assert!(controller.camera().validate().is_ok());
    }
}
