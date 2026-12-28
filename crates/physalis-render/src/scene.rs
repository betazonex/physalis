use physalis_bsdf::OpenPbrBsdf;
use physalis_math::{Onb, Rgb};
use physalis_scene::{Bvh, Camera, EnvironmentMap, Light, Scene, TriangleMesh};

use crate::RenderError;

/// A scene with world-space acceleration structures and precomputed BSDFs.
///
/// Explicit area lights are intersectable emitters. Their geometry blocks
/// shadow rays and terminates paths on either side, even when only one side emits.
pub struct CompiledScene {
    pub(crate) geometry: Bvh,
    pub(crate) emitters: Bvh,
    pub(crate) materials: Vec<OpenPbrBsdf>,
    pub(crate) camera: Camera,
    pub(crate) environment: EnvironmentMap,
    pub(crate) lights: Vec<Light>,
    pub(crate) analytic_lights: Vec<usize>,
    pub(crate) sample_environment: bool,
}

impl CompiledScene {
    /// Builds the acceleration structures and the materials used by the integrator.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid camera, mesh, material, or emitter.
    pub fn new(scene: Scene) -> Result<Self, RenderError> {
        let camera = scene.camera;
        if Onb::look_at(camera.position, camera.target, camera.up).is_none()
            || !(0.0 < camera.vertical_fov && camera.vertical_fov < 180.0)
            || !positive(camera.aspect_ratio)
            || camera
                .aperture_radius
                .is_some_and(|radius| !radius.is_finite() || radius < 0.0)
            || camera
                .focus_distance
                .is_some_and(|distance| !positive(distance))
        {
            return Err(RenderError::Invalid("invalid camera frame or projection"));
        }
        for mesh in &scene.meshes {
            if mesh.material_index >= scene.materials.len() {
                return Err(RenderError::Invalid("mesh material index is out of bounds"));
            }
        }
        let geometry = scene.build_bvh()?;
        let mut area_meshes = Vec::new();
        let mut analytic_lights = Vec::new();
        for (index, light) in scene.lights.iter().enumerate() {
            if matches!(light, Light::Point(_) | Light::Directional(_)) {
                analytic_lights.push(index);
            }
            let valid = match *light {
                Light::Point(light) => light.position.is_finite() && valid_color(light.intensity),
                Light::Directional(light) => {
                    light.direction.as_dvec3().try_normalize().is_some()
                        && valid_color(light.radiance)
                }
                Light::TriangleArea(light) => {
                    let [a, b, c] = light.vertices.map(|v| v.as_dvec3());
                    area_meshes.push(TriangleMesh {
                        positions: light.vertices.to_vec(),
                        normals: None,
                        uvs: None,
                        indices: vec![[0, 1, 2]],
                        material_index: index,
                    });
                    (b - a).cross(c - a).length_squared() > 0.0 && valid_color(light.radiance)
                }
            };
            if !valid {
                return Err(RenderError::Invalid("invalid light geometry or radiance"));
            }
        }
        let emitters = Bvh::build(&area_meshes)?;
        let sample_environment = match &scene.environment {
            EnvironmentMap::Uniform(color) => {
                if !valid_color(*color) {
                    return Err(RenderError::Invalid("invalid environment radiance"));
                }
                *color != Rgb::ZERO
            }
            EnvironmentMap::Image(image) => image.pixels().iter().any(|&color| color != Rgb::ZERO),
        };
        let materials = scene
            .materials
            .iter()
            .map(OpenPbrBsdf::new)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            geometry,
            emitters,
            materials,
            camera,
            environment: scene.environment,
            lights: scene.lights,
            analytic_lights,
            sample_environment,
        })
    }

    pub(crate) fn emitter_count(&self) -> usize {
        self.lights.len() + usize::from(self.sample_environment)
    }
}

fn positive(value: f32) -> bool {
    value.is_finite() && value > 0.0
}

fn valid_color(color: Rgb) -> bool {
    color.is_finite() && color == color.clamped_non_negative()
}
