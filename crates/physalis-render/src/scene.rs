use std::sync::Arc;

use physalis_bsdf::{BsdfOptions, OpenPbrBsdf, OpenPbrParams};
use physalis_math::Rgb;
use physalis_scene::{Bvh, Camera, EnvironmentMap, Light, Scene, TriangleMesh};

use crate::RenderError;

/// A scene with world-space acceleration structures and precomputed BSDFs.
///
/// Explicit area lights are intersectable emitters. Their geometry blocks
/// shadow rays and terminates paths on either side, even when only one side emits.
#[derive(Clone)]
pub struct CompiledScene {
    pub(crate) geometry: Arc<Bvh>,
    pub(crate) emitters: Arc<Bvh>,
    pub(crate) materials: Vec<Arc<OpenPbrBsdf>>,
    pub(crate) has_anisotropic_materials: bool,
    pub(crate) camera: Camera,
    pub(crate) environment: Arc<EnvironmentMap>,
    pub(crate) lights: Arc<Vec<Light>>,
    pub(crate) analytic_lights: Arc<Vec<usize>>,
    pub(crate) sample_environment: bool,
}

impl CompiledScene {
    /// Builds the acceleration structures and the materials used by the integrator.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid camera, mesh, material, or emitter.
    pub fn new(scene: Scene) -> Result<Self, RenderError> {
        Self::new_with_options(scene, BsdfOptions::default())
    }

    /// Builds a scene with the given options for every material.
    ///
    /// # Errors
    ///
    /// Returns the same scene validation errors as [Self::new].
    pub fn new_with_options(scene: Scene, options: BsdfOptions) -> Result<Self, RenderError> {
        let camera = scene.camera;
        camera.validate().map_err(RenderError::Invalid)?;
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
                        tangents: None,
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
        let sample_environment = samples_environment(&scene.environment)?;
        let materials = scene
            .materials
            .iter()
            .map(|params| OpenPbrBsdf::new_with_options(params, options).map(Arc::new))
            .collect::<Result<Vec<_>, _>>()?;
        let has_anisotropic_materials = materials.iter().any(|bsdf| bsdf.is_anisotropic());
        Ok(Self {
            geometry: Arc::new(geometry),
            emitters: Arc::new(emitters),
            materials,
            has_anisotropic_materials,
            camera,
            environment: Arc::new(scene.environment),
            lights: Arc::new(scene.lights),
            analytic_lights: Arc::new(analytic_lights),
            sample_environment,
        })
    }

    /// Compiles a scene while leaving the source available for further edits.
    ///
    /// # Errors
    ///
    /// Returns the same scene validation errors as [Self::new].
    pub fn from_scene(scene: &Scene) -> Result<Self, RenderError> {
        Self::new(scene.clone())
    }

    /// Returns the compiled BSDF used by the integrator for a material index.
    #[must_use]
    pub fn material_bsdf(&self, index: usize) -> Option<&Arc<OpenPbrBsdf>> {
        self.materials.get(index)
    }

    /// Replaces one material using the default BSDF options.
    ///
    /// # Errors
    ///
    /// Returns an error for an out-of-bounds index or invalid parameters.
    pub fn update_material(
        &mut self,
        index: usize,
        params: &OpenPbrParams,
    ) -> Result<(), RenderError> {
        self.update_material_with_options(index, params, BsdfOptions::default())
    }

    /// Recompiles one material with the given options and retains the existing BVHs.
    ///
    /// # Errors
    ///
    /// Returns an error for an out-of-bounds index or invalid parameters.
    pub fn update_material_with_options(
        &mut self,
        index: usize,
        params: &OpenPbrParams,
        options: BsdfOptions,
    ) -> Result<(), RenderError> {
        let material = self.material_slot(index)?;
        *material = Arc::new(OpenPbrBsdf::new_with_options(params, options)?);
        self.refresh_anisotropic_materials();
        Ok(())
    }

    /// Replaces one material with an already compiled BSDF.
    ///
    /// # Errors
    ///
    /// Returns an error for an out-of-bounds index.
    pub fn update_material_bsdf(
        &mut self,
        index: usize,
        bsdf: impl Into<Arc<OpenPbrBsdf>>,
    ) -> Result<(), RenderError> {
        *self.material_slot(index)? = bsdf.into();
        self.refresh_anisotropic_materials();
        Ok(())
    }

    fn refresh_anisotropic_materials(&mut self) {
        self.has_anisotropic_materials = self.materials.iter().any(|bsdf| bsdf.is_anisotropic());
    }

    fn material_slot(&mut self, index: usize) -> Result<&mut Arc<OpenPbrBsdf>, RenderError> {
        self.materials
            .get_mut(index)
            .ok_or(RenderError::Invalid("material index is out of bounds"))
    }

    /// Replaces the camera after validating it.
    ///
    /// # Errors
    ///
    /// Returns an error if the camera is invalid.
    pub fn set_camera(&mut self, camera: Camera) -> Result<(), RenderError> {
        camera.validate().map_err(RenderError::Invalid)?;
        self.camera = camera;
        Ok(())
    }

    /// Replaces the environment and its sampling distribution, retaining the BVHs.
    ///
    /// Image environments already carry the CDF built when their pixels were supplied.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid radiance.
    pub fn set_environment(&mut self, environment: EnvironmentMap) -> Result<(), RenderError> {
        self.sample_environment = samples_environment(&environment)?;
        self.environment = Arc::new(environment);
        Ok(())
    }

    pub(crate) fn emitter_count(&self) -> usize {
        self.lights.len() + usize::from(self.sample_environment)
    }
}

fn samples_environment(environment: &EnvironmentMap) -> Result<bool, RenderError> {
    match environment {
        EnvironmentMap::Uniform(color) if !valid_color(*color) => {
            Err(RenderError::Invalid("invalid environment radiance"))
        }
        EnvironmentMap::Uniform(color) => Ok(*color != Rgb::ZERO),
        EnvironmentMap::Image(image) => Ok(image.pixels().iter().any(|&color| color != Rgb::ZERO)),
    }
}

fn valid_color(color: Rgb) -> bool {
    color.is_finite() && color == color.clamped_non_negative()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RenderConfig, render};
    use physalis_math::Vec3;
    use physalis_scene::presets::{self, Preset};

    #[test]
    fn incremental_updates_track_anisotropic_shading() {
        let mut source = presets::scene(Preset::FurnaceDiffuse, 1.0).unwrap();
        source.materials[0] = OpenPbrParams::default();
        let mut compiled = CompiledScene::from_scene(&source).unwrap();
        assert!(!compiled.has_anisotropic_materials);
        source.materials[0].specular_roughness_anisotropy = 0.8;
        compiled.update_material(0, &source.materials[0]).unwrap();
        assert!(compiled.has_anisotropic_materials);
        assert!(
            CompiledScene::new(source)
                .unwrap()
                .has_anisotropic_materials
        );
        compiled
            .update_material_bsdf(
                0,
                Arc::new(OpenPbrBsdf::new(&OpenPbrParams::default()).unwrap()),
            )
            .unwrap();
        assert!(!compiled.has_anisotropic_materials);
    }

    #[test]
    fn incremental_updates_match_recompiling_the_scene() {
        let mut source = presets::scene(Preset::FurnaceDiffuse, 1.0).unwrap();
        let mut compiled = CompiledScene::from_scene(&source).unwrap();
        let config = RenderConfig {
            width: 12,
            height: 12,
            spp: 2,
            ..RenderConfig::default()
        };
        let initial = render(&compiled, &config).unwrap();
        source.materials[0] = Preset::FurnaceConductor.material();
        source.camera.position += Vec3::new(0.4, 0.2, 0.4);
        source.environment = EnvironmentMap::from_pixels(2, 1, vec![Rgb::ZERO, Rgb::ONE]).unwrap();

        compiled.update_material(0, &source.materials[0]).unwrap();
        compiled.set_camera(source.camera).unwrap();
        compiled
            .set_environment(source.environment.clone())
            .unwrap();
        let updated = render(&compiled, &config).unwrap();
        assert_ne!(initial, updated);
        assert_eq!(
            updated,
            render(&CompiledScene::from_scene(&source).unwrap(), &config).unwrap()
        );

        let invalid_material = OpenPbrParams {
            specular_roughness: f32::NAN,
            ..OpenPbrParams::default()
        };
        assert!(matches!(
            compiled.update_material(0, &invalid_material),
            Err(RenderError::Material(_))
        ));
        assert!(matches!(
            compiled.update_material(1, &source.materials[0]),
            Err(RenderError::Invalid(_))
        ));
        assert!(
            compiled
                .set_camera(Camera {
                    aspect_ratio: 0.0,
                    ..source.camera
                })
                .is_err()
        );
        assert!(
            compiled
                .set_environment(EnvironmentMap::Uniform(Rgb::new(-1.0, 0.0, 0.0)))
                .is_err()
        );
        assert_eq!(updated, render(&compiled, &config).unwrap());

        let options = BsdfOptions {
            multiscatter: false,
        };
        compiled
            .update_material_with_options(0, &source.materials[0], options)
            .unwrap();
        let single_scatter = render(&compiled, &config).unwrap();
        assert_ne!(updated, single_scatter);

        let mut fresh = CompiledScene::new(source).unwrap();
        fresh
            .update_material_bsdf(0, compiled.materials[0].clone())
            .unwrap();
        assert_eq!(single_scatter, render(&fresh, &config).unwrap());
        assert!(
            fresh
                .update_material_bsdf(1, compiled.materials[0].clone())
                .is_err()
        );
    }
}
