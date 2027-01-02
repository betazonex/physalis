use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use physalis_bsdf::{BsdfOptions, OpenPbrBsdf, OpenPbrParams};
use physalis_math::{Aabb, Rgb};
use physalis_scene::{
    Bvh, Camera, EnvironmentMap, Hit, Light, Scene, TriangleAreaLight, TriangleMesh,
};

use crate::{
    RenderError,
    medium::{BoundaryId, MaterialMedia},
};

type BoundaryCache = HashMap<(usize, u64, Option<u64>, bool), Arc<OpenPbrBsdf>>;

/// A scene with world-space acceleration structures and precomputed BSDFs.
///
/// Explicit area lights are intersectable emitters. Their geometry blocks
/// shadow rays and terminates paths on either side, even when only one side emits.
#[derive(Clone)]
pub struct CompiledScene {
    pub(crate) geometry: Arc<Bvh>,
    pub(crate) emitters: Arc<Bvh>,
    pub(crate) area_light_triangles: Arc<Vec<Option<usize>>>,
    pub(crate) materials: Vec<Arc<OpenPbrBsdf>>,
    pub(crate) media: Vec<MaterialMedia>,
    boundaries: Arc<Mutex<BoundaryCache>>,
    pub(crate) medium_bounds: Arc<Vec<(BoundaryId, usize, Aabb)>>,
    pub(crate) solid_bounds: Aabb,
    pub(crate) has_anisotropic_materials: bool,
    pub(crate) has_opacity_materials: bool,
    pub(crate) has_straight_transmission: bool,
    pub(crate) has_thin_walled: bool,
    pub(crate) mesh_lights: Arc<MeshLights>,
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
        let mut area_light_triangles = vec![None; scene.lights.len()];
        for (index, triangle) in emitters.triangles().enumerate() {
            area_light_triangles[triangle.material_index] = Some(index);
        }
        let sample_environment = samples_environment(&scene.environment)?;
        let materials = scene
            .materials
            .iter()
            .map(|params| OpenPbrBsdf::new_with_options(params, options).map(Arc::new))
            .collect::<Result<Vec<_>, _>>()?;
        let mesh_lights = Arc::new(MeshLights::build(&geometry, &materials));
        let mut mesh_bounds = HashMap::new();
        for triangle in geometry.triangles() {
            let id = BoundaryId {
                mesh: triangle.mesh_index,
                instance: triangle.instance_index,
            };
            let bounds = mesh_bounds
                .entry((id, triangle.material_index))
                .or_insert(Aabb::EMPTY);
            for position in triangle.positions {
                bounds.expand_point(position);
            }
        }
        let medium_bounds = Arc::new(
            mesh_bounds
                .into_iter()
                .filter(|(_, bounds)| bounds.min.cmplt(bounds.max).all())
                .map(|((id, material), bounds)| (id, material, bounds))
                .collect(),
        );
        let mut compiled = Self {
            geometry: Arc::new(geometry),
            emitters: Arc::new(emitters),
            area_light_triangles: Arc::new(area_light_triangles),
            media: materials
                .iter()
                .map(|bsdf| MaterialMedia::new(bsdf))
                .collect(),
            boundaries: Arc::default(),
            medium_bounds,
            solid_bounds: Aabb::EMPTY,
            materials,
            has_anisotropic_materials: false,
            has_opacity_materials: false,
            has_straight_transmission: false,
            has_thin_walled: false,
            mesh_lights,
            camera,
            environment: Arc::new(scene.environment),
            lights: Arc::new(scene.lights),
            analytic_lights: Arc::new(analytic_lights),
            sample_environment,
        };
        compiled.refresh_material_flags();
        Ok(compiled)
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
        self.material_slot(index)?;
        self.update_material_bsdf(index, OpenPbrBsdf::new_with_options(params, options)?)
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
        let previous = self.material_slot(index)?;
        let bsdf = bsdf.into();
        let rebuild = previous.emission() != bsdf.emission()
            || (bsdf.emission() != Rgb::ZERO && previous.opacity() != bsdf.opacity());
        let medium = MaterialMedia::new(&bsdf);
        *previous = bsdf;
        self.media[index] = medium;
        self.boundaries = Arc::default();
        self.refresh_material_flags();
        if rebuild {
            self.mesh_lights = Arc::new(MeshLights::build(&self.geometry, &self.materials));
        }
        Ok(())
    }

    pub(crate) fn boundary_bsdf(
        &self,
        material: usize,
        exterior_ior: f64,
        interior_ior: Option<f64>,
        subsurface: bool,
    ) -> Option<Arc<OpenPbrBsdf>> {
        if exterior_ior == 1.0
            && interior_ior.is_none()
            && !subsurface
            && self.media[material].probability == 0.0
        {
            return None;
        }
        let key = (
            material,
            exterior_ior.to_bits(),
            interior_ior.map(f64::to_bits),
            subsurface,
        );
        let mut cache = self.boundaries.lock().unwrap();
        Some(Arc::clone(cache.entry(key).or_insert_with(|| {
            Arc::new(self.materials[material].volume_boundary(
                exterior_ior,
                interior_ior,
                subsurface,
            ))
        })))
    }

    fn refresh_material_flags(&mut self) {
        self.solid_bounds = self
            .medium_bounds
            .iter()
            .filter(|&&(_, material, _)| self.media[material].solid)
            .fold(Aabb::EMPTY, |union, &(_, _, bounds)| union.union(bounds));
        self.has_anisotropic_materials = self.materials.iter().any(|bsdf| bsdf.is_anisotropic());
        self.has_opacity_materials = self.materials.iter().any(|bsdf| bsdf.opacity() < 1.0);
        self.has_straight_transmission = self
            .materials
            .iter()
            .any(|bsdf| bsdf.has_straight_transmission());
        self.has_thin_walled = self.materials.iter().any(|bsdf| bsdf.is_thin_walled());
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
        self.lights.len()
            + usize::from(self.sample_environment)
            + usize::from(!self.mesh_lights.entries.is_empty())
    }
}

type TriangleKey = (Option<usize>, usize, usize);

#[derive(Default)]
pub(crate) struct MeshLights {
    entries: Vec<MeshLight>,
    lookup: Vec<(TriangleKey, usize)>,
}

pub(crate) struct MeshLight {
    pub(crate) area: TriangleAreaLight,
    pub(crate) triangle: usize,
    pub(crate) material: usize,
    cdf: u64,
}

// A discrete CDF over all bits of one sampler dimension.
const LIGHT_BINS: u64 = 1 << 32;

impl MeshLights {
    fn build(bvh: &Bvh, materials: &[Arc<OpenPbrBsdf>]) -> Self {
        let mut result = Self::default();
        if !materials
            .iter()
            .any(|bsdf| bsdf.emission() != Rgb::ZERO && bsdf.opacity() > 0.0)
        {
            return result;
        }
        let mut powers = Vec::new();
        for (triangle, info) in bvh.triangles().enumerate() {
            let bsdf = &materials[info.material_index];
            let [r, g, b] = bsdf.emission().to_array().map(f64::from);
            let power = (0.2126 * r + 0.7152 * g + 0.0722 * b) * f64::from(bsdf.opacity());
            if power == 0.0 {
                continue;
            }
            let [a, b, c] = info.positions.map(|p| p.as_dvec3());
            let power = 0.5 * (b - a).cross(c - a).length() * power;
            if power == 0.0 {
                continue;
            }
            result.lookup.push((
                (info.instance_index, info.mesh_index, info.primitive_index),
                result.entries.len(),
            ));
            result.entries.push(MeshLight {
                area: TriangleAreaLight {
                    vertices: info.positions,
                    radiance: Rgb::ZERO,
                    two_sided: true,
                },
                triangle,
                material: info.material_index,
                cdf: 0,
            });
            powers.push(power);
        }
        let total: f64 = powers.iter().sum();
        // Keep NEE useful when a dominant emitter is occluded. For extreme
        // power ratios, mix in a small uniform draw over eligible triangles.
        let uniform = if powers.iter().any(|&power| power < total / 16_777_216.0) {
            1.0 / 16.0
        } else {
            0.0
        };
        let count = powers.len() as f64;
        let mut power_sum = 0.0;
        for (index, (entry, power)) in result.entries.iter_mut().zip(powers).enumerate() {
            power_sum += power;
            let cdf =
                (1.0 - uniform) * (power_sum / total) + uniform * ((index + 1) as f64 / count);
            entry.cdf = (cdf * LIGHT_BINS as f64).round() as u64;
        }
        result.lookup.sort_unstable();
        result
    }

    pub(crate) fn sample(&self, draw: u32) -> Option<(&MeshLight, f64)> {
        let index = self
            .entries
            .partition_point(|entry| entry.cdf <= u64::from(draw));
        self.entry_with_mass(index)
    }

    pub(crate) fn at_hit(&self, hit: Hit) -> Option<(&MeshLight, f64)> {
        let key = (hit.instance_index, hit.mesh_index, hit.primitive_index);
        let index = self
            .lookup
            .binary_search_by_key(&key, |&(key, _)| key)
            .ok()?;
        self.entry_with_mass(self.lookup[index].1)
    }

    fn entry_with_mass(&self, index: usize) -> Option<(&MeshLight, f64)> {
        let entry = self.entries.get(index)?;
        let previous = if index == 0 {
            0
        } else {
            self.entries[index - 1].cdf
        };
        let bins = entry.cdf - previous;
        (bins > 0).then_some((entry, bins as f64 / LIGHT_BINS as f64))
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
    fn emissive_cdf_uses_selectable_bin_counts_in_both_directions() {
        let make_triangle = |z, material_index| physalis_scene::TriangleMesh {
            positions: vec![Vec3::Z * z, Vec3::X + Vec3::Z * z, Vec3::Y + Vec3::Z * z],
            indices: vec![[0, 1, 2]],
            material_index,
            ..physalis_scene::TriangleMesh::default()
        };
        let scene = CompiledScene::new(Scene {
            meshes: vec![make_triangle(-1.0, 0), make_triangle(1.0, 1)],
            materials: [1e20, 1.0]
                .map(|luminance| OpenPbrParams {
                    emission_luminance: 683.0 * luminance,
                    ..OpenPbrParams::default()
                })
                .into(),
            ..Scene::default()
        })
        .unwrap();
        let lights = &scene.mesh_lights;
        let split = lights.entries[0].cdf as u32;
        let (first, p_first) = lights.sample(split - 1).unwrap();
        let (second, p_second) = lights.sample(split).unwrap();
        assert_eq!(p_first, f64::from(split) / LIGHT_BINS as f64);
        assert_eq!(p_first + p_second, 1.0);
        assert_eq!(lights.sample(u32::MAX).unwrap().0.triangle, second.triangle);
        assert!(p_first.min(p_second) >= 1.0 / 32.0);
        for (entry, probability) in [(first, p_first), (second, p_second)] {
            let ray = physalis_math::Ray::new(Vec3::new(0.25, 0.25, 2.0), -Vec3::Z);
            let (hit, _) = scene
                .geometry
                .hit_triangle(entry.triangle, &ray, false)
                .unwrap();
            let (for_hit, at_hit) = lights.at_hit(hit).unwrap();
            assert_eq!(for_hit.triangle, entry.triangle);
            assert_eq!(at_hit, probability);
        }
    }

    #[test]
    fn emissive_cdf_uses_world_area_luminance_and_opacity() {
        use physalis_math::Mat4;
        use physalis_scene::{MeshInstance, TriangleMesh};

        let mesh = TriangleMesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            indices: vec![[0, 1, 2]],
            ..TriangleMesh::default()
        };
        let mut dim = OpenPbrParams {
            emission_luminance: 683.0,
            geometry_opacity: 0.5,
            ..OpenPbrParams::default()
        };
        let bright = OpenPbrParams {
            emission_luminance: 2.0 * 683.0,
            ..OpenPbrParams::default()
        };
        let source = Scene {
            meshes: vec![
                mesh.clone(),
                TriangleMesh {
                    material_index: 1,
                    ..mesh
                },
            ],
            instances: vec![
                MeshInstance {
                    mesh_index: 0,
                    transform: Mat4::IDENTITY,
                },
                MeshInstance {
                    mesh_index: 1,
                    transform: Mat4::from_scale(Vec3::new(2.0, 1.0, 1.0)),
                },
            ],
            materials: vec![dim.clone(), bright],
            ..Scene::default()
        };
        let mut scene = CompiledScene::new(source).unwrap();
        let (small, small_mass) = scene.mesh_lights.sample(0).unwrap();
        let (large, large_mass) = scene.mesh_lights.sample(u32::MAX).unwrap();
        assert_eq!(small.material, 0);
        assert_eq!(large.material, 1);
        assert!((large_mass / small_mass - 8.0).abs() < 1e-6);
        assert_eq!(small_mass + large_mass, 1.0);
        dim.geometry_opacity = 0.0;
        scene.update_material(0, &dim).unwrap();
        assert_eq!(scene.mesh_lights.sample(0).unwrap().0.material, 1);
        assert_eq!(scene.mesh_lights.sample(0).unwrap().1, 1.0);
        scene.update_material(1, &OpenPbrParams::default()).unwrap();
        assert!(scene.mesh_lights.sample(0).is_none());
    }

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
