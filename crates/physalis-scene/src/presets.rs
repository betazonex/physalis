//! Built-in White Furnace and material preview scenes.
use crate::{Camera, EnvironmentMap, Light, MeshError, Scene, TriangleAreaLight, TriangleMesh};
use physalis_bsdf::OpenPbrParams;
use physalis_math::{Rgb, Vec3};

/// A built-in material and its matching preview scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// A white diffuse sphere in a unit environment.
    FurnaceDiffuse,
    /// A rough white conductor sphere in a unit environment.
    FurnaceConductor,
    /// A smooth glass sphere in a unit environment.
    FurnaceGlass,
    /// A blue material sphere above a ground plane with an area light.
    MaterialBall,
}

impl Preset {
    /// Returns the parameters of the primary material.
    #[must_use]
    pub fn material(self) -> OpenPbrParams {
        match self {
            Self::FurnaceDiffuse => OpenPbrParams {
                base_color: [1.0; 3],
                specular_weight: 0.0,
                ..OpenPbrParams::default()
            },
            Self::FurnaceConductor => OpenPbrParams {
                base_color: [1.0; 3],
                base_metalness: 1.0,
                specular_roughness: 0.45,
                ..OpenPbrParams::default()
            },
            Self::FurnaceGlass => OpenPbrParams {
                base_color: [1.0; 3],
                specular_roughness: 0.0,
                transmission_weight: 1.0,
                ..OpenPbrParams::default()
            },
            Self::MaterialBall => OpenPbrParams {
                base_color: [0.18, 0.42, 0.66],
                base_metalness: 0.55,
                specular_roughness: 0.26,
                ..OpenPbrParams::default()
            },
        }
    }
}

/// Builds the preview scene with the supplied camera aspect ratio.
///
/// # Errors
///
/// Returns an error if the sphere mesh cannot be generated.
pub fn scene(preset: Preset, aspect_ratio: f32) -> Result<Scene, MeshError> {
    let mut scene = Scene {
        materials: vec![preset.material()],
        camera: Camera {
            position: Vec3::new(0.0, 0.0, 3.4),
            aspect_ratio,
            vertical_fov: 43.0,
            ..Camera::default()
        },
        environment: EnvironmentMap::Uniform(Rgb::ONE),
        meshes: vec![TriangleMesh::uv_sphere(Vec3::ZERO, 1.0, 48, 24, 0)?],
        ..Scene::default()
    };
    if matches!(preset, Preset::MaterialBall) {
        scene.camera.position.y = 0.7;
        scene.environment = EnvironmentMap::Uniform(Rgb::new(0.16, 0.18, 0.22));
        scene.materials.push(OpenPbrParams {
            base_color: [0.28; 3],
            specular_weight: 0.0,
            ..OpenPbrParams::default()
        });
        scene.meshes.push(TriangleMesh::quad(
            Vec3::new(-6.0, -1.0, 6.0),
            Vec3::X * 12.0,
            Vec3::NEG_Z * 12.0,
            1,
        ));
        scene.lights.push(Light::TriangleArea(TriangleAreaLight {
            vertices: [
                Vec3::new(-3.0, 4.0, 1.0),
                Vec3::new(-1.0, 4.0, 2.0),
                Vec3::new(-1.0, 4.0, 0.0),
            ],
            radiance: Rgb::new(14.0, 12.0, 10.0),
            two_sided: true,
        }));
    }
    Ok(scene)
}
