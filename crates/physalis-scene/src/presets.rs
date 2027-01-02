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
    /// A gallery of layered, transmitting, scattering, emissive, and cutout materials.
    M3Verification,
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
            Self::M3Verification => verification_materials()[0].clone(),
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
    if preset == Preset::M3Verification {
        return verification_scene(aspect_ratio);
    }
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

fn verification_materials() -> [OpenPbrParams; 12] {
    let coat = OpenPbrParams {
        base_color: [0.12, 0.32, 0.64],
        coat_weight: 1.0,
        coat_roughness: 0.2,
        ..OpenPbrParams::default()
    };
    let fuzz = OpenPbrParams {
        base_color: [0.36, 0.04, 0.09],
        fuzz_weight: 0.8,
        fuzz_color: [1.0, 0.32, 0.48],
        ..OpenPbrParams::default()
    };
    let film = OpenPbrParams {
        thin_film_weight: 1.0,
        thin_film_thickness: 0.42,
        thin_film_ior: 1.4,
        specular_roughness: 0.17,
        ..OpenPbrParams::default()
    };
    let sheet = OpenPbrParams {
        geometry_thin_walled: true,
        ..OpenPbrParams::default()
    };
    [
        coat.clone(),
        OpenPbrParams {
            base_metalness: 1.0,
            coat_roughness: 0.35,
            coat_roughness_anisotropy: 0.75,
            coat_color: [1.0, 0.65, 0.25],
            ..coat.clone()
        },
        OpenPbrParams {
            transmission_weight: 1.0,
            transmission_color: [0.92, 0.98, 0.99],
            ..coat.clone()
        },
        fuzz.clone(),
        OpenPbrParams {
            coat_weight: 0.7,
            ..fuzz
        },
        film.clone(),
        OpenPbrParams {
            base_metalness: 1.0,
            ..film
        },
        OpenPbrParams {
            transmission_weight: 1.0,
            transmission_color: [0.7, 0.9, 1.0],
            specular_roughness: 0.12,
            ..sheet.clone()
        },
        OpenPbrParams {
            subsurface_weight: 1.0,
            subsurface_color: [0.45, 0.78, 0.24],
            subsurface_scatter_anisotropy: 0.45,
            ..sheet.clone()
        },
        OpenPbrParams {
            subsurface_weight: 1.0,
            subsurface_color: [0.82, 0.52, 0.32],
            subsurface_radius: 0.22,
            subsurface_radius_scale: [1.0, 0.7, 0.45],
            subsurface_scatter_anisotropy: 0.45,
            ..OpenPbrParams::default()
        },
        OpenPbrParams {
            base_weight: 0.0,
            emission_luminance: 1366.0,
            emission_color: [1.0, 0.8, 0.55],
            coat_color: [0.9, 0.65, 0.4],
            fuzz_weight: 0.6,
            ..coat
        },
        OpenPbrParams {
            base_color: [0.22, 0.58, 0.74],
            geometry_opacity: 0.45,
            ..sheet
        },
    ]
}

fn verification_scene(aspect_ratio: f32) -> Result<Scene, MeshError> {
    let mut materials = Vec::from(verification_materials());
    let mut meshes = Vec::new();
    for (i, material) in materials.iter().enumerate() {
        let center = Vec3::new((i % 4) as f32 * 1.6 - 2.4, 1.6 - (i / 4) as f32 * 1.6, 0.0);
        if material.geometry_thin_walled || material.emission_luminance > 0.0 {
            meshes.push(TriangleMesh::quad(
                center + Vec3::new(-0.58, -0.58, 0.26),
                Vec3::new(1.16, 0.0, -0.52),
                Vec3::Y * 1.16,
                i,
            ));
        } else {
            meshes.push(TriangleMesh::uv_sphere(center, 0.60, 32, 16, i)?);
        }
    }
    // The opacity card has a cutout strip and a diffuse receiver behind it.
    meshes.push(TriangleMesh::quad(
        Vec3::new(2.98, -2.18, -0.26),
        Vec3::X * 0.25,
        Vec3::Y * 1.16,
        materials.len(),
    ));
    materials.push(OpenPbrParams {
        geometry_opacity: 0.0,
        ..OpenPbrParams::default()
    });
    meshes.push(TriangleMesh::quad(
        Vec3::new(-3.25, -2.45, -0.8),
        Vec3::X * 6.5,
        Vec3::Y * 4.9,
        materials.len(),
    ));
    materials.push(OpenPbrParams {
        base_color: [0.24; 3],
        specular_weight: 0.0,
        ..OpenPbrParams::default()
    });
    Ok(Scene {
        materials,
        meshes,
        camera: Camera {
            position: Vec3::Z * 8.0,
            aspect_ratio,
            vertical_fov: 38.0,
            ..Camera::default()
        },
        environment: EnvironmentMap::Uniform(Rgb::ONE * 0.35),
        lights: vec![Light::TriangleArea(TriangleAreaLight {
            vertices: [
                Vec3::new(-3.0, 2.8, 3.0),
                Vec3::new(1.0, 3.8, 3.0),
                Vec3::new(-2.0, 4.8, 2.0),
            ],
            radiance: Rgb::ONE * 9.0,
            two_sided: true,
        })],
        ..Scene::default()
    })
}
