//! Geometry, lighting, cameras, and the native `.physalis.json` scene format.

mod bvh;
mod camera;
mod environment;
mod light;
mod mesh;
pub mod presets;

pub use bvh::{Bvh, BvhTriangle, Hit};
pub use camera::Camera;
use physalis_bsdf::OpenPbrParams;
use physalis_math::{Mat4, Point3, Transform, Vec3};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser, ser::SerializeStruct};

pub use environment::{EnvironmentError, EnvironmentImage, EnvironmentMap, EnvironmentSample};
pub use light::{
    DirectionalLight, Light, LightPdf, LightSample, PointLight, SelectedLight, TriangleAreaLight,
};
pub use mesh::{MeshError, TriangleMesh};

/// A mesh placement in the scene.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeshInstance {
    /// Index of the source mesh in the scene's mesh list.
    pub mesh_index: usize,
    /// Object-to-world affine matrix, stored column-major in JSON.
    pub transform: Mat4,
}

/// A native scene document with geometry, materials, and lighting.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scene {
    /// Materials defined in the scene.
    pub materials: Vec<OpenPbrParams>,
    /// The camera used for rendering.
    pub camera: Camera,
    /// Radiance visible on rays that miss the scene.
    pub environment: EnvironmentMap,
    /// Explicit emitters used for direct lighting.
    pub lights: Vec<Light>,
    /// Source triangle meshes.
    pub meshes: Vec<TriangleMesh>,
    /// Explicit placements. When empty, all meshes are placed once at identity.
    pub instances: Vec<MeshInstance>,
}

impl Scene {
    /// Reads a native scene from JSON text. Material-only documents get default scene settings.
    ///
    /// # Errors
    ///
    /// Returns a JSON error if the text does not represent a valid scene or
    /// any floating-point parameter is non-finite after conversion to `f32`.
    pub fn from_json(source: &str) -> serde_json::Result<Self> {
        serde_json::from_str(source)
    }

    /// Serializes the scene as human-readable JSON.
    ///
    /// # Errors
    ///
    /// Returns a JSON error if the scene contains non-finite floats or invalid scene data.
    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }

    /// Selects a light uniformly from the explicit light list and samples it.
    ///
    /// Both the selector and the direction variates are in `[0, 1)`. An
    /// empty list or a light that does not emit toward the reference yields no sample.
    #[must_use]
    pub fn sample_light(
        &self,
        reference: Point3,
        selector: f32,
        u: [f32; 2],
    ) -> Option<SelectedLight> {
        if !(0.0..1.0).contains(&selector) {
            return None;
        }
        let light_index = (f64::from(selector) * self.lights.len() as f64) as usize;
        Some(SelectedLight {
            light_index,
            selection_probability: (self.lights.len() as f32).recip(),
            sample: self.lights.get(light_index)?.sample(reference, u)?,
        })
    }

    /// Returns the joint density of selecting the given light and sampling a direction.
    ///
    /// The continuous density is zero for delta emitters and unknown light indices.
    #[must_use]
    pub fn light_pdf(&self, light_index: usize, reference: Point3, direction: Vec3) -> f32 {
        self.lights.get(light_index).map_or(0.0, |light| {
            light.pdf(reference, direction) / self.lights.len() as f32
        })
    }

    /// Builds a world-space BVH, preserving mesh, triangle, and instance indices.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid mesh or instance data.
    pub fn build_bvh(&self) -> Result<Bvh, MeshError> {
        if self.instances.is_empty() {
            return Bvh::build(&self.meshes);
        }
        let placed = self
            .instances
            .iter()
            .enumerate()
            .map(|(index, instance)| {
                let (mesh, transform) = self.placement(*instance)?;
                Ok((instance.mesh_index, mesh, Some(index), transform))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Bvh::build_placed(placed)
    }

    fn placement(&self, instance: MeshInstance) -> Result<(&TriangleMesh, Transform), MeshError> {
        let mesh = self
            .meshes
            .get(instance.mesh_index)
            .ok_or(MeshError::Invalid("instance mesh index is out of bounds"))?;
        if !instance.transform.is_finite() {
            return Err(MeshError::Invalid(
                "instance transforms must contain only finite floats",
            ));
        }
        let transform = Transform::from_matrix(instance.transform).ok_or(MeshError::Invalid(
            "instance transform must be affine and invertible",
        ))?;
        Ok((mesh, transform))
    }

    fn validate(&self) -> Result<(), MeshError> {
        self.camera.validate().map_err(MeshError::Invalid)?;
        for light in &self.lights {
            light.validate().map_err(MeshError::Invalid)?;
        }
        for mesh in &self.meshes {
            mesh.validate()?;
            if mesh.material_index >= self.materials.len() {
                return Err(MeshError::Invalid("mesh material index is out of bounds"));
            }
        }
        for &instance in &self.instances {
            self.placement(instance)?;
        }
        // Material and environment values are validated by their Serde implementations.
        Ok(())
    }
}

#[derive(Deserialize)]
struct SceneFields {
    materials: Vec<OpenPbrParams>,
    #[serde(default)]
    camera: Camera,
    #[serde(default)]
    environment: EnvironmentMap,
    #[serde(default)]
    lights: Vec<Light>,
    #[serde(default)]
    meshes: Vec<TriangleMesh>,
    #[serde(default)]
    instances: Vec<MeshInstance>,
}

impl Serialize for Scene {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate().map_err(ser::Error::custom)?;
        let mut fields = serializer.serialize_struct("Scene", 6)?;
        fields.serialize_field("materials", &self.materials)?;
        fields.serialize_field("camera", &self.camera)?;
        fields.serialize_field("environment", &self.environment)?;
        fields.serialize_field("lights", &self.lights)?;
        fields.serialize_field("meshes", &self.meshes)?;
        fields.serialize_field("instances", &self.instances)?;
        fields.end()
    }
}

impl<'de> Deserialize<'de> for Scene {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let SceneFields {
            materials,
            camera,
            environment,
            lights,
            meshes,
            instances,
        } = SceneFields::deserialize(deserializer)?;
        let scene = Self {
            materials,
            camera,
            environment,
            lights,
            meshes,
            instances,
        };
        scene.validate().map_err(de::Error::custom)?;
        Ok(scene)
    }
}

#[cfg(test)]
mod tests {
    use physalis_math::{Ray, Rgb};
    use serde_json::error::Category;

    use super::*;

    #[test]
    fn repository_native_scenes_load() {
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenes");
        let mut count = 0;
        for entry in std::fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().ends_with(".physalis.json"))
            {
                let source = std::fs::read_to_string(&path).unwrap();
                let scene = Scene::from_json(&source).unwrap_or_else(|e| panic!("{path:?}: {e}"));
                scene.build_bvh().unwrap();
                count += 1;
            }
        }
        assert!(count >= 2);
    }

    #[test]
    fn native_material_migrates_legacy_specular_ior_level() {
        for (weight, level, expected) in [(1.0, 0.5, 1.0), (0.8, 0.25, 0.4), (0.75, 1.0, 1.5)] {
            let source = format!(
                r#"{{"materials":[{{"specular_weight":{weight},"specular_ior_level":{level}}}]}}"#
            );
            let scene = Scene::from_json(&source).unwrap();
            assert_eq!(scene.materials[0].specular_weight, expected);
            assert!(!scene.to_json().unwrap().contains("specular_ior_level"));
        }
        for level in ["-0.1", "1.01", r#""NaN""#, "NaN", "null", "1e39"] {
            let source = format!(r#"{{"materials":[{{"specular_ior_level":{level}}}]}}"#);
            assert!(Scene::from_json(&source).is_err(), "{source}");
        }
    }

    fn assert_non_finite(error: serde_json::Error) {
        assert_eq!(error.classify(), Category::Data);
        assert!(error.to_string().contains("finite floats"), "{error}");
    }

    #[test]
    fn native_scene_rejects_overflowing_material_values() {
        for (base_color, roughness, metalness) in [
            ("[1e39, 0.5, 0.5]", "0.3", "0.0"),
            ("[0.5, 0.5, 0.5]", "-1e39", "0.0"),
            ("[0.5, 0.5, 0.5]", "0.3", "1e39"),
        ] {
            let source = format!(
                r#"{{"materials":[{{"base_color":{base_color},"specular_roughness":{roughness},"base_metalness":{metalness}}}]}}"#
            );
            assert_non_finite(Scene::from_json(&source).expect_err("overflowing material value"));
        }
    }

    #[test]
    fn native_scene_rejects_serializing_non_finite_material_values() {
        for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            for index in 0..5 {
                let mut material = OpenPbrParams::default();
                let OpenPbrParams {
                    base_color: [red, green, blue],
                    specular_roughness,
                    base_metalness,
                    ..
                } = &mut material;
                *[red, green, blue, specular_roughness, base_metalness][index] = value;
                let scene = Scene {
                    materials: vec![material],
                    ..Scene::default()
                };
                assert_non_finite(scene.to_json().expect_err("non-finite material value"));
            }
        }
    }

    #[test]
    fn scene_instances_accept_orthogonal_scales_and_reject_singular_transforms() {
        let transform = Mat4::from_cols(
            Vec3::new(0.625, 0.875, 0.0).extend(0.0),
            Vec3::new(-28.0, 20.0, 0.0).extend(0.0),
            Mat4::IDENTITY.z_axis,
            Mat4::IDENTITY.w_axis,
        );
        let mut scene = Scene {
            materials: vec![OpenPbrParams::default()],
            meshes: vec![TriangleMesh::quad(Vec3::ZERO, Vec3::X, Vec3::Y, 0)],
            instances: vec![MeshInstance {
                mesh_index: 0,
                transform,
            }],
            ..Scene::default()
        };
        let decoded = Scene::from_json(&scene.to_json().unwrap()).unwrap();
        let world_point = transform.transform_point3(Vec3::new(0.25, 0.5, 0.0));
        let ray = Ray::new(world_point + Vec3::Z, Vec3::NEG_Z);
        let hit = decoded.build_bvh().unwrap().closest_hit(&ray).unwrap();
        assert_eq!(hit.instance_index, Some(0));

        let a = Vec3::new(0.1, 0.1, 0.2).extend(0.0);
        let b = Vec3::new(0.3, 0.2, 0.1).extend(0.0);
        scene.instances[0].transform = Mat4::from_cols(a, a, b, Mat4::IDENTITY.w_axis);
        assert!(scene.build_bvh().is_err());
        assert!(scene.to_json().is_err());
    }

    #[test]
    fn native_scene_round_trips() -> serde_json::Result<()> {
        let mesh = TriangleMesh::quad(Vec3::ZERO, Vec3::X, Vec3::Y, 0);
        let instance = MeshInstance {
            mesh_index: 0,
            transform: Mat4::from_translation(2.0 * Vec3::Z),
        };
        let scene = Scene {
            materials: vec![OpenPbrParams::default()],
            camera: Camera {
                aperture_radius: Some(0.25),
                focus_distance: Some(1.0),
                ..Camera::default()
            },
            environment: EnvironmentMap::from_pixels(1, 2, vec![Rgb::ONE, Rgb::ZERO]).unwrap(),
            lights: vec![
                Light::Point(PointLight {
                    position: Vec3::ONE,
                    intensity: Rgb::ONE,
                }),
                Light::Directional(DirectionalLight {
                    direction: Vec3::NEG_Y,
                    radiance: Rgb::ONE,
                }),
                Light::TriangleArea(TriangleAreaLight {
                    vertices: [Vec3::ZERO, Vec3::X, Vec3::Y],
                    radiance: Rgb::ONE,
                    two_sided: false,
                }),
            ],
            meshes: vec![mesh],
            instances: vec![instance],
        };
        let decoded = Scene::from_json(&scene.to_json()?)?;
        assert_eq!(decoded, scene);
        let selected = decoded
            .sample_light(2.0 * Vec3::Z, 0.8, [0.25, 0.5])
            .unwrap();
        assert_eq!(selected.light_index, 2);
        let LightPdf::SolidAngle(conditional_pdf) = selected.sample.pdf else {
            panic!("expected continuous light density");
        };
        let pdf = decoded.light_pdf(
            selected.light_index,
            2.0 * Vec3::Z,
            selected.sample.direction,
        );
        assert!((pdf - conditional_pdf * selected.selection_probability).abs() < 1e-6);
        let ray = Ray::new(Vec3::new(0.25, 0.25, 3.0), Vec3::NEG_Z);
        let hit = decoded.build_bvh().unwrap().closest_hit(&ray).unwrap();
        assert_eq!(hit.position, Vec3::new(0.25, 0.25, 2.0));
        assert_eq!(hit.instance_index, Some(0));
        assert_eq!(hit.mesh_index, 0);

        let material_only = Scene::from_json(r#"{"materials": []}"#)?;
        assert_eq!(material_only, Scene::default());
        Ok(())
    }

    #[test]
    fn serde_rejects_non_finite_camera_light_environment_and_geometry() {
        let default_light = PointLight {
            position: Vec3::ONE,
            intensity: Rgb::ONE,
        };
        let mut mesh = TriangleMesh::quad(Vec3::ZERO, Vec3::X, Vec3::Y, 0);
        for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            mesh.uvs.as_mut().unwrap()[0].x = value;
            let invalid_fields = [
                Scene {
                    camera: Camera {
                        aperture_radius: Some(value),
                        ..Camera::default()
                    },
                    ..Scene::default()
                },
                Scene {
                    lights: vec![Light::Point(PointLight {
                        intensity: Rgb::new(value, 0.0, 0.0),
                        ..default_light
                    })],
                    ..Scene::default()
                },
                Scene {
                    environment: EnvironmentMap::Uniform(Rgb::new(value, 0.0, 0.0)),
                    ..Scene::default()
                },
                Scene {
                    meshes: vec![mesh.clone()],
                    materials: vec![OpenPbrParams::default()],
                    ..Scene::default()
                },
            ];
            for scene in invalid_fields {
                assert_non_finite(serde_json::to_value(&scene).unwrap_err());
            }
        }
        for source in [
            r#"{"materials":[],"camera":{"position":[0,0,1],"target":[0,0,0],"up":[0,1,0],"vertical_fov":45,"aspect_ratio":1e39}}"#,
            r#"{"materials":[],"lights":[{"type":"directional","direction":[0,-1e39,1],"radiance":[1,1,1]}]}"#,
            r#"{"materials":[],"lights":[{"type":"triangle_area","vertices":[[1e39,0,0],[1,0,0],[0,1,0]],"radiance":[1,1,1]}]}"#,
            r#"{"materials":[],"environment":{"type":"uniform","radiance":[1e39,0,0]}}"#,
            r#"{"materials":[],"environment":{"type":"image","width":1,"height":1,"pixels":[[0,-1e39,0]]}}"#,
            r#"{"materials":[],"meshes":[{"positions":[[0,0,1e39]],"indices":[],"material_index":0}]}"#,
        ] {
            assert_non_finite(Scene::from_json(source).unwrap_err());
        }
        let mut instance_scene = Scene {
            materials: vec![OpenPbrParams::default()],
            meshes: vec![TriangleMesh::default()],
            instances: vec![MeshInstance {
                mesh_index: 0,
                transform: Mat4::IDENTITY,
            }],
            ..Scene::default()
        };
        let json = instance_scene.to_json().unwrap();
        let mut document: serde_json::Value = serde_json::from_str(&json).unwrap();
        document["instances"][0]["transform"][0] = serde_json::json!(1e39);
        assert_non_finite(Scene::from_json(&document.to_string()).unwrap_err());
        instance_scene.instances[0].transform.x_axis.x = f32::NAN;
        assert_non_finite(instance_scene.to_json().unwrap_err());
    }
}
