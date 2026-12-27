//! The native `.physalis.json` scene format.

use physalis_bsdf::OpenPbrParams;
use serde::{Deserialize, Serialize};

/// The initial native scene document.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    /// Materials defined in the scene.
    pub materials: Vec<OpenPbrParams>,
}

impl Scene {
    /// Reads a native scene from JSON text.
    ///
    /// # Errors
    ///
    /// Returns a JSON error if the text does not represent a scene or a material
    /// parameter is non-finite after conversion to `f32`.
    pub fn from_json(source: &str) -> serde_json::Result<Self> {
        serde_json::from_str(source)
    }

    /// Serializes the scene as human-readable JSON.
    ///
    /// # Errors
    ///
    /// Returns a JSON error if a material parameter is non-finite or the scene
    /// otherwise cannot be serialized.
    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::error::Category;

    use super::{OpenPbrParams, Scene};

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
            let error = Scene::from_json(&source).expect_err("overflowing material value");
            assert_eq!(error.classify(), Category::Data);
            assert!(error.to_string().contains("finite floats"), "{error}");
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
                } = &mut material;
                *[red, green, blue, specular_roughness, base_metalness][index] = value;

                let scene = Scene {
                    materials: vec![material],
                };
                let error = scene.to_json().expect_err("non-finite material value");
                assert_eq!(error.classify(), Category::Data);
                assert!(error.to_string().contains("finite floats"), "{error}");
            }
        }
    }

    #[test]
    fn native_scene_round_trips() -> serde_json::Result<()> {
        let scene = Scene {
            materials: vec![OpenPbrParams::default()],
        };

        assert_eq!(Scene::from_json(&scene.to_json()?)?, scene);
        Ok(())
    }
}
