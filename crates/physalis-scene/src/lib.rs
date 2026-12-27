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
    /// Returns a JSON error if the text does not represent a scene.
    pub fn from_json(source: &str) -> serde_json::Result<Self> {
        serde_json::from_str(source)
    }

    /// Serializes the scene as human-readable JSON.
    ///
    /// # Errors
    ///
    /// Returns a JSON error if the scene cannot be serialized.
    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }
}

#[cfg(test)]
mod tests {
    use super::{OpenPbrParams, Scene};

    #[test]
    fn native_scene_round_trips() -> serde_json::Result<()> {
        let scene = Scene {
            materials: vec![OpenPbrParams::default()],
        };

        assert_eq!(Scene::from_json(&scene.to_json()?)?, scene);
        Ok(())
    }
}
