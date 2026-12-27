//! OpenPBR material parameters and BSDF diagnostics.

use serde::{Deserialize, Serialize};

pub mod diagnostics;
mod finite;

/// An initial subset of OpenPBR Surface parameters.
///
/// Serialization and deserialization require every component to be finite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenPbrParams {
    /// Base color in linear RGB.
    #[serde(with = "finite")]
    pub base_color: [f32; 3],
    /// Specular roughness in the range from zero to one.
    #[serde(with = "finite")]
    pub specular_roughness: f32,
    /// Base metalness in the range from zero to one.
    #[serde(with = "finite")]
    pub base_metalness: f32,
}

impl Default for OpenPbrParams {
    fn default() -> Self {
        Self {
            base_color: [0.8; 3],
            specular_roughness: 0.3,
            base_metalness: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::OpenPbrParams;

    #[test]
    fn default_material_is_dielectric() {
        assert_eq!(OpenPbrParams::default().base_metalness, 0.0);
    }
}
