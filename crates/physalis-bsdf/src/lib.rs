//! OpenPBR Surface core scattering and numerical diagnostics.

use serde::{Deserialize, Serialize};

pub mod diagnostics;
mod energy;
mod finite;
mod microfacet;
mod surface;

pub use surface::{
    BsdfEval, BsdfOptions, BsdfSample, InvalidMaterial, LobeKind, LobeValues, OpenPbrBsdf,
    TransportMode,
};

/// Core OpenPBR Surface parameters in linear RGB.
///
/// Serialization, deserialization, and BSDF construction enforce [Self::validate].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenPbrParams {
    /// Weight of the dielectric base and of the conductor normal-incidence color.
    #[serde(default = "one", with = "finite")]
    pub base_weight: f32,
    /// Base color in linear RGB.
    #[serde(with = "finite")]
    pub base_color: [f32; 3],
    /// Oren–Nayar diffuse roughness in the range from zero to one.
    #[serde(default, with = "finite")]
    pub base_diffuse_roughness: f32,
    /// Base metalness in the range from zero to one.
    #[serde(with = "finite")]
    pub base_metalness: f32,
    /// Multiplier on dielectric normal-incidence reflectance and on the conductor lobe.
    #[serde(default = "one", with = "finite")]
    pub specular_weight: f32,
    /// Exterior dielectric reflection tint and conductor F82 edge tint in linear RGB.
    #[serde(default = "white", with = "finite")]
    pub specular_color: [f32; 3],
    /// Perceptual specular roughness. GGX alpha is its square.
    #[serde(with = "finite")]
    pub specular_roughness: f32,
    /// Interior index of refraction relative to the exterior.
    #[serde(default = "default_ior", with = "finite::ior")]
    pub specular_ior: f32,
    /// Multiplies dielectric normal-incidence reflectance by twice this value.
    ///
    /// The resulting effective IOR determines both Fresnel and refraction.
    #[serde(default = "default_ior_level", with = "finite")]
    pub specular_ior_level: f32,
    /// Fraction of the dielectric base available for transmission.
    #[serde(default, with = "finite")]
    pub transmission_weight: f32,
    /// Single-interface transmission tint in linear RGB.
    #[serde(default = "white", with = "finite")]
    pub transmission_color: [f32; 3],
}

fn one() -> f32 {
    1.0
}

fn white() -> [f32; 3] {
    [1.0; 3]
}

fn default_ior() -> f32 {
    1.5
}

fn default_ior_level() -> f32 {
    0.5
}

impl Default for OpenPbrParams {
    fn default() -> Self {
        Self {
            base_weight: one(),
            base_color: [0.8; 3],
            base_diffuse_roughness: 0.0,
            base_metalness: 0.0,
            specular_weight: one(),
            specular_color: white(),
            specular_roughness: 0.3,
            specular_ior: default_ior(),
            specular_ior_level: default_ior_level(),
            transmission_weight: 0.0,
            transmission_color: white(),
        }
    }
}

impl OpenPbrParams {
    /// Validates the supported parameter ranges.
    ///
    /// All components must be finite. Colors, weights, metalness, roughness,
    /// and IOR level must be in [0, 1]. The IOR must be strictly positive.
    pub fn validate(&self) -> Result<(), InvalidMaterial> {
        use finite::UnitRange;

        self.base_color.validate()?;
        self.specular_color.validate()?;
        self.transmission_color.validate()?;
        [
            self.base_weight,
            self.base_diffuse_roughness,
            self.base_metalness,
            self.specular_weight,
            self.specular_roughness,
            self.specular_ior_level,
            self.transmission_weight,
        ]
        .validate()?;
        finite::ior::validate(self.specular_ior)
    }
}
