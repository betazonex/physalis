//! OpenPBR Surface core scattering and numerical diagnostics.

use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser};

pub mod diagnostics;
mod energy;
mod layers;
mod medium;
mod microfacet;
mod surface;
mod thin;

pub use medium::OpticalCoefficients;
pub use surface::{
    BsdfEval, BsdfOptions, BsdfSample, InvalidMaterial, LobeKind, LobeValues, OpenPbrBsdf,
    TransportMode,
};

// Keep the public inputs, defaults, and flat wire fields in sync.
macro_rules! openpbr_params {
    ($(#[$docs:meta])* pub struct OpenPbrParams; $($(#[$field_docs:meta])* $field:ident: $ty:ty = $default:expr,)*) => {
        $(#[$docs])*
        #[derive(Debug, Clone, PartialEq)]
        pub struct OpenPbrParams {
            $($(#[$field_docs])* pub $field: $ty,)*
        }

        impl Default for OpenPbrParams {
            fn default() -> Self {
                Self { $($field: $default,)* }
            }
        }

        #[derive(Deserialize)]
        #[serde(default, rename = "OpenPbrParams")]
        struct Wire {
            $($field: $ty,)*
            specular_ior_level: f32,
        }

        impl Default for Wire {
            fn default() -> Self {
                let params = OpenPbrParams::default();
                Self { $($field: params.$field,)* specular_ior_level: 0.5 }
            }
        }

        impl From<Wire> for OpenPbrParams {
            fn from(wire: Wire) -> Self {
                Self { $($field: wire.$field,)* }
            }
        }

        impl Serialize for OpenPbrParams {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                use serde::ser::SerializeStruct;

                self.validate().map_err(ser::Error::custom)?;
                let mut state = serializer.serialize_struct(
                    "OpenPbrParams", [$(stringify!($field)),*].len(),
                )?;
                $(state.serialize_field(stringify!($field), &self.$field)?;)*
                state.end()
            }
        }
    };
}

openpbr_params! {
    /// Uniform OpenPBR Surface 1.1.1 inputs in linear RGB.
    ///
    /// The BSDF evaluates base and specular scattering, transmission weight
    /// and color, coat, fuzz, and thin-film iridescence. Thin-walled mode
    /// provides thin-sheet transmission and two-sided subsurface scattering.
    /// The renderer uses the volume inputs for solid subsurface and
    /// transmission transport. Geometry supplies the shading normal and tangent.
    ///
    /// Missing serialized inputs use the OpenPBR defaults. Legacy scenes with
    /// `specular_ior_level` fold twice that value into `specular_weight`.
    pub struct OpenPbrParams;
    /// Weight of the dielectric base and conductor normal-incidence color.
    base_weight: f32 = 1.0,
    /// Base color in linear RGB.
    base_color: [f32; 3] = [0.8; 3],
    /// Oren–Nayar diffuse roughness.
    base_diffuse_roughness: f32 = 0.0,
    /// Fraction of the base treated as a conductor.
    base_metalness: f32 = 0.0,
    /// Multiplier on dielectric normal-incidence reflectance. The conductor uses this capped at one.
    specular_weight: f32 = 1.0,
    /// Exterior dielectric reflection tint and conductor F82 edge tint in linear RGB.
    specular_color: [f32; 3] = [1.0; 3],
    /// Perceptual specular roughness. Isotropic GGX alpha is its square.
    specular_roughness: f32 = 0.3,
    /// GGX anisotropy, narrowing the distribution along the bitangent.
    specular_roughness_anisotropy: f32 = 0.0,
    /// Nominal interior index of refraction.
    specular_ior: f32 = 1.5,
    /// Fraction of the dielectric base available for transmission.
    transmission_weight: f32 = 0.0,
    /// Transmission color at the reference depth, or interface tint at zero depth.
    transmission_color: [f32; 3] = [1.0; 3],
    /// Reference depth for volume attenuation in scene units.
    transmission_depth: f32 = 0.0,
    /// Volume scattering coefficient scaled by the reference depth, in linear RGB.
    transmission_scatter: [f32; 3] = [0.0; 3],
    /// Volume scattering asymmetry.
    transmission_scatter_anisotropy: f32 = 0.0,
    /// Strength of chromatic dispersion.
    transmission_dispersion_scale: f32 = 0.0,
    /// Abbe number controlling chromatic dispersion.
    transmission_dispersion_abbe_number: f32 = 20.0,
    /// Weight of the subsurface scattering layer.
    subsurface_weight: f32 = 0.0,
    /// Subsurface scattering color in linear RGB.
    subsurface_color: [f32; 3] = [0.8; 3],
    /// Subsurface scattering radius in scene units.
    subsurface_radius: f32 = 1.0,
    /// Per-channel multiplier on the subsurface scattering radius.
    subsurface_radius_scale: [f32; 3] = [1.0, 0.5, 0.25],
    /// Subsurface scattering asymmetry.
    subsurface_scatter_anisotropy: f32 = 0.0,
    /// Weight of the coat layer.
    coat_weight: f32 = 0.0,
    /// Coat transmittance in linear RGB.
    coat_color: [f32; 3] = [1.0; 3],
    /// Perceptual roughness of the coat.
    coat_roughness: f32 = 0.0,
    /// GGX anisotropy of the coat.
    coat_roughness_anisotropy: f32 = 0.0,
    /// Index of refraction of the coat.
    coat_ior: f32 = 1.6,
    /// Strength of substrate darkening beneath the coat.
    coat_darkening: f32 = 1.0,
    /// Weight of the fuzz layer.
    fuzz_weight: f32 = 0.0,
    /// Fuzz scattering color in linear RGB.
    fuzz_color: [f32; 3] = [1.0; 3],
    /// Perceptual roughness of fuzz.
    fuzz_roughness: f32 = 0.5,
    /// Weight of the thin-film interference effect.
    thin_film_weight: f32 = 0.0,
    /// Thickness of the film in micrometers.
    thin_film_thickness: f32 = 0.5,
    /// Index of refraction of the film.
    thin_film_ior: f32 = 1.4,
    /// Surface emission luminance in nit.
    emission_luminance: f32 = 0.0,
    /// Surface emission color in linear RGB.
    emission_color: [f32; 3] = [1.0; 3],
    /// Probability that the surface is present, independent of BSDF transmission.
    geometry_opacity: f32 = 1.0,
    /// Whether the surface represents a thin sheet.
    geometry_thin_walled: bool = false,
}

impl<'de> Deserialize<'de> for OpenPbrParams {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = Wire::deserialize(deserializer)?;
        let specular_ior_level = wire.specular_ior_level;
        let mut params = Self::from(wire);
        params.validate().map_err(de::Error::custom)?;
        if !(0.0..=1.0).contains(&specular_ior_level) {
            return Err(de::Error::custom(
                "legacy specular IOR level must be in [0, 1]",
            ));
        }
        params.specular_weight *= 2.0 * specular_ior_level;
        if !params.specular_weight.is_finite() {
            return Err(de::Error::custom(
                "migrated specular weight exceeds the finite range",
            ));
        }
        Ok(params)
    }
}

impl OpenPbrParams {
    /// Validates the hard ranges of all uniform OpenPBR inputs.
    ///
    /// # Errors
    ///
    /// Returns an error if any input is non-finite or falls outside its range.
    pub fn validate(&self) -> Result<(), InvalidMaterial> {
        let unit = [
            self.base_weight,
            self.base_diffuse_roughness,
            self.base_metalness,
            self.specular_roughness,
            self.specular_roughness_anisotropy,
            self.transmission_weight,
            self.transmission_dispersion_scale,
            self.subsurface_weight,
            self.coat_weight,
            self.coat_roughness,
            self.coat_roughness_anisotropy,
            self.coat_darkening,
            self.fuzz_weight,
            self.fuzz_roughness,
            self.thin_film_weight,
            self.geometry_opacity,
        ];
        let unit_colors = [
            self.base_color,
            self.specular_color,
            self.transmission_color,
            self.transmission_scatter,
            self.subsurface_color,
            self.subsurface_radius_scale,
            self.coat_color,
            self.fuzz_color,
        ];
        let signed = [
            self.transmission_scatter_anisotropy,
            self.subsurface_scatter_anisotropy,
        ];
        let positive = [
            self.specular_ior,
            self.transmission_dispersion_abbe_number,
            self.coat_ior,
            self.thin_film_ior,
        ];
        let nonnegative = [
            self.specular_weight,
            self.transmission_depth,
            self.subsurface_radius,
            self.thin_film_thickness,
            self.emission_luminance,
        ];
        let unit = unit.into_iter().chain(unit_colors.into_iter().flatten());
        let nonnegative = nonnegative.into_iter().chain(self.emission_color);
        if unit
            .clone()
            .chain(signed)
            .chain(positive)
            .chain(nonnegative.clone())
            .any(|v| !v.is_finite())
        {
            return Err(InvalidMaterial(
                "material parameters must contain only finite floats",
            ));
        }
        if unit.into_iter().any(|v| !(0.0..=1.0).contains(&v)) {
            return Err(InvalidMaterial("bounded OpenPBR inputs must be in [0, 1]"));
        }
        if signed.into_iter().any(|v| !(-1.0..=1.0).contains(&v)) {
            return Err(InvalidMaterial("scattering anisotropy must be in [-1, 1]"));
        }
        if positive.into_iter().any(|v| v <= 0.0) {
            return Err(InvalidMaterial(
                "indices of refraction and Abbe number must be positive",
            ));
        }
        if nonnegative.into_iter().any(|v| v < 0.0) {
            return Err(InvalidMaterial(
                "OpenPBR weights, lengths, and emission must be nonnegative",
            ));
        }
        Ok(())
    }
}
