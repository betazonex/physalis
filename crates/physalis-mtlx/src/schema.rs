//! OpenPBR Surface 1.1.1 parameter schema and validation helpers.

use physalis_bsdf::OpenPbrParams;

use crate::units::UnitKind;

/// Domain constraint for scalar float inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FloatRange {
    /// Bounded `[0, 1]`.
    Unit,
    /// Bounded `[-1, 1]`.
    SignedUnit,
    /// Strictly positive `(0, +inf)`.
    Positive,
    /// Non-negative `[0, +inf)`.
    NonNegative,
}

impl FloatRange {
    #[must_use]
    pub(crate) fn contains(self, value: f32) -> bool {
        match self {
            Self::Unit => (0.0..=1.0).contains(&value),
            Self::SignedUnit => (-1.0..=1.0).contains(&value),
            Self::Positive => value > 0.0,
            Self::NonNegative => value >= 0.0,
        }
    }

    #[must_use]
    pub(crate) const fn description(self) -> &'static str {
        match self {
            Self::Unit => "must be in [0, 1]",
            Self::SignedUnit => "must be in [-1, 1]",
            Self::Positive => "must be strictly positive (> 0)",
            Self::NonNegative => "must be non-negative (>= 0)",
        }
    }
}

/// Color semantics for `color3` inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColorMode {
    /// Color-managed reflectance / albedo in `[0, 1]`.
    Reflectance,
    /// Color-managed emission tint in `[0, +inf)`.
    Emission,
    /// Non-color data (`colorspace="none"`) in `[0, 1]`, e.g. `subsurface_radius_scale`.
    DataUnit,
}

/// Specification of a single uniform OpenPBR 1.1.1 input.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ParamKind {
    Float {
        range: FloatRange,
        unit: UnitKind,
        get: fn(&OpenPbrParams) -> f32,
        set: fn(&mut OpenPbrParams, f32),
    },
    Color3 {
        mode: ColorMode,
        get: fn(&OpenPbrParams) -> [f32; 3],
        set: fn(&mut OpenPbrParams, [f32; 3]),
    },
    Boolean {
        get: fn(&OpenPbrParams) -> bool,
        set: fn(&mut OpenPbrParams, bool),
    },
}

/// Canonical OpenPBR 1.1.1 uniform input descriptor.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ParamSpec {
    pub name: &'static str,
    pub kind: ParamKind,
}

impl ParamSpec {
    #[must_use]
    pub(crate) const fn mtlx_type(&self) -> &'static str {
        match self.kind {
            ParamKind::Float { .. } => "float",
            ParamKind::Color3 { .. } => "color3",
            ParamKind::Boolean { .. } => "boolean",
        }
    }

    #[must_use]
    pub(crate) const fn unit_kind(&self) -> UnitKind {
        match self.kind {
            ParamKind::Float { unit, .. } => unit,
            ParamKind::Color3 { .. } | ParamKind::Boolean { .. } => UnitKind::None,
        }
    }
}

macro_rules! float_param {
    ($field:ident, $range:expr, $unit:expr) => {
        ParamSpec {
            name: stringify!($field),
            kind: ParamKind::Float {
                range: $range,
                unit: $unit,
                get: |p| p.$field,
                set: |p, v| p.$field = v,
            },
        }
    };
}

macro_rules! color_param {
    ($field:ident, $mode:expr) => {
        ParamSpec {
            name: stringify!($field),
            kind: ParamKind::Color3 {
                mode: $mode,
                get: |p| p.$field,
                set: |p, v| p.$field = v,
            },
        }
    };
}

macro_rules! bool_param {
    ($field:ident) => {
        ParamSpec {
            name: stringify!($field),
            kind: ParamKind::Boolean {
                get: |p| p.$field,
                set: |p, v| p.$field = v,
            },
        }
    };
}

/// All 37 uniform OpenPBR Surface 1.1.1 inputs in canonical specification order.
pub(crate) const OPENPBR_PARAMS: &[ParamSpec] = &[
    float_param!(base_weight, FloatRange::Unit, UnitKind::None),
    color_param!(base_color, ColorMode::Reflectance),
    float_param!(base_diffuse_roughness, FloatRange::Unit, UnitKind::None),
    float_param!(base_metalness, FloatRange::Unit, UnitKind::None),
    float_param!(specular_weight, FloatRange::NonNegative, UnitKind::None),
    color_param!(specular_color, ColorMode::Reflectance),
    float_param!(specular_roughness, FloatRange::Unit, UnitKind::None),
    float_param!(
        specular_roughness_anisotropy,
        FloatRange::Unit,
        UnitKind::None
    ),
    float_param!(specular_ior, FloatRange::Positive, UnitKind::None),
    float_param!(transmission_weight, FloatRange::Unit, UnitKind::None),
    color_param!(transmission_color, ColorMode::Reflectance),
    float_param!(
        transmission_depth,
        FloatRange::NonNegative,
        UnitKind::DistanceScene
    ),
    color_param!(transmission_scatter, ColorMode::Reflectance),
    float_param!(
        transmission_scatter_anisotropy,
        FloatRange::SignedUnit,
        UnitKind::None
    ),
    float_param!(
        transmission_dispersion_scale,
        FloatRange::Unit,
        UnitKind::None
    ),
    float_param!(
        transmission_dispersion_abbe_number,
        FloatRange::Positive,
        UnitKind::None
    ),
    float_param!(subsurface_weight, FloatRange::Unit, UnitKind::None),
    color_param!(subsurface_color, ColorMode::Reflectance),
    float_param!(
        subsurface_radius,
        FloatRange::NonNegative,
        UnitKind::DistanceScene
    ),
    color_param!(subsurface_radius_scale, ColorMode::DataUnit),
    float_param!(
        subsurface_scatter_anisotropy,
        FloatRange::SignedUnit,
        UnitKind::None
    ),
    float_param!(coat_weight, FloatRange::Unit, UnitKind::None),
    color_param!(coat_color, ColorMode::Reflectance),
    float_param!(coat_roughness, FloatRange::Unit, UnitKind::None),
    float_param!(coat_roughness_anisotropy, FloatRange::Unit, UnitKind::None),
    float_param!(coat_ior, FloatRange::Positive, UnitKind::None),
    float_param!(coat_darkening, FloatRange::Unit, UnitKind::None),
    float_param!(fuzz_weight, FloatRange::Unit, UnitKind::None),
    color_param!(fuzz_color, ColorMode::Reflectance),
    float_param!(fuzz_roughness, FloatRange::Unit, UnitKind::None),
    float_param!(thin_film_weight, FloatRange::Unit, UnitKind::None),
    float_param!(
        thin_film_thickness,
        FloatRange::NonNegative,
        UnitKind::DistanceMicrometer
    ),
    float_param!(thin_film_ior, FloatRange::Positive, UnitKind::None),
    float_param!(
        emission_luminance,
        FloatRange::NonNegative,
        UnitKind::LuminanceNit
    ),
    color_param!(emission_color, ColorMode::Emission),
    float_param!(geometry_opacity, FloatRange::Unit, UnitKind::None),
    bool_param!(geometry_thin_walled),
];

/// OpenPBR 1.1.1 geometry vector3 inputs supplied by mesh geometry in Physalis.
pub(crate) const GEOMETRY_VECTOR_INPUTS: &[&str] = &[
    "geometry_normal",
    "geometry_coat_normal",
    "geometry_tangent",
    "geometry_coat_tangent",
];

/// Looks up a supported OpenPBR 1.1.1 uniform parameter by MaterialX input name.
#[must_use]
pub(crate) fn find_param(name: &str) -> Option<&'static ParamSpec> {
    OPENPBR_PARAMS.iter().find(|spec| spec.name == name)
}

/// Checks whether a parameter contains any subnormal `f32` values.
#[must_use]
pub(crate) fn find_subnormal_field(params: &OpenPbrParams) -> Option<&'static str> {
    for spec in OPENPBR_PARAMS {
        match spec.kind {
            ParamKind::Float { get, .. } => {
                if get(params).is_subnormal() {
                    return Some(spec.name);
                }
            }
            ParamKind::Color3 { get, .. } => {
                if get(params).into_iter().any(f32::is_subnormal) {
                    return Some(spec.name);
                }
            }
            ParamKind::Boolean { .. } => {}
        }
    }
    None
}
