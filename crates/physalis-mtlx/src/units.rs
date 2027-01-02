//! MaterialX distance and luminance unit conversions.

use std::f64::consts::PI;

/// Physical unit category of an OpenPBR parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnitKind {
    /// Dimensionless parameter.
    None,
    /// Distance stored in Physalis scene units (`transmission_depth`, `subsurface_radius`).
    DistanceScene,
    /// Distance stored in micrometers (`thin_film_thickness`).
    DistanceMicrometer,
    /// Luminance stored in nit (`cd/m^2`) (`emission_luminance`).
    LuminanceNit,
}

/// Supported distance units and their exact scale in meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DistanceUnit {
    pub canonical: &'static str,
    pub meters: f64,
}

const DISTANCE_UNITS: &[(&str, f64)] = &[
    ("nanometer", 1e-9),
    ("micrometer", 1e-6),
    ("millimeter", 1e-3),
    ("centimeter", 1e-2),
    ("decimeter", 1e-1),
    ("meter", 1.0),
    ("kilometer", 1e3),
    ("inch", 0.0254),
    ("foot", 0.3048),
    ("yard", 0.9144),
    ("mile", 1609.344),
];

impl DistanceUnit {
    /// Parses a MaterialX 1.39 distance unit name or standard SI/imperial abbreviation.
    #[must_use]
    pub(crate) fn parse(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        let (canonical, meters) = match trimmed {
            "nanometer" | "nanometre" | "nm" => ("nanometer", 1e-9),
            "micrometer" | "micrometre" | "um" | "µm" | "μm" => ("micrometer", 1e-6),
            "millimeter" | "millimetre" | "mm" => ("millimeter", 1e-3),
            "centimeter" | "centimetre" | "cm" => ("centimeter", 1e-2),
            "decimeter" | "decimetre" | "dm" => ("decimeter", 1e-1),
            "meter" | "metre" | "m" => ("meter", 1.0),
            "kilometer" | "kilometre" | "km" => ("kilometer", 1e3),
            "inch" | "in" => ("inch", 0.0254),
            "foot" | "ft" => ("foot", 0.3048),
            "yard" | "yd" => ("yard", 0.9144),
            "mile" | "mi" => ("mile", 1609.344),
            _ => return None,
        };
        Some(Self { canonical, meters })
    }
}

/// Supported luminance units and their scale in nit (`cd/m^2`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LuminanceUnit {
    pub canonical: &'static str,
    pub nits: f64,
}

impl LuminanceUnit {
    /// Parses a MaterialX luminance unit name.
    #[must_use]
    pub(crate) fn parse(name: &str) -> Option<Self> {
        let trimmed = name.trim();
        let (canonical, nits) = match trimmed {
            "nit" | "cd/m^2" | "cd/m2" | "candela_per_square_meter" => ("nit", 1.0),
            "stilb" | "sb" | "cd/cm^2" | "cd/cm2" => ("stilb", 10_000.0),
            "lambert" | "L" => ("lambert", 10_000.0 / PI),
            "footlambert" | "fL" => ("footlambert", 1.0 / (PI * 0.3048 * 0.3048)),
            _ => return None,
        };
        Some(Self { canonical, nits })
    }
}

/// Converts a distance value from `unit` to Physalis scene units.
///
/// Returns `None` if conversion overflows `f32` or produces a non-finite result.
#[must_use]
pub(crate) fn distance_to_scene_units(
    value: f32,
    unit: Option<DistanceUnit>,
    meters_per_scene_unit: f64,
) -> Option<f32> {
    let Some(unit) = unit else {
        return Some(value);
    };
    if value == 0.0 || (unit.meters - meters_per_scene_unit).abs() == 0.0 {
        return Some(value);
    }
    let converted = (f64::from(value) * (unit.meters / meters_per_scene_unit)) as f32;
    if converted.is_finite() {
        Some(if converted == 0.0 || converted.is_subnormal() {
            0.0
        } else {
            converted
        })
    } else {
        None
    }
}

/// Converts a thin-film thickness value from `unit` (default micrometer) to micrometers.
///
/// Returns `None` if conversion overflows `f32` or produces a non-finite result.
#[must_use]
pub(crate) fn distance_to_micrometers(value: f32, unit: Option<DistanceUnit>) -> Option<f32> {
    let Some(unit) = unit else {
        return Some(value);
    };
    if value == 0.0 || unit.canonical == "micrometer" {
        return Some(value);
    }
    let converted = (f64::from(value) * (unit.meters / 1e-6)) as f32;
    if converted.is_finite() {
        Some(if converted == 0.0 || converted.is_subnormal() {
            0.0
        } else {
            converted
        })
    } else {
        None
    }
}

/// Converts a luminance value from `unit` (default nit) to nit (`cd/m^2`).
///
/// Returns `None` if conversion overflows `f32` or produces a non-finite result.
#[must_use]
pub(crate) fn luminance_to_nits(value: f32, unit: Option<LuminanceUnit>) -> Option<f32> {
    let Some(unit) = unit else {
        return Some(value);
    };
    if value == 0.0 || unit.canonical == "nit" {
        return Some(value);
    }
    let converted = (f64::from(value) * unit.nits) as f32;
    if converted.is_finite() {
        Some(if converted == 0.0 || converted.is_subnormal() {
            0.0
        } else {
            converted
        })
    } else {
        None
    }
}

/// Selects the canonical MaterialX distance unit and value for exporting a scene-unit length.
///
/// When `meters_per_scene_unit` matches a standard MaterialX distance unit exactly, the value is
/// exported directly in that unit to preserve bit-exact round-trips. Otherwise, the value is
/// scaled to meters, flushing subnormal results to zero.
#[must_use]
pub(crate) fn scene_distance_export_unit(
    scene_value: f32,
    meters_per_scene_unit: f64,
) -> Option<(&'static str, f32)> {
    for &(name, meters) in DISTANCE_UNITS {
        if (meters_per_scene_unit - meters).abs() == 0.0 {
            return Some((name, scene_value));
        }
    }
    let meters = (f64::from(scene_value) * meters_per_scene_unit) as f32;
    if meters.is_finite() {
        let meters = if meters == 0.0 || meters.is_subnormal() {
            0.0
        } else {
            meters
        };
        Some(("meter", meters))
    } else {
        None
    }
}

/// Validates that `meters_per_scene_unit` is finite, positive, and non-subnormal.
#[must_use]
pub(crate) fn is_valid_scene_unit_scale(meters_per_scene_unit: f64) -> bool {
    meters_per_scene_unit.is_finite()
        && !meters_per_scene_unit.is_subnormal()
        && meters_per_scene_unit > 0.0
}

#[cfg(test)]
mod tests {
    use physalis_bsdf::OpenPbrParams;

    use super::*;
    use crate::{
        ExportOptions, ParseOptions, export_openpbr_with_options, parse_openpbr_with_options,
    };

    #[test]
    fn nonstandard_scale_flushes_subnormal_meters_before_round_trip() {
        let meters_per_scene_unit = 0.5;
        let min_normal = f32::MIN_POSITIVE;
        let material = OpenPbrParams {
            transmission_depth: min_normal,
            subsurface_radius: 2.0 * min_normal,
            ..OpenPbrParams::default()
        };
        assert_eq!(
            scene_distance_export_unit(material.transmission_depth, meters_per_scene_unit),
            Some(("meter", 0.0))
        );
        assert_eq!(
            scene_distance_export_unit(material.subsurface_radius, meters_per_scene_unit),
            Some(("meter", min_normal))
        );
        let source = export_openpbr_with_options(
            &material,
            &ExportOptions {
                meters_per_scene_unit,
                ..ExportOptions::default()
            },
        )
        .unwrap();
        let imported = parse_openpbr_with_options(
            &source,
            &ParseOptions {
                meters_per_scene_unit,
                ..ParseOptions::default()
            },
        )
        .unwrap();
        assert_eq!(imported.params.transmission_depth, 0.0);
        assert_eq!(
            imported.params.subsurface_radius,
            material.subsurface_radius
        );
    }
}
