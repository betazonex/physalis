//! Deterministic, canonical MaterialX 1.39 XML writer.

use std::fmt::Write as _;

use physalis_bsdf::OpenPbrParams;

use crate::{
    ExportOptions,
    error::MtlxError,
    schema::{ColorMode, OPENPBR_PARAMS, ParamKind, find_subnormal_field},
    units::{UnitKind, is_valid_scene_unit_scale, scene_distance_export_unit},
};

/// Exports an OpenPBR 1.1.1 material as a canonical MaterialX 1.39 XML document.
pub(crate) fn export_openpbr(
    material: &OpenPbrParams,
    options: &ExportOptions,
) -> Result<String, MtlxError> {
    material
        .validate()
        .map_err(|err| MtlxError::InvalidOptions {
            message: format!("cannot export invalid OpenPBR material: {err}"),
        })?;
    if let Some(field) = find_subnormal_field(material) {
        return Err(MtlxError::InvalidOptions {
            message: format!(
                "cannot export OpenPBR material: field '{field}' contains a subnormal float"
            ),
        });
    }
    if !is_valid_scene_unit_scale(options.meters_per_scene_unit) {
        return Err(MtlxError::InvalidOptions {
            message: "meters_per_scene_unit must be a finite, positive, non-subnormal number"
                .into(),
        });
    }
    validate_xml_name("material_name", &options.material_name)?;
    validate_xml_name("shader_name", &options.shader_name)?;
    if options.material_name == options.shader_name {
        return Err(MtlxError::InvalidOptions {
            message: "material_name and shader_name must be distinct in MaterialX document scope"
                .into(),
        });
    }

    let defaults = OpenPbrParams::default();
    let mut out = String::with_capacity(2048);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<materialx version=\"1.39\" colorspace=\"lin_rec709\">\n");

    out.push_str("  <open_pbr_surface name=\"");
    push_xml_escaped(&mut out, &options.shader_name);
    out.push_str("\" type=\"surfaceshader\">\n");

    for spec in OPENPBR_PARAMS {
        match spec.kind {
            ParamKind::Float { unit, get, .. } => {
                let value = get(material);
                if options.omit_defaults && value == get(&defaults) {
                    continue;
                }
                out.push_str("    <input name=\"");
                out.push_str(spec.name);
                out.push_str("\" type=\"float\" value=\"");
                match unit {
                    UnitKind::None => {
                        push_canonical_f32(&mut out, value);
                        out.push_str("\" />\n");
                    }
                    UnitKind::DistanceScene => {
                        let (unit_name, exported_value) =
                            scene_distance_export_unit(value, options.meters_per_scene_unit)
                                .ok_or_else(|| MtlxError::InvalidOptions {
                                    message: format!(
                                        "cannot export '{0}': unit scaling overflowed finite f32",
                                        spec.name
                                    ),
                                })?;
                        push_canonical_f32(&mut out, exported_value);
                        out.push_str("\" unittype=\"distance\" unit=\"");
                        out.push_str(unit_name);
                        out.push_str("\" />\n");
                    }
                    UnitKind::DistanceMicrometer => {
                        push_canonical_f32(&mut out, value);
                        out.push_str("\" unittype=\"distance\" unit=\"micrometer\" />\n");
                    }
                    UnitKind::LuminanceNit => {
                        push_canonical_f32(&mut out, value);
                        out.push_str("\" unittype=\"luminance\" unit=\"nit\" />\n");
                    }
                }
            }
            ParamKind::Color3 { mode, get, .. } => {
                let rgb = get(material);
                if options.omit_defaults && rgb == get(&defaults) {
                    continue;
                }
                out.push_str("    <input name=\"");
                out.push_str(spec.name);
                out.push_str("\" type=\"color3\" value=\"");
                push_canonical_f32(&mut out, rgb[0]);
                out.push_str(", ");
                push_canonical_f32(&mut out, rgb[1]);
                out.push_str(", ");
                push_canonical_f32(&mut out, rgb[2]);
                match mode {
                    ColorMode::DataUnit => {
                        out.push_str("\" colorspace=\"none\" />\n");
                    }
                    ColorMode::Reflectance | ColorMode::Emission => {
                        out.push_str("\" />\n");
                    }
                }
            }
            ParamKind::Boolean { get, .. } => {
                let value = get(material);
                if options.omit_defaults && value == get(&defaults) {
                    continue;
                }
                out.push_str("    <input name=\"");
                out.push_str(spec.name);
                out.push_str("\" type=\"boolean\" value=\"");
                out.push_str(if value { "true" } else { "false" });
                out.push_str("\" />\n");
            }
        }
    }

    out.push_str("  </open_pbr_surface>\n");
    out.push_str("  <surfacematerial name=\"");
    push_xml_escaped(&mut out, &options.material_name);
    out.push_str("\" type=\"material\">\n");
    out.push_str("    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"");
    push_xml_escaped(&mut out, &options.shader_name);
    out.push_str("\" />\n");
    out.push_str("  </surfacematerial>\n");
    out.push_str("</materialx>\n");
    Ok(out)
}

fn validate_xml_name(field: &str, name: &str) -> Result<(), MtlxError> {
    if name.trim().is_empty() {
        return Err(MtlxError::InvalidOptions {
            message: format!("{field} must not be empty"),
        });
    }
    if name.chars().any(is_illegal_xml_char) {
        return Err(MtlxError::InvalidOptions {
            message: format!("{field} contains characters forbidden in XML 1.0"),
        });
    }
    Ok(())
}

/// XML 1.0 valid character check (disallows control characters outside tab/LF/CR).
fn is_illegal_xml_char(ch: char) -> bool {
    let code = u32::from(ch);
    !(code == 0x9
        || code == 0xA
        || code == 0xD
        || (0x20..=0xD7FF).contains(&code)
        || (0xE000..=0xFFFD).contains(&code)
        || (0x10000..=0x10_FFFF).contains(&code))
}

fn push_xml_escaped(out: &mut String, text: &str) {
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' => out.push_str("&#9;"),
            '\n' => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            other => out.push(other),
        }
    }
}

/// Formats an `f32` using Rust's shortest exact round-trip representation without decimal noise.
fn push_canonical_f32(out: &mut String, value: f32) {
    let normalized = if value == 0.0 { 0.0 } else { value };
    let abs = normalized.abs();
    if normalized != 0.0 && !(1e-5..1e7).contains(&abs) {
        let _ = write!(out, "{normalized:e}");
    } else {
        let start = out.len();
        let _ = write!(out, "{normalized}");
        if !out[start..].contains('.') {
            out.push_str(".0");
        }
    }
}
