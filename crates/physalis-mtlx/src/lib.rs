//! Pure-Rust MaterialX 1.39 interchange for the OpenPBR Surface 1.1.1 uniform subset.
//!
//! This crate parses and exports MaterialX 1.39 documents containing `<surfacematerial>` and
//! `<open_pbr_surface>` elements with uniform scalar, `color3`, and `boolean` inputs. It converts
//! distance units (`meters_per_scene_unit`, micrometers for `thin_film_thickness`), luminance
//! units (`nit`), and color spaces (`lin_rec709`, `acescg` / `lin_ap1`, `srgb_texture`, `none`)
//! into Physalis's working linear Rec.709 representation.
//!
//! Security limits are enforced unconditionally: documents larger than [`MAX_DOCUMENT_BYTES`]
//! (16 MiB), XML DTD/XXE declarations, `<xi:include>` directives, duplicate names, unresolved
//! references, and non-finite or subnormal floating-point values are rejected with structured
//! [`MtlxError`] diagnostics carrying 1-based line and column locations.

mod color;
mod error;
mod reader;
mod schema;
mod units;
mod writer;

use physalis_bsdf::OpenPbrParams;
use serde::{Deserialize, Serialize};

pub use color::{ColorSpace, to_lin_rec709};
pub use error::{MtlxError, MtlxWarning, MtlxWarningKind, SourcePos};

/// Maximum allowed MaterialX document size in bytes (16 MiB).
pub const MAX_DOCUMENT_BYTES: usize = 16 * 1024 * 1024;

/// How to select a single material when parsing a MaterialX document.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum MaterialSelection {
    /// Require a single unambiguous material; errors if multiple exist.
    #[default]
    Single,
    /// Select the first material in document order when multiple exist.
    First,
    /// Select a material or shader node by exact `name`.
    Named(String),
}

/// Options controlling MaterialX parsing and unit/colorspace conversion.
#[derive(Debug, Clone, PartialEq)]
pub struct ParseOptions {
    /// Physical length of one Physalis scene unit in meters (default: `1.0`).
    pub meters_per_scene_unit: f64,
    /// Fallback color space when the `<materialx>` element omits `colorspace` (default: [`ColorSpace::LinRec709`]).
    pub default_colorspace: ColorSpace,
    /// Material selection rule for single-material entry points (default: [`MaterialSelection::Single`]).
    pub selection: MaterialSelection,
}

impl Default for ParseOptions {
    fn default() -> Self {
        Self {
            meters_per_scene_unit: 1.0,
            default_colorspace: ColorSpace::LinRec709,
            selection: MaterialSelection::Single,
        }
    }
}

/// Options controlling canonical MaterialX 1.39 export.
#[derive(Debug, Clone, PartialEq)]
pub struct ExportOptions {
    /// Name of the exported `<surfacematerial>` element (default: `"PhysalisMaterial"`).
    pub material_name: String,
    /// Name of the exported `<open_pbr_surface>` element (default: `"SR_PhysalisMaterial"`).
    pub shader_name: String,
    /// Physical length of one Physalis scene unit in meters (default: `1.0`).
    pub meters_per_scene_unit: f64,
    /// Omit inputs whose values match the OpenPBR 1.1.1 specification defaults (default: `false`).
    pub omit_defaults: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            material_name: "PhysalisMaterial".into(),
            shader_name: "SR_PhysalisMaterial".into(),
            meters_per_scene_unit: 1.0,
            omit_defaults: false,
        }
    }
}

/// A parsed OpenPBR 1.1.1 material together with MaterialX metadata and import warnings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MtlxMaterial {
    /// Name of the enclosing `<surfacematerial>` node, if present.
    pub material_name: Option<String>,
    /// Name of the `<open_pbr_surface>` shader node.
    pub shader_name: String,
    /// Converted OpenPBR 1.1.1 uniform parameters in Physalis's working space.
    pub params: OpenPbrParams,
    /// Non-fatal warnings collected while parsing this material.
    pub warnings: Vec<MtlxWarning>,
}

impl MtlxMaterial {
    /// Returns the `<surfacematerial>` name when present, otherwise the `<open_pbr_surface>` name.
    #[must_use]
    pub fn display_name(&self) -> &str {
        self.material_name.as_deref().unwrap_or(&self.shader_name)
    }
}

/// A parsed MaterialX 1.39 document containing one or more OpenPBR materials.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MtlxDocument {
    /// Declared MaterialX version string (for example, `"1.39"`).
    pub version: String,
    /// Resolved document-level color space.
    pub colorspace: ColorSpace,
    /// Parsed OpenPBR materials in document order.
    pub materials: Vec<MtlxMaterial>,
    /// Document-level warnings collected from `<materialx>`.
    pub warnings: Vec<MtlxWarning>,
}

impl MtlxDocument {
    /// Selects a single material from the document according to `selection`.
    ///
    /// # Errors
    ///
    /// Returns [`MtlxError::NoMaterialFound`], [`MtlxError::AmbiguousMaterial`], or
    /// [`MtlxError::MaterialNotFound`] if the selection cannot be resolved unambiguously.
    pub fn select_material(
        &self,
        selection: &MaterialSelection,
    ) -> Result<&MtlxMaterial, MtlxError> {
        if self.materials.is_empty() {
            return Err(MtlxError::NoMaterialFound);
        }
        match selection {
            MaterialSelection::Single => {
                if self.materials.len() == 1 {
                    Ok(&self.materials[0])
                } else {
                    Err(MtlxError::AmbiguousMaterial {
                        available: self.material_names(),
                    })
                }
            }
            MaterialSelection::First => Ok(&self.materials[0]),
            MaterialSelection::Named(target) => {
                if let Some(found) = self
                    .materials
                    .iter()
                    .find(|m| m.material_name.as_deref() == Some(target.as_str()))
                {
                    return Ok(found);
                }
                if let Some(found) = self.materials.iter().find(|m| m.shader_name == *target) {
                    return Ok(found);
                }
                Err(MtlxError::MaterialNotFound {
                    requested: target.clone(),
                    available: self.material_names(),
                })
            }
        }
    }

    /// Returns the display names of all materials in document order.
    #[must_use]
    pub fn material_names(&self) -> Vec<String> {
        self.materials
            .iter()
            .map(|m| m.display_name().to_owned())
            .collect()
    }
}

/// Parses a MaterialX 1.39 document containing all OpenPBR materials and document metadata.
///
/// # Errors
///
/// Returns a structured [`MtlxError`] if the document violates size/security limits, XML syntax,
/// MaterialX 1.39 structure, OpenPBR 1.1.1 parameter domains, or uses unsupported features such as
/// texture/nodegraph connections.
pub fn parse_document(document: &str, options: &ParseOptions) -> Result<MtlxDocument, MtlxError> {
    reader::parse_document(document, options)
}

/// Parses a single OpenPBR 1.1.1 material from a MaterialX 1.39 document with custom options.
///
/// Document-level warnings are merged into the returned [`MtlxMaterial::warnings`].
///
/// # Errors
///
/// Returns [`MtlxError`] on parse/validation errors or if material selection fails.
pub fn parse_openpbr_with_options(
    document: &str,
    options: &ParseOptions,
) -> Result<MtlxMaterial, MtlxError> {
    let parsed = reader::parse_document(document, options)?;
    let selected = parsed.select_material(&options.selection)?.clone();
    let mut warnings = parsed.warnings;
    warnings.extend(selected.warnings);
    Ok(MtlxMaterial {
        warnings,
        ..selected
    })
}

/// Parses a single OpenPBR 1.1.1 material from a MaterialX 1.39 document using default options.
///
/// # Errors
///
/// Returns [`MtlxError`] if parsing fails, the document contains zero or multiple materials, or
/// any parameter is invalid or unsupported.
pub fn parse_openpbr(document: &str) -> Result<OpenPbrParams, MtlxError> {
    Ok(parse_openpbr_with_options(document, &ParseOptions::default())?.params)
}

/// Exports an OpenPBR 1.1.1 material as a canonical MaterialX 1.39 XML document with custom options.
///
/// # Errors
///
/// Returns [`MtlxError::InvalidOptions`] if the material contains invalid/subnormal values or
/// export options are invalid.
pub fn export_openpbr_with_options(
    material: &OpenPbrParams,
    options: &ExportOptions,
) -> Result<String, MtlxError> {
    writer::export_openpbr(material, options)
}

/// Exports an OpenPBR 1.1.1 material as a canonical MaterialX 1.39 XML document using default options.
///
/// # Errors
///
/// Returns [`MtlxError::InvalidOptions`] if the material fails validation or contains subnormal floats.
pub fn export_openpbr(material: &OpenPbrParams) -> Result<String, MtlxError> {
    writer::export_openpbr(material, &ExportOptions::default())
}
