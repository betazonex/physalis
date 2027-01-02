//! Structured errors, warnings, and source locations for MaterialX I/O.

use std::{error::Error, fmt};

use roxmltree::TextPos;
use serde::{Deserialize, Serialize};

/// A 1-based line and column location in a MaterialX XML document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SourcePos {
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number in Unicode scalar values.
    pub column: u32,
}

impl From<TextPos> for SourcePos {
    fn from(pos: TextPos) -> Self {
        Self {
            line: pos.row,
            column: pos.col,
        }
    }
}

impl fmt::Display for SourcePos {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}", self.line, self.column)
    }
}

/// Structured category for a non-fatal MaterialX import warning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MtlxWarningKind {
    /// An unknown or unsupported uniform input was ignored.
    IgnoredInput,
    /// An unrecognized non-fatal XML attribute was ignored.
    IgnoredAttribute,
    /// A colorspace attribute on a non-color data input was ignored.
    IgnoredColorspace,
    /// A color converted from a wider gamut was clamped to the valid linear Rec.709 range.
    GamutClamped,
}

/// A non-fatal diagnostic collected while importing a MaterialX document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtlxWarning {
    /// Warning category.
    pub kind: MtlxWarningKind,
    /// Human-readable description of the warning.
    pub message: String,
    /// Source location in the XML document, if available.
    pub position: Option<SourcePos>,
}

impl MtlxWarning {
    pub(crate) fn new(
        kind: MtlxWarningKind,
        message: impl Into<String>,
        position: Option<SourcePos>,
    ) -> Self {
        Self {
            kind,
            message: message.into(),
            position,
        }
    }
}

impl fmt::Display for MtlxWarning {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(pos) = self.position {
            write!(
                formatter,
                "line {}, column {}: {}",
                pos.line, pos.column, self.message
            )
        } else {
            formatter.write_str(&self.message)
        }
    }
}

/// Structured error returned during MaterialX import or export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MtlxError {
    /// Input document exceeded the maximum allowed byte size.
    DocumentTooLarge {
        /// Actual input size in bytes.
        size: usize,
        /// Maximum permitted size in bytes.
        limit: usize,
    },
    /// XML parsing failed due to malformed syntax.
    XmlSyntax {
        /// Underlying XML parser error message.
        message: String,
        /// Source location of the syntax error, if available.
        position: Option<SourcePos>,
    },
    /// XML DTD or entity declarations are forbidden for security.
    DtdNotAllowed {
        /// Source location of the forbidden DTD declaration, if available.
        position: Option<SourcePos>,
    },
    /// XInclude directives are forbidden for security.
    XIncludeNotAllowed {
        /// Source location of the forbidden XInclude element.
        position: SourcePos,
    },
    /// Document structure violated MaterialX expectations.
    InvalidStructure {
        /// Description of the structural violation.
        message: String,
        /// Source location, if available.
        position: Option<SourcePos>,
    },
    /// MaterialX document version is not supported.
    UnsupportedVersion {
        /// Declared version string.
        version: String,
        /// Source location of the `<materialx>` element.
        position: SourcePos,
    },
    /// A required XML attribute was omitted.
    MissingAttribute {
        /// Element tag name.
        element: String,
        /// Missing attribute name.
        attribute: String,
        /// Source location of the element.
        position: SourcePos,
    },
    /// An XML attribute or input value had invalid syntax or arity.
    InvalidValue {
        /// Parameter or attribute name.
        field: String,
        /// Raw string value that failed to parse.
        value: String,
        /// Explanation of why the value is invalid.
        reason: String,
        /// Source location of the element.
        position: SourcePos,
    },
    /// A parameter value fell outside its valid OpenPBR domain.
    OutOfRange {
        /// Parameter name.
        field: String,
        /// Explanation of the domain violation.
        reason: String,
        /// Source location of the element, if available.
        position: Option<SourcePos>,
    },
    /// An input `type` attribute did not match the OpenPBR 1.1.1 specification.
    TypeMismatch {
        /// Input name.
        input: String,
        /// Expected MaterialX type.
        expected: &'static str,
        /// Actual MaterialX type found in the document.
        found: String,
        /// Source location of the input element.
        position: SourcePos,
    },
    /// Duplicate node, material, or input name within the same scope.
    DuplicateName {
        /// Scope in which the collision occurred.
        scope: String,
        /// Conflicting name.
        name: String,
        /// Source location of the duplicate declaration.
        position: SourcePos,
        /// Source location of the first declaration.
        first_position: SourcePos,
    },
    /// Reference to a node or output that does not exist in the document.
    UnresolvedReference {
        /// Unresolved target identifier.
        target: String,
        /// Source location of the referencing element.
        position: SourcePos,
    },
    /// Document uses a MaterialX feature outside the supported uniform OpenPBR subset.
    UnsupportedFeature {
        /// Short name of the unsupported feature.
        feature: String,
        /// Explanation of what is unsupported.
        detail: String,
        /// Source location of the element.
        position: SourcePos,
    },
    /// Color space name is not supported.
    UnsupportedColorspace {
        /// Unrecognized or unsupported colorspace identifier.
        colorspace: String,
        /// Source location of the element.
        position: SourcePos,
    },
    /// Unit or unit type is unsupported or incompatible with the input.
    UnsupportedUnit {
        /// Input name.
        input: String,
        /// Unsupported unit or unit type string.
        unit: String,
        /// Source location of the input element.
        position: SourcePos,
    },
    /// Document contains no OpenPBR surface material.
    NoMaterialFound,
    /// Document contains multiple materials and selection required a single material.
    AmbiguousMaterial {
        /// Available material or shader names in document order.
        available: Vec<String>,
    },
    /// Requested material or shader name was not found in the document.
    MaterialNotFound {
        /// Name requested by the caller.
        requested: String,
        /// Available material or shader names in document order.
        available: Vec<String>,
    },
    /// Invalid parser/exporter options or invalid material parameters on export.
    InvalidOptions {
        /// Explanation of the invalid option or material state.
        message: String,
    },
}

impl MtlxError {
    /// Returns the source line and column associated with this error, if any.
    #[must_use]
    pub const fn position(&self) -> Option<SourcePos> {
        match self {
            Self::XmlSyntax { position, .. }
            | Self::DtdNotAllowed { position }
            | Self::InvalidStructure { position, .. }
            | Self::OutOfRange { position, .. } => *position,
            Self::XIncludeNotAllowed { position }
            | Self::UnsupportedVersion { position, .. }
            | Self::MissingAttribute { position, .. }
            | Self::InvalidValue { position, .. }
            | Self::TypeMismatch { position, .. }
            | Self::DuplicateName { position, .. }
            | Self::UnresolvedReference { position, .. }
            | Self::UnsupportedFeature { position, .. }
            | Self::UnsupportedColorspace { position, .. }
            | Self::UnsupportedUnit { position, .. } => Some(*position),
            Self::DocumentTooLarge { .. }
            | Self::NoMaterialFound
            | Self::AmbiguousMaterial { .. }
            | Self::MaterialNotFound { .. }
            | Self::InvalidOptions { .. } => None,
        }
    }
}

fn fmt_pos_prefix(formatter: &mut fmt::Formatter<'_>, position: Option<SourcePos>) -> fmt::Result {
    if let Some(pos) = position {
        write!(formatter, "line {}, column {}: ", pos.line, pos.column)
    } else {
        Ok(())
    }
}

impl fmt::Display for MtlxError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DocumentTooLarge { size, limit } => {
                write!(
                    formatter,
                    "MaterialX document size ({size} bytes) exceeds maximum limit of {limit} bytes"
                )
            }
            Self::XmlSyntax { message, position } => {
                fmt_pos_prefix(formatter, *position)?;
                write!(formatter, "invalid XML syntax: {message}")
            }
            Self::DtdNotAllowed { position } => {
                fmt_pos_prefix(formatter, *position)?;
                formatter.write_str("XML DTD declarations are forbidden in MaterialX documents")
            }
            Self::XIncludeNotAllowed { position } => {
                fmt_pos_prefix(formatter, Some(*position))?;
                formatter.write_str(
                    "XInclude directives (<xi:include>) are forbidden in MaterialX documents",
                )
            }
            Self::InvalidStructure { message, position } => {
                fmt_pos_prefix(formatter, *position)?;
                write!(formatter, "invalid MaterialX structure: {message}")
            }
            Self::UnsupportedVersion { version, position } => {
                fmt_pos_prefix(formatter, Some(*position))?;
                write!(
                    formatter,
                    "unsupported MaterialX version '{version}' (expected 1.39)"
                )
            }
            Self::MissingAttribute {
                element,
                attribute,
                position,
            } => {
                fmt_pos_prefix(formatter, Some(*position))?;
                write!(
                    formatter,
                    "element '<{element}>' is missing required attribute '{attribute}'"
                )
            }
            Self::InvalidValue {
                field,
                value,
                reason,
                position,
            } => {
                fmt_pos_prefix(formatter, Some(*position))?;
                write!(formatter, "invalid value '{value}' for '{field}': {reason}")
            }
            Self::OutOfRange {
                field,
                reason,
                position,
            } => {
                fmt_pos_prefix(formatter, *position)?;
                write!(formatter, "value for '{field}' is out of range: {reason}")
            }
            Self::TypeMismatch {
                input,
                expected,
                found,
                position,
            } => {
                fmt_pos_prefix(formatter, Some(*position))?;
                write!(
                    formatter,
                    "input '{input}' expects MaterialX type '{expected}', found '{found}'"
                )
            }
            Self::DuplicateName {
                scope,
                name,
                position,
                first_position,
            } => {
                fmt_pos_prefix(formatter, Some(*position))?;
                write!(
                    formatter,
                    "duplicate name '{name}' in {scope} (first declared at line {}, column {})",
                    first_position.line, first_position.column
                )
            }
            Self::UnresolvedReference { target, position } => {
                fmt_pos_prefix(formatter, Some(*position))?;
                write!(formatter, "unresolved MaterialX reference '{target}'")
            }
            Self::UnsupportedFeature {
                feature,
                detail,
                position,
            } => {
                fmt_pos_prefix(formatter, Some(*position))?;
                write!(
                    formatter,
                    "unsupported MaterialX feature '{feature}': {detail}"
                )
            }
            Self::UnsupportedColorspace {
                colorspace,
                position,
            } => {
                fmt_pos_prefix(formatter, Some(*position))?;
                write!(
                    formatter,
                    "unsupported colorspace '{colorspace}' (supported: lin_rec709, acescg, lin_ap1, srgb_texture, none)"
                )
            }
            Self::UnsupportedUnit {
                input,
                unit,
                position,
            } => {
                fmt_pos_prefix(formatter, Some(*position))?;
                write!(formatter, "unsupported unit '{unit}' for input '{input}'")
            }
            Self::NoMaterialFound => {
                formatter.write_str("MaterialX document contains no open_pbr_surface material")
            }
            Self::AmbiguousMaterial { available } => {
                write!(
                    formatter,
                    "MaterialX document contains multiple materials ({}); select one explicitly",
                    available.join(", ")
                )
            }
            Self::MaterialNotFound {
                requested,
                available,
            } => {
                write!(
                    formatter,
                    "MaterialX material '{requested}' not found (available: {})",
                    available.join(", ")
                )
            }
            Self::InvalidOptions { message } => formatter.write_str(message),
        }
    }
}

impl Error for MtlxError {}
