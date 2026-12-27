//! MaterialX interchange for the supported OpenPBR subset.

use std::{error::Error, fmt};

use physalis_bsdf::OpenPbrParams;

/// An error encountered during MaterialX interchange.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtlxError {
    /// MaterialX interchange is reserved for a later milestone.
    Unsupported,
}

impl fmt::Display for MtlxError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => formatter.write_str("MaterialX interchange is unavailable"),
        }
    }
}

impl Error for MtlxError {}

/// Parses a MaterialX document containing a supported OpenPBR material.
///
/// # Errors
///
/// M0 returns [`MtlxError::Unsupported`] for every input.
pub fn parse_openpbr(_document: &str) -> Result<OpenPbrParams, MtlxError> {
    Err(MtlxError::Unsupported)
}

/// Exports an OpenPBR material as a MaterialX document.
///
/// # Errors
///
/// M0 returns [`MtlxError::Unsupported`] for every input.
pub fn export_openpbr(_material: &OpenPbrParams) -> Result<String, MtlxError> {
    Err(MtlxError::Unsupported)
}

#[cfg(test)]
mod tests {
    use super::{MtlxError, OpenPbrParams, export_openpbr, parse_openpbr};

    #[test]
    fn interchange_reports_unsupported() {
        assert_eq!(parse_openpbr("<materialx/>"), Err(MtlxError::Unsupported));
        assert_eq!(
            export_openpbr(&OpenPbrParams::default()),
            Err(MtlxError::Unsupported)
        );
    }
}
