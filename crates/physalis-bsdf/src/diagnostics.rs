//! Data for lobe cross-sections and White Furnace tests.

use physalis_math::Vec3;

/// A White Furnace estimate under unit incident radiance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FurnaceSample {
    /// The outgoing direction in the local shading frame.
    pub outgoing: Vec3,
    /// The estimated outgoing radiance in linear RGB.
    pub radiance: Vec3,
}

/// An angular cross-section for a fixed outgoing direction.
#[derive(Debug, Clone, PartialEq)]
pub struct LobeSlice {
    /// The outgoing direction in the local shading frame.
    pub outgoing: Vec3,
    /// Evaluated points along the cross-section.
    pub samples: Vec<LobeSample>,
}

/// One evaluated point of a lobe cross-section.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LobeSample {
    /// The incident direction in the local shading frame.
    pub incident: Vec3,
    /// The BSDF value in linear RGB.
    pub value: Vec3,
}
