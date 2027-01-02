//! MaterialX color space definitions and conversions to linear Rec.709.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Supported MaterialX color spaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorSpace {
    /// Linear Rec.709 / sRGB primaries with D65 white point (Physalis working space).
    #[default]
    LinRec709,
    /// ACEScg (`lin_ap1`): linear AP1 primaries with ACES D60 white point.
    AcesCg,
    /// Nonlinear sRGB texture space (IEC 61966-2-1 transfer function, Rec.709 primaries).
    SrgbTexture,
    /// Non-color data; no color transform is applied.
    None,
}

impl ColorSpace {
    /// Parses a MaterialX color space name.
    #[must_use]
    pub fn from_mtlx_name(name: &str) -> Option<Self> {
        match name.trim() {
            "lin_rec709" | "lin_srgb" => Some(Self::LinRec709),
            "acescg" | "lin_ap1" => Some(Self::AcesCg),
            "srgb_texture" => Some(Self::SrgbTexture),
            "none" => Some(Self::None),
            _ => None,
        }
    }

    /// Returns the canonical MaterialX 1.39 attribute name for this color space.
    #[must_use]
    pub const fn as_mtlx_name(self) -> &'static str {
        match self {
            Self::LinRec709 => "lin_rec709",
            Self::AcesCg => "acescg",
            Self::SrgbTexture => "srgb_texture",
            Self::None => "none",
        }
    }
}

impl fmt::Display for ColorSpace {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_mtlx_name())
    }
}

/// ACEScg (AP1, ACES D60) to linear Rec.709 (sRGB, D65) matrix with Bradford
/// chromatic adaptation. Each row sums to 1.0 so neutral grays remain invariant.
const ACESCG_TO_LIN_REC709: [[f64; 3]; 3] = [
    [1.705_050_992_7, -0.621_792_120_7, -0.083_258_872_0],
    [-0.130_256_417_5, 1.140_804_736_6, -0.010_548_319_1],
    [-0.024_003_356_8, -0.128_968_976_1, 1.152_972_332_9],
];

/// Converts an IEC 61966-2-1 sRGB channel value to linear Rec.709.
#[must_use]
fn srgb_channel_to_linear(value: f64) -> f64 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// Normalizes `-0.0` and subnormal results after a floating-point transform.
#[must_use]
fn clean_f32(value: f64) -> f32 {
    let out = value as f32;
    if out == 0.0 || out.is_subnormal() {
        0.0
    } else {
        out
    }
}

/// Converts a color from `space` into Physalis's working linear Rec.709 space.
///
/// Colors with [`ColorSpace::LinRec709`] or [`ColorSpace::None`] are returned unchanged.
#[must_use]
pub fn to_lin_rec709(rgb: [f32; 3], space: ColorSpace) -> [f32; 3] {
    match space {
        ColorSpace::LinRec709 | ColorSpace::None => rgb,
        ColorSpace::SrgbTexture => [
            clean_f32(srgb_channel_to_linear(f64::from(rgb[0]))),
            clean_f32(srgb_channel_to_linear(f64::from(rgb[1]))),
            clean_f32(srgb_channel_to_linear(f64::from(rgb[2]))),
        ],
        ColorSpace::AcesCg => {
            let [r, g, b] = rgb.map(f64::from);
            [
                clean_f32(
                    ACESCG_TO_LIN_REC709[0][0] * r
                        + ACESCG_TO_LIN_REC709[0][1] * g
                        + ACESCG_TO_LIN_REC709[0][2] * b,
                ),
                clean_f32(
                    ACESCG_TO_LIN_REC709[1][0] * r
                        + ACESCG_TO_LIN_REC709[1][1] * g
                        + ACESCG_TO_LIN_REC709[1][2] * b,
                ),
                clean_f32(
                    ACESCG_TO_LIN_REC709[2][0] * r
                        + ACESCG_TO_LIN_REC709[2][1] * g
                        + ACESCG_TO_LIN_REC709[2][2] * b,
                ),
            ]
        }
    }
}

/// Clamps a reflectance color to `[0, 1]` per channel and reports whether clamping occurred.
#[must_use]
pub(crate) fn clamp_reflectance(rgb: [f32; 3]) -> ([f32; 3], bool) {
    let mut clamped = false;
    let out = rgb.map(|c| {
        if c < 0.0 {
            clamped = true;
            0.0
        } else if c > 1.0 {
            clamped = true;
            1.0
        } else {
            c
        }
    });
    (out, clamped)
}

/// Clamps an emission color to `[0, +inf)` per channel and reports whether clamping occurred.
#[must_use]
pub(crate) fn clamp_nonnegative(rgb: [f32; 3]) -> ([f32; 3], bool) {
    let mut clamped = false;
    let out = rgb.map(|c| {
        if c < 0.0 {
            clamped = true;
            0.0
        } else {
            c
        }
    });
    (out, clamped)
}
