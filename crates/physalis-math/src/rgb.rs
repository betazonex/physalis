use crate::Vec3;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Sub, SubAssign};

/// Linear RGB radiance or reflectance in the sRGB primaries.
#[derive(Debug, Default, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[repr(transparent)]
#[serde(transparent)]
pub struct Rgb(Vec3);

impl Rgb {
    /// Black.
    pub const ZERO: Self = Self(Vec3::ZERO);
    /// Unit white.
    pub const ONE: Self = Self(Vec3::ONE);

    /// Creates a spectrum from linear red, green, and blue components.
    #[must_use]
    pub const fn new(red: f32, green: f32, blue: f32) -> Self {
        Self(Vec3::new(red, green, blue))
    }

    /// Converts a component array into a spectrum.
    #[must_use]
    pub const fn from_array(components: [f32; 3]) -> Self {
        Self(Vec3::from_array(components))
    }

    /// Returns linear red, green, and blue components.
    #[must_use]
    pub const fn to_array(self) -> [f32; 3] {
        self.0.to_array()
    }

    /// Computes relative luminance using Rec. 709 coefficients.
    #[must_use]
    pub fn luminance(self) -> f32 {
        self.0.dot(Vec3::new(0.2126, 0.7152, 0.0722))
    }

    /// Checks whether all components are finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.0.is_finite()
    }

    /// Clamps negative components to zero.
    #[must_use]
    pub fn clamped_non_negative(self) -> Self {
        Self(self.0.max(Vec3::ZERO))
    }
}

macro_rules! rgb_op {
    ($trait:ident, $method:ident, $assign_trait:ident, $assign:ident, $rhs:ty, $components:expr) => {
        impl $trait<$rhs> for Rgb {
            type Output = Self;

            fn $method(self, rhs: $rhs) -> Self {
                Self(self.0.$method($components(rhs)))
            }
        }

        impl $assign_trait<$rhs> for Rgb {
            fn $assign(&mut self, rhs: $rhs) {
                *self = self.$method(rhs);
            }
        }
    };
}

rgb_op!(Add, add, AddAssign, add_assign, Rgb, |rgb: Rgb| rgb.0);
rgb_op!(Sub, sub, SubAssign, sub_assign, Rgb, |rgb: Rgb| rgb.0);
rgb_op!(Mul, mul, MulAssign, mul_assign, Rgb, |rgb: Rgb| rgb.0);
rgb_op!(Div, div, DivAssign, div_assign, Rgb, |rgb: Rgb| rgb.0);
rgb_op!(Mul, mul, MulAssign, mul_assign, f32, |value| value);
rgb_op!(Div, div, DivAssign, div_assign, f32, |value| value);

impl Mul<Rgb> for f32 {
    type Output = Rgb;

    fn mul(self, rhs: Rgb) -> Rgb {
        rhs * self
    }
}
