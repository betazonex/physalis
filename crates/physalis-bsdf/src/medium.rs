use physalis_math::Rgb;

use crate::OpenPbrParams;

/// Optical coefficients per unit world-space distance for a homogeneous medium.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OpticalCoefficients {
    /// Absorption coefficient in each RGB channel.
    pub absorption: Rgb,
    /// Scattering coefficient in each RGB channel.
    pub scattering: Rgb,
    /// Henyey–Greenstein asymmetry parameter.
    pub anisotropy: f64,
}

impl OpticalCoefficients {
    /// Maps the OpenPBR solid subsurface slab to optical coefficients.
    #[must_use]
    pub fn subsurface(params: &OpenPbrParams) -> Self {
        let g = anisotropy(params.subsurface_scatter_anisotropy);
        let extinction = params.subsurface_radius_scale.map(|scale| {
            (f64::from(nonnegative(params.subsurface_radius)) * f64::from(nonnegative(scale)))
                .max(0.001)
                .recip()
        });
        let fraction = params.subsurface_color.map(|color| {
            let color = f64::from(nonnegative(color).min(1.0));
            if color == 0.0 {
                return 1.0;
            }
            // Invert the van de Hulst diffuse reflectance fit using the stable
            // quadratic root, then convert reduced albedo to physical albedo.
            let b = 1.139 + 1.17 * color;
            let root = 2.0 * (1.0 - color) / (b + (b * b - 0.556 * (1.0 - color)).sqrt());
            let square = root * root;
            ((1.0 - g) * square / (1.0 - g * square)).clamp(0.0, 1.0)
        });
        Self {
            absorption: Rgb::from_array(std::array::from_fn(|i| {
                (extinction[i] * fraction[i]) as f32
            })),
            scattering: Rgb::from_array(std::array::from_fn(|i| {
                (extinction[i] * (1.0 - fraction[i])) as f32
            })),
            anisotropy: g,
        }
    }

    /// Maps OpenPBR transmission color and scatter at the reference depth.
    #[must_use]
    pub fn transmission(params: &OpenPbrParams) -> Self {
        let depth = f64::from(nonnegative(params.transmission_depth));
        if depth == 0.0 || params.geometry_thin_walled {
            return Self::default();
        }
        let ceiling = f64::from(f32::MAX) / 8.0;
        let scattering = params
            .transmission_scatter
            .map(|channel| (f64::from(nonnegative(channel)) / depth).min(ceiling));
        let attenuation = params
            .transmission_color
            .map(|channel| (-f64::from(nonnegative(channel).min(1.0)).ln() / depth).min(ceiling));
        let difference: [f64; 3] = std::array::from_fn(|i| attenuation[i] - scattering[i]);
        // A neutral shift keeps the absorption nonnegative while preserving
        // the relative attenuation of the color channels when scatter exceeds it.
        let minimum = difference.into_iter().fold(0.0, f64::min);
        Self {
            absorption: Rgb::from_array(difference.map(|value| (value - minimum) as f32)),
            scattering: Rgb::from_array(scattering.map(|value| value as f32)),
            anisotropy: anisotropy(params.transmission_scatter_anisotropy),
        }
    }
}

fn nonnegative(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

fn anisotropy(value: f32) -> f64 {
    if value.is_finite() {
        f64::from(value).clamp(-0.999, 0.999)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coefficient_mapping_guards_endpoint_and_nonfinite_inputs() {
        let mut params = OpenPbrParams {
            subsurface_color: [0.0, 1.0, f32::NAN],
            subsurface_radius: 0.0,
            subsurface_radius_scale: [1.0, 0.0, f32::INFINITY],
            subsurface_scatter_anisotropy: -1.0,
            transmission_color: [0.0, 1.0, f32::NAN],
            transmission_depth: f32::from_bits(1),
            transmission_scatter: [1.0, 1.0, f32::INFINITY],
            transmission_scatter_anisotropy: f32::NAN,
            ..OpenPbrParams::default()
        };
        let sss = OpticalCoefficients::subsurface(&params);
        assert_eq!(sss.absorption, Rgb::new(1000.0, 0.0, 1000.0));
        assert_eq!(sss.scattering, Rgb::new(0.0, 1000.0, 0.0));
        assert_eq!(sss.anisotropy, -0.999);
        let transmission = OpticalCoefficients::transmission(&params);
        assert!(transmission.absorption.is_finite());
        assert!(transmission.scattering.is_finite());
        assert_eq!(transmission.anisotropy, 0.0);
        params.geometry_thin_walled = true;
        assert_eq!(
            OpticalCoefficients::transmission(&params),
            OpticalCoefficients::default()
        );
    }
}
