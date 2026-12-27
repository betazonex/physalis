use std::f64::consts::{PI, TAU};
use std::fmt;

use physalis_math::{Rgb, Vec3};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser};

const UNIFORM_PDF: f32 = (1.0 / (4.0 * PI)) as f32;

/// Radiance visible along rays that escape the scene.
#[derive(Debug, Clone, PartialEq)]
pub enum EnvironmentMap {
    /// Direction-independent radiance.
    Uniform(Rgb),
    /// An importance-sampled equirectangular image.
    Image(EnvironmentImage),
}

impl Default for EnvironmentMap {
    fn default() -> Self {
        Self::Uniform(Rgb::ZERO)
    }
}

/// An equirectangular image with a precomputed solid-angle sampling distribution.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentImage {
    width: usize,
    height: usize,
    pixels: Vec<Rgb>,
    marginal: Vec<f64>,
    conditional: Vec<f64>,
    row_solid_angles: Vec<f64>,
}

/// An invalid environment image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnvironmentError(&'static str);

impl fmt::Display for EnvironmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for EnvironmentError {}

/// A sampled environment direction and its density with respect to solid angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvironmentSample {
    /// Unit direction pointing toward the environment.
    pub direction: Vec3,
    /// Incident linear radiance.
    pub radiance: Rgb,
    /// Probability density per steradian.
    pub pdf: f32,
}

impl EnvironmentMap {
    /// Creates an image map from linear RGB texels in row-major, north-to-south order.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid dimensions, pixel counts, or radiance.
    pub fn from_pixels(
        width: usize,
        height: usize,
        pixels: Vec<Rgb>,
    ) -> Result<Self, EnvironmentError> {
        Ok(Self::Image(EnvironmentImage::new(width, height, pixels)?))
    }

    /// Evaluates incident radiance, using a constant value within each image texel.
    ///
    /// The map places positive X at the seam, positive Z at one-quarter turn,
    /// and positive Y at the north pole.
    #[must_use]
    pub fn eval(&self, direction: Vec3) -> Rgb {
        match self {
            Self::Uniform(radiance) => *radiance,
            Self::Image(image) => image
                .texel(direction)
                .map_or(Rgb::ZERO, |(x, y)| image.pixels[y * image.width + x]),
        }
    }

    /// Returns the sampling density per steradian.
    #[must_use]
    pub fn pdf(&self, direction: Vec3) -> f32 {
        if !direction.is_finite() || direction == Vec3::ZERO {
            return 0.0;
        }
        match self {
            Self::Uniform(_) => UNIFORM_PDF,
            Self::Image(image) => image.pdf(direction),
        }
    }

    /// Samples a direction from two half-open unit-square variates.
    #[must_use]
    pub fn sample(&self, u: [f32; 2]) -> EnvironmentSample {
        let direction = match self {
            Self::Image(image) if !image.marginal.is_empty() => image.sample(u),
            _ => sphere_direction(TAU * f64::from(u[0]), 1.0 - 2.0 * f64::from(u[1])),
        };
        EnvironmentSample {
            direction,
            radiance: self.eval(direction),
            pdf: self.pdf(direction),
        }
    }
}

impl EnvironmentImage {
    /// Creates an environment image and its conditional and marginal CDFs.
    ///
    /// # Errors
    ///
    /// Returns an error if dimensions are zero, the pixel count differs from
    /// their product, or any radiance component is negative or non-finite.
    pub fn new(width: usize, height: usize, pixels: Vec<Rgb>) -> Result<Self, EnvironmentError> {
        let invalid_size = EnvironmentError("invalid environment image dimensions or pixel count");
        if width == 0 || height == 0 || width.checked_mul(height) != Some(pixels.len()) {
            return Err(invalid_size);
        }
        validate_radiance(&pixels)?;
        let stride = width.checked_add(1).ok_or(invalid_size)?;
        let conditional_size = stride.checked_mul(height).ok_or(invalid_size)?;
        let mut marginal = Vec::with_capacity(height + 1);
        let mut conditional = Vec::with_capacity(conditional_size);
        let mut row_solid_angles = Vec::with_capacity(height);
        marginal.push(0.0);
        let step = PI / height as f64;
        let longitude_step = TAU / width as f64;
        for (y, row) in pixels.chunks_exact(width).enumerate() {
            // Integrate sin(theta) over the texel exactly. The sine-product
            // form avoids cancellation in the polar rows.
            let row_area =
                longitude_step * 2.0 * ((y as f64 + 0.5) * step).sin() * (step * 0.5).sin();
            row_solid_angles.push(row_area);
            let start = conditional.len();
            let mut sum = 0.0;
            conditional.push(0.0);
            for color in row {
                let [r, g, b] = color.to_array().map(f64::from);
                sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
                conditional.push(sum);
            }
            if sum > 0.0 {
                for value in &mut conditional[start..] {
                    *value /= sum;
                }
            }
            marginal.push(marginal[y] + sum * row_area);
        }

        let total = marginal[height];
        if total == 0.0 {
            marginal = Vec::new();
            conditional = Vec::new();
            row_solid_angles = Vec::new();
        } else {
            for value in &mut marginal {
                *value /= total;
            }
        }
        Ok(Self {
            width,
            height,
            pixels,
            marginal,
            conditional,
            row_solid_angles,
        })
    }

    /// Number of columns in the environment image.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Number of rows in the environment image.
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Linear RGB texels in row-major order.
    #[must_use]
    pub fn pixels(&self) -> &[Rgb] {
        &self.pixels
    }

    fn row_cdf(&self, y: usize) -> &[f64] {
        let stride = self.width + 1;
        &self.conditional[y * stride..(y + 1) * stride]
    }

    fn texel(&self, direction: Vec3) -> Option<(usize, usize)> {
        if !direction.is_finite() || direction == Vec3::ZERO {
            return None;
        }
        let [dx, dy, dz] = direction.to_array().map(f64::from);
        let longitude = dz.atan2(dx) / TAU;
        let theta = dx.hypot(dz).atan2(dy);
        let x = (longitude.rem_euclid(1.0) * self.width as f64) as usize % self.width;
        let y = ((theta / PI * self.height as f64) as usize).min(self.height - 1);
        Some((x, y))
    }

    fn pdf(&self, direction: Vec3) -> f32 {
        if self.marginal.is_empty() {
            return UNIFORM_PDF;
        }
        let (x, y) = self
            .texel(direction)
            .expect("PDF requires a valid direction");
        let row_cdf = self.row_cdf(y);
        let row_mass = self.marginal[y + 1] - self.marginal[y];
        let column_mass = row_cdf[x + 1] - row_cdf[x];
        (row_mass * column_mass / self.row_solid_angles[y]) as f32
    }

    fn sample(&self, u: [f32; 2]) -> Vec3 {
        let (y, v) = sample_cdf(&self.marginal, u[1]);
        let (x, u) = sample_cdf(self.row_cdf(y), u[0]);
        let longitude_step = TAU / self.width as f64;
        let latitude_step = PI / self.height as f64;
        let north = (y as f64 * latitude_step).cos();
        let south = ((y as f64 + 1.0) * latitude_step).cos();
        let direction =
            sphere_direction((x as f64 + u) * longitude_step, north + (south - north) * v);
        if self.texel(direction) == Some((x, y)) {
            direction
        } else {
            // A rounded boundary can cross an entire fixed inset in a narrow
            // texel. Use its center only when the original direction leaves it.
            let (sin_phi, cos_phi) = ((x as f64 + 0.5) * longitude_step).sin_cos();
            let (sin_theta, cos_theta) = ((y as f64 + 0.5) * latitude_step).sin_cos();
            Vec3::new(
                (sin_theta * cos_phi) as f32,
                cos_theta as f32,
                (sin_theta * sin_phi) as f32,
            )
        }
    }
}

fn sphere_direction(phi: f64, y: f64) -> Vec3 {
    let (sin_phi, cos_phi) = phi.sin_cos();
    let radius = ((1.0 - y) * (1.0 + y)).max(0.0).sqrt();
    Vec3::new(
        (radius * cos_phi) as f32,
        y as f32,
        (radius * sin_phi) as f32,
    )
}

fn sample_cdf(cdf: &[f64], u: f32) -> (usize, f64) {
    let u = f64::from(u);
    let index = cdf.partition_point(|&v| v <= u) - 1;
    (index, (u - cdf[index]) / (cdf[index + 1] - cdf[index]))
}

fn validate_radiance(pixels: &[Rgb]) -> Result<(), EnvironmentError> {
    if pixels.iter().any(|pixel| !pixel.is_finite()) {
        return Err(EnvironmentError(
            "environment radiance must contain only finite floats",
        ));
    }
    if pixels
        .iter()
        .any(|pixel| *pixel != pixel.clamped_non_negative())
    {
        return Err(EnvironmentError(
            "environment radiance must be non-negative",
        ));
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum EnvironmentFields<T> {
    Uniform {
        radiance: [f32; 3],
    },
    Image {
        width: usize,
        height: usize,
        pixels: T,
    },
}

impl Serialize for EnvironmentMap {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let fields = match self {
            Self::Uniform(radiance) => {
                validate_radiance(&[*radiance]).map_err(ser::Error::custom)?;
                EnvironmentFields::Uniform {
                    radiance: radiance.to_array(),
                }
            }
            Self::Image(image) => EnvironmentFields::Image {
                width: image.width,
                height: image.height,
                // Rgb is serialized as its three linear components.
                pixels: &image.pixels,
            },
        };
        fields.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for EnvironmentMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match EnvironmentFields::<Vec<Rgb>>::deserialize(deserializer)? {
            EnvironmentFields::Uniform { radiance } => {
                let radiance = Rgb::from_array(radiance);
                validate_radiance(&[radiance]).map_err(de::Error::custom)?;
                Ok(Self::Uniform(radiance))
            }
            EnvironmentFields::Image {
                width,
                height,
                pixels,
            } => Self::from_pixels(width, height, pixels).map_err(de::Error::custom),
        }
    }
}

#[cfg(test)]
mod tests {
    use physalis_math::{Sampler, SobolSampler};

    use super::*;

    #[test]
    fn image_sample_at_texel_boundary_keeps_positive_pdf() {
        let width = 16_384;
        let mut pixels = vec![Rgb::ZERO; width];
        pixels[1811] = Rgb::ONE;
        let map = EnvironmentMap::from_pixels(width, 1, pixels).unwrap();
        let sample = map.sample([0.0, 0.5]);
        assert_eq!(sample.radiance, Rgb::ONE);
        assert_eq!(sample.radiance, map.eval(sample.direction));
        assert!(sample.pdf > 0.0);
        assert_eq!(sample.pdf, map.pdf(sample.direction));
        assert_eq!(sample.pdf, (width as f64 / (4.0 * PI)) as f32);
    }

    #[test]
    fn uniform_and_black_environments_have_exact_uniform_density() {
        let white = EnvironmentMap::Uniform(Rgb::ONE);
        let black = EnvironmentMap::from_pixels(3, 2, vec![Rgb::ZERO; 6]).unwrap();
        for (map, expected) in [(white, Rgb::ONE), (black, Rgb::ZERO)] {
            for u in [[0.0, 0.0], [0.48, 0.65], [0.999, 0.999]] {
                let sample = map.sample(u);
                assert_eq!(sample.radiance, expected);
                assert_eq!(sample.pdf, UNIFORM_PDF);
                assert!((sample.direction.length() - 1.0).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn image_pdf_is_normalized_and_sampling_estimates_the_spherical_integral() {
        let width = 7;
        let height = 5;
        let pixels: Vec<_> = (0..width * height)
            .map(|i| {
                let r = ((19 * i + 5) % 29) as f32 * 0.3 + 0.1;
                let g = ((11 * i + 3) % 23) as f32 * 0.6;
                let b = ((7 * i + 13) % 17) as f32 * 0.15;
                Rgb::new(r, g, b)
            })
            .collect();
        let map = EnvironmentMap::from_pixels(width, height, pixels).unwrap();
        let mut integral = [0.0; 3];
        let mut integrated_pdf = 0.0;
        for y in 0..height {
            let step = PI / height as f64;
            let a = (y as f64 * step).cos();
            let b = ((y + 1) as f64 * step).cos();
            let omega = (a - b) * TAU / width as f64;
            for x in 0..width {
                let dir = sphere_direction((x as f64 + 0.5) * TAU / width as f64, (a + b) * 0.5);
                integrated_pdf += f64::from(map.pdf(dir)) * omega;
                for (total, value) in integral.iter_mut().zip(map.eval(dir).to_array()) {
                    *total += f64::from(value) * omega;
                }
            }
        }
        assert!((integrated_pdf - 1.0).abs() < 1e-7);

        let count = 16_384;
        let mut estimate = [0.0; 3];
        for index in 0..count {
            let sample = map.sample(SobolSampler::new([0, 0], index, 85).next_2d());
            assert_eq!(sample.pdf, map.pdf(sample.direction));
            for (estimate, value) in estimate.iter_mut().zip(sample.radiance.to_array()) {
                *estimate += f64::from(value) / (f64::from(sample.pdf) * f64::from(count));
            }
        }
        for (expected, estimate) in integral.into_iter().zip(estimate) {
            assert!(
                (estimate / expected - 1.0).abs() < 0.003,
                "{expected} vs {estimate}"
            );
        }
    }

    #[test]
    fn seam_orientation_and_zero_probability_bins_are_respected() {
        let mut pixels = vec![Rgb::ZERO; 8];
        pixels[1] = Rgb::ONE;
        let map = EnvironmentMap::from_pixels(4, 2, pixels).unwrap();
        assert_eq!(map.eval(Vec3::new(-0.01, 0.5, 1.0)), Rgb::ONE);
        assert_eq!(map.eval(Vec3::X), Rgb::ZERO);
        for u in [[0.0, 0.0], [0.37, 0.93], [0.999_999_94; 2]] {
            let sample = map.sample(u);
            assert_eq!(sample.radiance, Rgb::ONE);
            assert!((f64::from(sample.pdf) - 2.0 / PI).abs() < 4e-8);
        }
    }
}
