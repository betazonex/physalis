use physalis_math::{DVec3, Point3, Ray, Rgb, Vec3};
use serde::{Deserialize, Serialize};

use crate::bvh::triangle_parameter;

/// A point emitter with inverse-square falloff.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PointLight {
    /// World-space position of the emitter.
    pub position: Point3,
    /// Linear RGB radiant intensity.
    pub intensity: Rgb,
}

/// A distant emitter with parallel rays.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DirectionalLight {
    /// Direction in which light travels, from the emitter toward the scene.
    pub direction: Vec3,
    /// Linear RGB incident radiance.
    pub radiance: Rgb,
}

/// A triangular emitter with constant radiance across its surface.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TriangleAreaLight {
    /// World-space vertices whose winding defines the emitting side.
    pub vertices: [Point3; 3],
    /// Linear RGB emitted radiance.
    pub radiance: Rgb,
    /// Whether the back side also emits.
    #[serde(default)]
    pub two_sided: bool,
}

/// A finite or distant source of illumination.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Light {
    /// A point emitter.
    Point(PointLight),
    /// A directional emitter.
    Directional(DirectionalLight),
    /// A triangular emitter.
    TriangleArea(TriangleAreaLight),
}

/// Probability measure of a direct-light sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightPdf {
    /// A deterministic direction, with unit mass when sampling this light.
    Delta,
    /// A continuous probability density per steradian.
    SolidAngle(f32),
}

/// Direct illumination sampled at a reference point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightSample {
    /// Unit direction from the reference point to the emitter.
    pub direction: Vec3,
    /// Distance to the emitter, or positive infinity for a distant light.
    pub distance: f32,
    /// Incident radiance before accounting for visibility.
    pub radiance: Rgb,
    /// Probability measure conditional on selecting this light.
    pub pdf: LightPdf,
}

/// A direct-light sample together with its discrete emitter selection probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectedLight {
    /// Index of the sampled light in the scene.
    pub light_index: usize,
    /// Probability of selecting this light before sampling its direction.
    pub selection_probability: f32,
    /// Direction, radiance, and conditional probability measure.
    pub sample: LightSample,
}

impl PointLight {
    /// Samples the only incident direction, with inverse-square attenuation.
    #[must_use]
    pub fn sample(self, reference: Point3) -> Option<LightSample> {
        let delta = self.position.as_dvec3() - reference.as_dvec3();
        let distance_squared = delta.length_squared();
        let distance = distance_squared.sqrt() as f32;
        if distance == 0.0 || !distance.is_finite() {
            return None;
        }
        Some(LightSample {
            direction: delta.normalize().as_vec3(),
            distance,
            radiance: Rgb::from_array(
                self.intensity
                    .to_array()
                    .map(|v| (f64::from(v) / distance_squared) as f32),
            ),
            pdf: LightPdf::Delta,
        })
    }
}

impl DirectionalLight {
    /// Samples the only incident direction.
    #[must_use]
    pub fn sample(self) -> Option<LightSample> {
        Some(LightSample {
            direction: -self.direction.as_dvec3().try_normalize()?.as_vec3(),
            distance: f32::INFINITY,
            radiance: self.radiance,
            pdf: LightPdf::Delta,
        })
    }
}

impl TriangleAreaLight {
    /// Samples uniform surface area and converts its density to solid angle.
    ///
    /// Returns `None` if the reference point cannot see an emitting side.
    #[must_use]
    pub fn sample(self, reference: Point3, u: [f32; 2]) -> Option<LightSample> {
        let [a, b, c] = self.vertices.map(|v| v.as_dvec3());
        let root = f64::from(u[0]).sqrt();
        let v = f64::from(u[1]);
        let point = (1.0 - root) * a + root * ((1.0 - v) * b + v * c);
        let side = (b - a).cross(c - a).dot(reference.as_dvec3() - a);
        if side == 0.0 || (side < 0.0 && !self.two_sided) {
            return None;
        }
        let sample_at = |point: DVec3| {
            let delta = point - reference.as_dvec3();
            let distance = delta.length() as f32;
            if distance == 0.0 || !distance.is_finite() {
                return None;
            }
            let direction = delta.normalize().as_vec3();
            let pdf = self.pdf(reference, direction);
            (pdf > 0.0).then_some(LightSample {
                direction,
                distance,
                radiance: self.radiance,
                pdf: LightPdf::SolidAngle(pdf),
            })
        };
        // A sampled edge can project just outside the triangle after direction
        // quantization. Move the sample slightly into the interior in that case.
        sample_at(point).or_else(|| sample_at(point.lerp((a + b + c) / 3.0, 1e-5)))
    }

    /// Returns the solid-angle density for directions intersecting the emitting triangle.
    #[must_use]
    pub fn pdf(self, reference: Point3, direction: Vec3) -> f32 {
        let ray = Ray::new(reference, direction);
        triangle_parameter(&ray, self.vertices)
            .and_then(|t| {
                self.projected_pdf(direction, t * t * direction.as_dvec3().length_squared())
            })
            .unwrap_or(0.0)
    }

    /// Returns the solid-angle density at a known intersection on this triangle.
    #[must_use]
    pub fn pdf_at(self, reference: Point3, point: Point3) -> f32 {
        let delta = point.as_dvec3() - reference.as_dvec3();
        delta.try_normalize().map_or(0.0, |direction| {
            self.projected_pdf(direction.as_vec3(), delta.length_squared())
                .unwrap_or(0.0)
        })
    }

    fn projected_pdf(self, direction: Vec3, distance_squared: f64) -> Option<f32> {
        let [a, b, c] = self.vertices.map(|v| v.as_dvec3());
        let cross = (b - a).cross(c - a);
        let projected = -cross.dot(direction.as_dvec3().try_normalize()?);
        let projected = if self.two_sided {
            projected.abs()
        } else {
            projected
        };
        if projected > 0.0 && distance_squared > 0.0 {
            Some((2.0 * distance_squared / projected) as f32)
        } else {
            None
        }
    }
}

impl Light {
    /// Samples this light at a reference point.
    #[must_use]
    pub fn sample(self, reference: Point3, u: [f32; 2]) -> Option<LightSample> {
        match self {
            Self::Point(light) => light.sample(reference),
            Self::Directional(light) => light.sample(),
            Self::TriangleArea(light) => light.sample(reference, u),
        }
    }

    /// Returns the continuous density per steradian. Delta lights have zero continuous density.
    #[must_use]
    pub fn pdf(self, reference: Point3, direction: Vec3) -> f32 {
        match self {
            Self::TriangleArea(light) => light.pdf(reference, direction),
            _ => 0.0,
        }
    }

    pub(crate) fn validate(self) -> Result<(), &'static str> {
        let (finite, valid, color) = match self {
            Self::Point(light) => (light.position.is_finite(), true, light.intensity),
            Self::Directional(light) => (
                light.direction.is_finite(),
                light.direction != Vec3::ZERO,
                light.radiance,
            ),
            Self::TriangleArea(light) => {
                let [a, b, c] = light.vertices.map(|v| v.as_dvec3());
                (
                    light.vertices.iter().all(|p| p.is_finite()),
                    (b - a).cross(c - a).length_squared() > 0.0,
                    light.radiance,
                )
            }
        };
        if !finite || !color.is_finite() {
            return Err("light parameters must contain only finite floats");
        }
        if !valid || color.clamped_non_negative() != color {
            return Err("invalid light geometry or negative emitted radiance");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_lights_use_the_incident_direction_and_expected_radiance() {
        let point = Light::Point(PointLight {
            position: 2.0 * Vec3::Z,
            intensity: Rgb::ONE,
        });
        let directional = Light::Directional(DirectionalLight {
            direction: -3.0 * Vec3::Z,
            radiance: Rgb::ONE,
        });
        let sample = point.sample(Vec3::ZERO, [0.0; 2]).unwrap();
        assert_eq!(
            sample,
            LightSample {
                direction: Vec3::Z,
                distance: 2.0,
                radiance: Rgb::ONE * 0.25,
                pdf: LightPdf::Delta
            }
        );
        let sample = directional.sample(Vec3::ZERO, [0.0; 2]).unwrap();
        assert_eq!(
            sample,
            LightSample {
                direction: Vec3::Z,
                distance: f32::INFINITY,
                radiance: Rgb::ONE,
                pdf: LightPdf::Delta
            }
        );
        assert_eq!(point.pdf(Vec3::ZERO, Vec3::Z), 0.0);
        assert_eq!(directional.pdf(Vec3::ZERO, Vec3::Z), 0.0);
    }

    #[test]
    fn triangle_sampling_matches_area_to_solid_angle_conversion() {
        let mut light = TriangleAreaLight {
            vertices: [Vec3::ZERO, Vec3::X, Vec3::Y],
            radiance: Rgb::ONE,
            two_sided: false,
        };
        let reference = Vec3::new(0.25, 0.25, 2.0);
        let sample = light.sample(reference, [0.25, 0.5]).unwrap();
        assert_eq!(sample.direction, Vec3::NEG_Z);
        assert_eq!(sample.pdf, LightPdf::SolidAngle(8.0));
        for u in [[0.0, 0.0], [0.23, 0.8], [0.52, 0.77], [0.95, 0.03]] {
            let sample = light.sample(reference, u).unwrap();
            let LightPdf::SolidAngle(pdf) = sample.pdf else {
                panic!("expected solid-angle density")
            };
            assert_eq!(light.pdf(reference, sample.direction), pdf);
        }
        let back = reference.with_z(-2.0);
        assert_eq!(light.pdf(back, Vec3::Z), 0.0);
        assert!(light.sample(back, [0.25, 0.5]).is_none());
        light.two_sided = true;
        assert_eq!(light.pdf(back, Vec3::Z), 8.0);
        assert_eq!(light.pdf(reference, Vec3::Y), 0.0);
    }
}
