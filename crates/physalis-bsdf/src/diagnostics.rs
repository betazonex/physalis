//! Cross-sections and directional White Furnace estimates for OpenPBR materials.

use std::f32::consts::{PI, TAU};

use physalis_math::{IndependentSampler, Rgb, Sampler, Vec3};

use crate::{BsdfEval, LobeKind, OpenPbrBsdf, TransportMode};

/// An angular cross-section in the local XZ plane.
#[derive(Debug, Clone, PartialEq)]
pub struct LobeSlice {
    /// Fixed incident direction passed as wi to the BSDF.
    pub incident: Vec3,
    /// Evaluated outgoing directions around the cross-section.
    pub samples: Vec<LobeSample>,
}

/// One evaluated point of a lobe cross-section.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LobeSample {
    /// Signed angle of the outgoing direction measured from the surface normal.
    pub angle: f32,
    /// Direction passed as wo to the BSDF.
    pub outgoing: Vec3,
    /// Total continuous radiance BSDF in linear RGB.
    pub value: Rgb,
    /// Continuous radiance BSDF, including its four lobe values.
    pub breakdown: BsdfEval,
    /// The same values multiplied by the absolute incident cosine.
    pub cosine_weighted: BsdfEval,
}

/// Samples the continuous BSDF in the plane of incidence.
///
/// Angles are in radians. The reference angle theta_i is measured from +Z in
/// [0, π]. Angles greater than π/2 place it inside the material. Samples are
/// spaced around the full circle, with centers in (-π, π). Delta events are
/// excluded from the cross-section. Reference angles in the grazing band
/// `|cos(theta_i)| < 1e-7`, invalid angles, and zero samples return None.
#[must_use]
pub fn lobe_cross_section(
    bsdf: &OpenPbrBsdf,
    theta_i: f32,
    sample_count: u32,
) -> Option<LobeSlice> {
    let incident = reference_direction(theta_i)?;
    if sample_count == 0 {
        return None;
    }
    let cosine = incident.z.abs();
    let samples = (0..sample_count)
        .map(|i| {
            let angle = -PI + TAU * ((i as f32 + 0.5) / sample_count as f32);
            let outgoing = plane_direction(angle);
            let breakdown = bsdf.eval_lobes(outgoing, incident);
            LobeSample {
                angle,
                outgoing,
                value: breakdown.total,
                breakdown,
                cosine_weighted: BsdfEval {
                    total: breakdown.total * cosine,
                    lobes: breakdown.lobes.map(|lobes| lobes.scaled(cosine)),
                },
            }
        })
        .collect();
    Some(LobeSlice { incident, samples })
}

/// A discrete scattering event in a smooth material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeltaEvent {
    /// Scattered direction in the local shading frame, pointing away from the surface.
    pub direction: Vec3,
    /// Lobe responsible for this event.
    pub lobe: LobeKind,
    /// Integrated linear RGB coefficient with the transmission IOR factor removed.
    pub weight: Rgb,
}

/// Returns the nonzero ideal reflection and transmission events in the XZ plane.
///
/// The reference angle follows [lobe_cross_section]. Invalid angles, grazing
/// incidence, and materials with specular roughness above 1e-4 return no events.
/// Metallic and specular reflection are reported separately when both contribute.
#[must_use]
pub fn delta_events(bsdf: &OpenPbrBsdf, theta_i: f32) -> Vec<DeltaEvent> {
    reference_direction(theta_i).map_or_else(Vec::new, |incident| bsdf.ideal_events(incident))
}

/// A White Furnace estimate under a unit environment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FurnaceSample {
    /// The reference outgoing direction in the local shading frame.
    pub outgoing: Vec3,
    /// Expected outgoing radiance in linear RGB with radiance-mode IOR scaling.
    pub radiance: Rgb,
    /// Directional albedo in linear RGB with the transmission IOR factor removed.
    pub directional_albedo: Rgb,
    /// Estimated per-channel standard error of directional albedo.
    pub standard_error: Rgb,
    /// Number of Monte Carlo trials, including any zero-contribution trials.
    pub sample_count: u32,
}

/// A White Furnace sweep over one or more angles.
#[derive(Debug, Clone, PartialEq)]
pub struct FurnaceReport {
    /// Results in the same order as the input angles.
    pub samples: Vec<FurnaceSample>,
    /// Largest positive measured albedo excess above one in any angle or channel.
    pub max_excess: f32,
}

impl FurnaceReport {
    /// Tests whether the largest measured excess is within the supplied tolerance.
    #[must_use]
    pub fn conserves_energy(&self, tolerance: f32) -> bool {
        self.max_excess <= tolerance
    }
}

/// Estimates directional albedo and outgoing radiance using independent BSDF samples.
///
/// Angles follow [lobe_cross_section]. A reference angle in the grazing band
/// `|cos(theta_i)| < 1e-7` makes the sweep return None. Delta events are included. The power
/// estimate removes the transmission IOR factor so it can be compared to one
/// on both sides of an interface. Radiance retains that factor because equal
/// radiance on both sides does not imply equal optical power. A sweep requires
/// at least one angle and two samples per angle to estimate standard error.
#[must_use]
pub fn white_furnace(
    bsdf: &OpenPbrBsdf,
    angles: &[f32],
    sample_count: u32,
    seed: u64,
) -> Option<FurnaceReport> {
    if sample_count < 2 || angles.is_empty() {
        return None;
    }
    let samples: Vec<_> = angles
        .iter()
        .map(|&angle| {
            let outgoing = reference_direction(angle)?;
            Some(furnace_at(bsdf, outgoing, sample_count, seed))
        })
        .collect::<Option<_>>()?;
    let max_excess = samples
        .iter()
        .flat_map(|point| point.directional_albedo.to_array())
        .map(|channel| channel - 1.0)
        .fold(0.0, f32::max);
    Some(FurnaceReport {
        samples,
        max_excess,
    })
}

fn furnace_at(bsdf: &OpenPbrBsdf, outgoing: Vec3, sample_count: u32, seed: u64) -> FurnaceSample {
    let mut mean = [0.0; 3];
    let mut m2 = [0.0; 3];
    let mut radiance = [0.0; 3];
    for i in 0..sample_count {
        let n = f64::from(i) + 1.0;
        let mut sampler =
            IndependentSampler::new([outgoing.x.to_bits(), outgoing.z.to_bits()], i, seed);
        let direction = bsdf.sample_with_mode(
            outgoing,
            sampler.next_1d(),
            sampler.next_2d(),
            TransportMode::Importance,
        );
        let (power, scale) = direction.map_or(([0.0; 3], 1.0), |sample| {
            let cosine = if sample.is_delta {
                1.0
            } else {
                sample.wi.z.abs()
            };
            let weight = f64::from(cosine) / f64::from(sample.pdf);
            let scale = f64::from(sample.eta).powi(-2);
            (
                sample.value.to_array().map(|v| f64::from(v) * weight),
                scale,
            )
        });
        for channel in 0..3 {
            let delta = power[channel] - mean[channel];
            mean[channel] += delta / n;
            m2[channel] += delta * (power[channel] - mean[channel]);
            radiance[channel] += (power[channel] * scale - radiance[channel]) / n;
        }
    }
    let n = f64::from(sample_count);
    let rgb = |v: [f64; 3]| Rgb::from_array(v.map(|x| x as f32));
    FurnaceSample {
        outgoing,
        radiance: rgb(radiance),
        directional_albedo: rgb(mean),
        standard_error: rgb(m2.map(|v| (v / ((n - 1.0) * n)).max(0.0).sqrt())),
        sample_count,
    }
}

fn plane_direction(angle: f32) -> Vec3 {
    let (sin, cos) = angle.sin_cos();
    Vec3::new(sin, 0.0, cos)
}

fn reference_direction(angle: f32) -> Option<Vec3> {
    let direction = plane_direction(angle);
    ((0.0..=PI).contains(&angle) && direction.z.abs() >= 1e-7).then_some(direction)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BsdfOptions, OpenPbrParams};

    #[test]
    fn rough_single_scatter_loses_energy_without_excess() {
        let rough = OpenPbrParams {
            base_color: [1.0; 3],
            specular_roughness: 0.8,
            ..OpenPbrParams::default()
        };
        for params in [
            OpenPbrParams {
                base_metalness: 1.0,
                ..rough.clone()
            },
            OpenPbrParams {
                transmission_weight: 1.0,
                ..rough.clone()
            },
            OpenPbrParams {
                base_diffuse_roughness: 0.8,
                ..rough.clone()
            },
        ] {
            let full = OpenPbrBsdf::new(&params).unwrap();
            let single = OpenPbrBsdf::new_with_options(
                &params,
                BsdfOptions {
                    multiscatter: false,
                },
            )
            .unwrap();
            let angles = [0.0, 0.8, 1.2, 2.1, PI];
            let full = white_furnace(&full, &angles, 8192, 29).unwrap();
            let single = white_furnace(&single, &angles, 8192, 29).unwrap();
            assert_eq!(single.max_excess, 0.0, "{single:?}");
            for (full, single) in full.samples.iter().zip(&single.samples) {
                assert!(
                    single.directional_albedo.luminance() + 0.03
                        < full.directional_albedo.luminance(),
                    "single {single:?}, full {full:?}"
                );
            }
        }
    }

    #[test]
    fn nearly_index_matched_single_scatter_can_sample_rough_reflection() {
        let params = OpenPbrParams {
            specular_ior: 1.0001,
            specular_roughness: 0.2,
            transmission_weight: 1.0,
            ..OpenPbrParams::default()
        };
        let options = BsdfOptions {
            multiscatter: false,
        };
        let bsdf = OpenPbrBsdf::new_with_options(&params, options).unwrap();
        let wo = Vec3::Z;
        for angle in [0.0_f32, 65.0, 75.0, 80.0, 85.0, 89.0] {
            let (x, z) = angle.to_radians().sin_cos();
            let wi = Vec3::new(x, 0.0, z);
            assert!(bsdf.eval(wo, wi).luminance() > 0.0, "{angle}");
            assert!(bsdf.pdf(wo, wi) > 0.0, "{angle}");
        }
        let sampled = bsdf.sample(wo, 1.0 - f32::EPSILON, [0.0; 2]).unwrap();
        assert_eq!(sampled.lobe, LobeKind::SpecularReflection);
        assert_eq!(sampled.wi, wo);
        assert!(!sampled.is_delta);
        assert!(sampled.value.luminance() > 0.0);
        assert_eq!(sampled.value, bsdf.eval(wo, sampled.wi));
        assert!(sampled.pdf > 0.0);
        assert_eq!(sampled.pdf, bsdf.pdf(wo, sampled.wi));

        let unreflective = OpenPbrBsdf::new_with_options(
            &OpenPbrParams {
                specular_color: [0.0; 3],
                ..params
            },
            options,
        )
        .unwrap();
        assert_eq!(unreflective.eval(wo, wo), Rgb::ZERO);
        assert_eq!(unreflective.pdf(wo, wo), 0.0);
        assert_eq!(
            unreflective
                .sample(wo, 1.0 - f32::EPSILON, [0.0; 2])
                .unwrap()
                .lobe,
            LobeKind::DielectricTransmission
        );
    }

    #[test]
    fn mirror_reports_one_metallic_reflection() {
        let mirror = OpenPbrBsdf::new(&OpenPbrParams {
            base_color: [1.0; 3],
            base_metalness: 1.0,
            specular_roughness: 1e-4,
            ..OpenPbrParams::default()
        })
        .unwrap();
        let angle = 0.4;
        let events = delta_events(&mirror, angle);
        let [event] = events.as_slice() else {
            panic!("{events:?}")
        };
        assert_eq!(event.lobe, LobeKind::Metallic);
        assert_eq!(event.weight, Rgb::ONE);
        assert!(
            event
                .direction
                .abs_diff_eq(Vec3::new(-angle.sin(), 0.0, angle.cos()), 1e-6)
        );
    }

    #[test]
    fn smooth_glass_reports_fresnel_split_and_total_internal_reflection() {
        let glass = OpenPbrBsdf::new(&OpenPbrParams {
            specular_roughness: 0.0,
            specular_ior: 1.5,
            transmission_weight: 1.0,
            ..OpenPbrParams::default()
        })
        .unwrap();
        let events = delta_events(&glass, 0.0);
        let [reflection, transmission] = events.as_slice() else {
            panic!("{events:?}")
        };
        assert_eq!(reflection.lobe, LobeKind::SpecularReflection);
        assert_eq!(reflection.direction, Vec3::Z);
        assert!((reflection.weight.luminance() - 0.04).abs() < 1e-6);
        assert_eq!(transmission.lobe, LobeKind::DielectricTransmission);
        assert_eq!(transmission.direction, Vec3::NEG_Z);
        assert!((transmission.weight.luminance() - 0.96).abs() < 1e-6);

        let theta_i = 0.6_f32;
        let refracted = delta_events(&glass, theta_i)[1].direction;
        assert!((refracted.x + theta_i.sin() / 1.5).abs() < 1e-6);
        assert!(refracted.z < 0.0);

        let internal = delta_events(&glass, 2.0);
        let [reflection] = internal.as_slice() else {
            panic!("{internal:?}")
        };
        assert_eq!(reflection.lobe, LobeKind::SpecularReflection);
        assert_eq!(reflection.weight, Rgb::ONE);
        assert!(reflection.direction.z < 0.0);
    }

    #[test]
    fn delta_events_match_importance_sampling_near_critical_angles() {
        for (ior, reference_bits) in [
            (1.51, 1075494090_u32),
            (20.0, 1078320207),
            (1e6, 1078528987),
        ] {
            for metalness in [0.0, 0.25] {
                let glass = OpenPbrBsdf::new(&OpenPbrParams {
                    base_metalness: metalness,
                    specular_roughness: 0.0,
                    specular_ior: ior,
                    transmission_weight: 1.0,
                    ..OpenPbrParams::default()
                })
                .unwrap();
                for bits in [reference_bits - 2, reference_bits, reference_bits + 2] {
                    let interior = f32::from_bits(bits);
                    for theta in [interior, PI - interior] {
                        let wo = plane_direction(theta);
                        let events = delta_events(&glass, theta);
                        for event in &events {
                            assert!((event.direction.length() - 1.0).abs() <= 2e-7);
                        }
                        let sample =
                            |u| glass.sample_with_mode(wo, u, [0.5; 2], TransportMode::Importance);
                        let reflection = sample(1.0 - f32::EPSILON).unwrap();
                        assert!(reflection.is_delta);
                        assert_ne!(reflection.lobe, LobeKind::DielectricTransmission);
                        let mut reflected_weight = Rgb::ZERO;
                        for event in events
                            .iter()
                            .filter(|event| event.lobe != LobeKind::DielectricTransmission)
                        {
                            assert_eq!(event.direction, reflection.wi);
                            reflected_weight += event.weight;
                        }
                        assert_eq!(reflected_weight, reflection.value);
                        // The dielectric group has one weight each for reflection and transmission.
                        let u = if metalness == 0.0 {
                            0.0
                        } else {
                            metalness / (metalness + 2.0 * (1.0 - metalness)) + f32::EPSILON
                        };
                        let transmission = sample(u)
                            .filter(|sample| sample.lobe == LobeKind::DielectricTransmission);
                        let diagnostic = events
                            .iter()
                            .find(|event| event.lobe == LobeKind::DielectricTransmission);
                        assert_eq!(
                            diagnostic.map(|event| (event.direction, event.weight)),
                            transmission.map(|sample| (sample.wi, sample.value)),
                            "IOR {ior}, theta {theta}, metalness {metalness}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rough_materials_and_invalid_angles_have_no_delta_arrows() {
        let rough = OpenPbrBsdf::new(&OpenPbrParams {
            specular_roughness: 0.3,
            ..OpenPbrParams::default()
        })
        .unwrap();
        assert!(delta_events(&rough, 0.0).is_empty());

        let smooth = OpenPbrBsdf::new(&OpenPbrParams {
            specular_roughness: 0.0,
            ..OpenPbrParams::default()
        })
        .unwrap();
        for angle in [f32::NAN, -1.0, PI * 0.5, PI + 0.1] {
            assert!(delta_events(&smooth, angle).is_empty());
        }
    }
}
