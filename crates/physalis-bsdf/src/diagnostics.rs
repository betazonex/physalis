//! Cross-sections and directional White Furnace estimates for OpenPBR materials.

use std::f32::consts::{PI, TAU};

use physalis_math::{IndependentSampler, Rgb, Sampler, Vec3};

use crate::{BsdfEval, OpenPbrBsdf, TransportMode};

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
