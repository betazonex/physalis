//! Cross-sections and directional White Furnace estimates for OpenPBR materials.

use std::f32::consts::{PI, TAU};

use physalis_math::{IndependentSampler, Rgb, Sampler, Vec3};

use crate::{BsdfEval, LobeKind, OpenPbrBsdf, TransportMode};

/// Default White Furnace angles in degrees, excluding exact grazing.
pub const FURNACE_ANGLES_DEGREES: [f32; 8] = [0.0, 30.0, 60.0, 80.0, 100.0, 120.0, 150.0, 180.0];

/// Default Monte Carlo trials per angle for a refined White Furnace sweep.
pub const FURNACE_SPP: u32 = 8192;

/// Default White Furnace sampling seed.
pub const FURNACE_SEED: u64 = 0;

/// An angular cross-section through the local Z axis.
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
    /// Continuous radiance BSDF, including its lobe values.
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
    lobe_cross_section_at_azimuth(bsdf, theta_i, 0.0, sample_count)
}

/// Samples a cross-section in a plane rotated from +X toward +Y by `azimuth` radians.
///
/// The incident angle, sample count, and grazing rules follow [lobe_cross_section].
#[must_use]
pub fn lobe_cross_section_at_azimuth(
    bsdf: &OpenPbrBsdf,
    theta_i: f32,
    azimuth: f32,
    sample_count: u32,
) -> Option<LobeSlice> {
    let axis = azimuth_axis(azimuth)?;
    let incident = in_plane(reference_direction(theta_i)?, axis);
    if sample_count == 0 {
        return None;
    }
    let samples = (0..sample_count)
        .map(|i| {
            let angle = midpoint_angle(i, sample_count);
            lobe_sample(
                bsdf,
                incident,
                angle,
                in_plane(plane_direction(angle), axis),
            )
        })
        .collect();
    Some(LobeSlice { incident, samples })
}

/// Samples a cross-section with a uniform baseline plus extra points around
/// continuous GGX reflection and transmission peaks.
///
/// Uses the same incident angles and validity rules as [lobe_cross_section].
/// Samples are sorted by signed outgoing angle in [-π, π), with exact mirror
/// and Snell directions taking precedence over coincident baseline samples.
#[must_use]
pub fn adaptive_lobe_cross_section(
    bsdf: &OpenPbrBsdf,
    theta_i: f32,
    baseline_samples: u32,
) -> Option<LobeSlice> {
    adaptive_lobe_cross_section_at_azimuth(bsdf, theta_i, 0.0, baseline_samples)
}

/// Samples an adaptive cross-section in the specified tangent-frame azimuth.
///
/// The azimuth is in radians and follows [lobe_cross_section_at_azimuth].
#[must_use]
pub fn adaptive_lobe_cross_section_at_azimuth(
    bsdf: &OpenPbrBsdf,
    theta_i: f32,
    azimuth: f32,
    baseline_samples: u32,
) -> Option<LobeSlice> {
    let axis = azimuth_axis(azimuth)?;
    let reference = reference_direction(theta_i)?;
    let incident = in_plane(reference, axis);
    if baseline_samples == 0 {
        return None;
    }
    let mut directions = Vec::with_capacity(baseline_samples as usize);
    bsdf.polar_specular_directions(reference, axis, |outgoing| {
        let angle = outgoing.x.atan2(outgoing.z);
        directions.push((
            if angle == PI { -PI } else { angle + 0.0 },
            in_plane(outgoing, axis),
        ));
    });
    directions.extend((0..baseline_samples).map(|i| {
        let angle = midpoint_angle(i, baseline_samples);
        (angle, in_plane(plane_direction(angle), axis))
    }));
    // Stable sorting retains the exact peak before refinements and midpoints.
    directions.sort_by(|(a, _), (b, _)| a.total_cmp(b));
    directions.dedup_by(|(a, _), (b, _)| *a == *b);
    let samples = directions
        .into_iter()
        .map(|(angle, outgoing)| lobe_sample(bsdf, incident, angle, outgoing))
        .collect();
    Some(LobeSlice { incident, samples })
}

fn azimuth_axis(azimuth: f32) -> Option<Vec3> {
    if !azimuth.is_finite() {
        return None;
    }
    let (sin, cos) = azimuth.sin_cos();
    Some(Vec3::new(cos, sin, 0.0))
}

fn in_plane(direction: Vec3, axis: Vec3) -> Vec3 {
    Vec3::new(direction.x * axis.x, direction.x * axis.y, direction.z)
}

fn midpoint_angle(index: u32, count: u32) -> f32 {
    -PI + TAU * ((index as f32 + 0.5) / count as f32)
}

fn lobe_sample(bsdf: &OpenPbrBsdf, incident: Vec3, angle: f32, outgoing: Vec3) -> LobeSample {
    let cosine = incident.z.abs();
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
}

/// A discrete scattering event.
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
/// The reference angle follows [lobe_cross_section]. Invalid angles and grazing
/// incidence return no events. On solid rough interfaces, only index-matched
/// transmission is reported as an impulse, which is straight through regardless
/// of roughness. Near-smooth thin-walled sheets also report partial reflection
/// and straight-through transmission impulses while their effective squared
/// roughness (for reflection, and IOR-scaled for transmission, such as at
/// `specular_roughness = 0.005` and `IOR = 1.5`) remains below the continuous
/// transition threshold (`1e-4`). Metallic and specular reflection are reported
/// separately when both contribute.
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
    /// Per-lobe contributions to directional albedo, including delta events.
    ///
    /// These values are integrated RGB coefficients in the same measure as
    /// [Self::directional_albedo].
    pub directional_albedo_lobes: crate::LobeValues,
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
    white_furnace_at_azimuth(bsdf, angles, 0.0, sample_count, seed)
}

/// Estimates the White Furnace response in a plane at the given azimuth in radians.
///
/// Angles and sampling follow [white_furnace]. The azimuth follows
/// [lobe_cross_section_at_azimuth].
#[must_use]
pub fn white_furnace_at_azimuth(
    bsdf: &OpenPbrBsdf,
    angles: &[f32],
    azimuth: f32,
    sample_count: u32,
    seed: u64,
) -> Option<FurnaceReport> {
    furnace_sweep::<false>(
        bsdf,
        angles,
        azimuth_axis(azimuth)?,
        sample_count,
        seed,
        || false,
    )
    .map(|sweep| sweep.report)
}

/// White Furnace results with standard error measured directly on luminance.
#[derive(Debug, Clone, PartialEq)]
pub struct FurnaceSweep {
    /// RGB estimates and energy-conservation statistics.
    pub report: FurnaceReport,
    /// Per-angle standard error of luminance, accounting for RGB covariance.
    pub luminance_standard_error: Vec<f32>,
}

/// Evaluates the same sweep as [white_furnace], checking for cancellation before
/// each Monte Carlo trial. Returns None on cancellation or invalid inputs.
#[must_use]
pub fn white_furnace_with_cancel_check(
    bsdf: &OpenPbrBsdf,
    angles: &[f32],
    sample_count: u32,
    seed: u64,
    cancelled: impl FnMut() -> bool,
) -> Option<FurnaceSweep> {
    furnace_sweep::<true>(bsdf, angles, Vec3::X, sample_count, seed, cancelled)
}

fn furnace_sweep<const LUMINANCE: bool>(
    bsdf: &OpenPbrBsdf,
    angles: &[f32],
    axis: Vec3,
    sample_count: u32,
    seed: u64,
    mut cancelled: impl FnMut() -> bool,
) -> Option<FurnaceSweep> {
    if sample_count < 2 || angles.is_empty() {
        return None;
    }
    let mut samples = Vec::with_capacity(angles.len());
    let mut luminance_standard_error = Vec::new();
    if LUMINANCE {
        luminance_standard_error.reserve_exact(angles.len());
    }
    for &angle in angles {
        let outgoing = in_plane(reference_direction(angle)?, axis);
        let (sample, luminance_error) =
            furnace_at::<LUMINANCE>(bsdf, outgoing, sample_count, seed, &mut cancelled)?;
        samples.push(sample);
        if LUMINANCE {
            luminance_standard_error.push(luminance_error);
        }
    }
    let max_excess = samples
        .iter()
        .flat_map(|point| point.directional_albedo.to_array())
        .map(|channel| channel - 1.0)
        .fold(0.0, f32::max);
    Some(FurnaceSweep {
        report: FurnaceReport {
            samples,
            max_excess,
        },
        luminance_standard_error,
    })
}

fn furnace_at<const LUMINANCE: bool>(
    bsdf: &OpenPbrBsdf,
    outgoing: Vec3,
    sample_count: u32,
    seed: u64,
    cancelled: &mut impl FnMut() -> bool,
) -> Option<(FurnaceSample, f32)> {
    let mut mean = [0.0; 3];
    let mut m2 = [0.0; 3];
    let mut radiance = [0.0; 3];
    let mut lobe_means = [[0.0; 3]; 7];
    let mut luminance_mean = 0.0;
    let mut luminance_m2 = 0.0;
    for i in 0..sample_count {
        if cancelled() {
            return None;
        }
        let n = f64::from(i) + 1.0;
        let mut sampler =
            IndependentSampler::new([outgoing.x.to_bits(), outgoing.z.to_bits()], i, seed);
        let direction = bsdf.sample_resolved(
            outgoing,
            sampler.next_1d(),
            sampler.next_2d(),
            TransportMode::Importance,
        );
        let (power, scale, lobes, weight) = direction.map_or(
            ([0.0; 3], 1.0, crate::LobeValues::default(), 0.0),
            |(sample, lobes)| {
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
                    lobes,
                    weight,
                )
            },
        );
        for (mean, lobe) in lobe_means.iter_mut().zip([
            lobes.diffuse,
            lobes.specular,
            lobes.metallic,
            lobes.transmission,
            lobes.coat,
            lobes.fuzz,
            lobes.subsurface,
        ]) {
            for (channel, value) in mean.iter_mut().zip(lobe.to_array()) {
                *channel += (f64::from(value) * weight - *channel) / n;
            }
        }
        for channel in 0..3 {
            let delta = power[channel] - mean[channel];
            mean[channel] += delta / n;
            m2[channel] += delta * (power[channel] - mean[channel]);
            radiance[channel] += (power[channel] * scale - radiance[channel]) / n;
        }
        if LUMINANCE {
            let luminance = power[0] * f64::from(0.2126_f32)
                + power[1] * f64::from(0.7152_f32)
                + power[2] * f64::from(0.0722_f32);
            let delta = luminance - luminance_mean;
            luminance_mean += delta / n;
            luminance_m2 += delta * (luminance - luminance_mean);
        }
    }
    let n = f64::from(sample_count);
    let rgb = |v: [f64; 3]| Rgb::from_array(v.map(|x| x as f32));
    let standard_error = |v: f64| (v / ((n - 1.0) * n)).max(0.0).sqrt();
    let [
        diffuse,
        specular,
        metallic,
        transmission,
        coat,
        fuzz,
        subsurface,
    ] = lobe_means.map(rgb);
    let sample = FurnaceSample {
        outgoing,
        radiance: rgb(radiance),
        directional_albedo: rgb(mean),
        directional_albedo_lobes: crate::LobeValues {
            diffuse,
            specular,
            metallic,
            transmission,
            coat,
            fuzz,
            subsurface,
        },
        standard_error: rgb(m2.map(standard_error)),
        sample_count,
    };
    let luminance_error = if LUMINANCE {
        standard_error(luminance_m2) as f32
    } else {
        0.0
    };
    Some((sample, luminance_error))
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
    fn adaptive_slice_resolves_a_narrow_conductor_peak() {
        let bsdf = OpenPbrBsdf::new_with_options(
            &OpenPbrParams {
                base_color: [1.0; 3],
                base_metalness: 1.0,
                specular_roughness: 0.01,
                ..OpenPbrParams::default()
            },
            BsdfOptions {
                multiscatter: false,
            },
        )
        .unwrap();
        let uniform = lobe_cross_section(&bsdf, 0.0, 720).unwrap();
        let adaptive = adaptive_lobe_cross_section(&bsdf, 0.0, 720).unwrap();
        let peak = adaptive
            .samples
            .iter()
            .find(|point| point.angle == 0.0)
            .unwrap();
        let direct = bsdf.eval_lobes(Vec3::Z, Vec3::Z);
        let analytic = 1.0 / (4.0 * PI * 1e-8);
        assert_eq!(peak.breakdown, direct);
        assert!((peak.value.luminance() / analytic - 1.0).abs() < 1e-5);
        assert!(
            uniform
                .samples
                .iter()
                .all(|point| point.value.luminance() < analytic / 1000.0)
        );
        assert!(
            adaptive
                .samples
                .iter()
                .filter(|point| point.angle.abs() < 2e-4)
                .count()
                >= 5
        );
    }

    #[test]
    fn adaptive_slice_resolves_dielectric_peaks_on_both_sides_and_at_the_seam() {
        let bsdf = OpenPbrBsdf::new_with_options(
            &OpenPbrParams {
                base_weight: 0.0,
                specular_ior: 1.5,
                specular_roughness: 0.01,
                transmission_weight: 1.0,
                ..OpenPbrParams::default()
            },
            BsdfOptions {
                multiscatter: false,
            },
        )
        .unwrap();
        for angle in [0.0_f32, 37.0, 153.0].map(f32::to_radians) {
            let slice = adaptive_lobe_cross_section(&bsdf, angle, 720).unwrap();
            let incident = slice.incident;
            let ratio = if incident.z > 0.0 { 1.0 / 1.5 } else { 1.5 };
            let x = -incident.x * ratio;
            let snell = Vec3::new(x, 0.0, -(1.0 - x * x).sqrt().copysign(incident.z));
            let mirror = Vec3::new(-incident.x, 0.0, incident.z);
            for (expected, lobe) in [
                (mirror, LobeKind::SpecularReflection),
                (snell, LobeKind::DielectricTransmission),
            ] {
                let point = slice
                    .samples
                    .iter()
                    .min_by(|a, b| {
                        a.outgoing
                            .distance_squared(expected)
                            .total_cmp(&b.outgoing.distance_squared(expected))
                    })
                    .unwrap();
                assert!(point.outgoing.distance(expected) < 1e-6);
                let actual = point.breakdown.lobes.unwrap().get(lobe).luminance();
                let direct = bsdf
                    .eval_lobes(expected, incident)
                    .lobes
                    .unwrap()
                    .get(lobe)
                    .luminance();
                assert!(direct > 1e4 && (actual / direct - 1.0).abs() < 1e-4);
            }
            assert!(
                slice
                    .samples
                    .windows(2)
                    .all(|pair| pair[0].angle < pair[1].angle)
            );
        }
    }

    #[test]
    fn adaptive_low_ior_transmission_stays_unit_length_across_the_seam() {
        let bsdf = OpenPbrBsdf::new_with_options(
            &OpenPbrParams {
                base_weight: 0.0,
                specular_ior: 0.01,
                specular_roughness: 0.01,
                transmission_weight: 1.0,
                ..OpenPbrParams::default()
            },
            BsdfOptions {
                multiscatter: false,
            },
        )
        .unwrap();
        let slice = adaptive_lobe_cross_section(&bsdf, 0.0, 720).unwrap();
        for point in &slice.samples {
            assert!(
                (point.outgoing.length_squared() - 1.0).abs() <= 4.0 * f32::EPSILON,
                "non-unit direction at {}: {:?}",
                point.angle,
                point.outgoing,
            );
            if point.angle.abs() > PI - 0.03 {
                assert!(
                    point.breakdown.lobes.unwrap().transmission.luminance() > 0.0,
                    "missing transmission at {}",
                    point.angle,
                );
            }
        }
        for sign in [-1.0, 1.0] {
            assert!(slice.samples.iter().any(|point| {
                // The 2-alpha tilt refracts to approximately 0.0198 radians
                // from the seam, between two uniform midpoints.
                (point.outgoing.x * sign - 0.0198).abs() < 1e-5 && point.outgoing.z < 0.0
            }));
        }
    }

    #[test]
    fn cancellable_furnace_stops_inside_an_angle_and_preserves_the_sample_stream() {
        let bsdf = OpenPbrBsdf::new(&OpenPbrParams {
            base_color: [1.0; 3],
            base_metalness: 1.0,
            specular_roughness: 0.7,
            ..OpenPbrParams::default()
        })
        .unwrap();
        let angles = [0.0, 0.5];
        let mut checks = 0;
        assert!(
            white_furnace_with_cancel_check(&bsdf, &angles, 64, 12, || {
                checks += 1;
                checks == 71
            })
            .is_none()
        );
        assert_eq!(checks, 71);
        let sweep = white_furnace_with_cancel_check(&bsdf, &angles, 64, 12, || false).unwrap();
        assert_eq!(sweep.report, white_furnace(&bsdf, &angles, 64, 12).unwrap());
        for (sample, luminance_error) in sweep
            .report
            .samples
            .iter()
            .zip(sweep.luminance_standard_error)
        {
            let [r, g, b] = sample.standard_error.to_array();
            assert!(r > 0.0);
            assert_eq!(r.to_bits(), g.to_bits());
            assert_eq!(r.to_bits(), b.to_bits());
            assert!((r - luminance_error).abs() < 1e-7);
        }
    }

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
                        let sample = |group, branch| {
                            glass.sample_with_mode(
                                wo,
                                group,
                                [branch, 0.5],
                                TransportMode::Importance,
                            )
                        };
                        let reflection = sample(1.0 - f32::EPSILON, 1.0 - f32::EPSILON).unwrap();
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
                        let transmission = sample(u, 0.0)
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
