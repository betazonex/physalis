//! Physical and API regression tests for the OpenPBR core.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use physalis_bsdf::diagnostics::{
    FURNACE_SEED, FurnaceReport, adaptive_lobe_cross_section, delta_events, lobe_cross_section,
    white_furnace, white_furnace_at_azimuth,
};
use physalis_bsdf::{LobeKind, OpenPbrBsdf, OpenPbrParams, TransportMode};
use physalis_math::{Rgb, Sampler, SobolSampler, Vec3};

const SEED: u64 = 1451;
const ANGLES: [f32; 3] = [0.0, 0.65, 1.3];
const FURNACE_SAMPLES: u32 = 65_536;

fn diffuse(roughness: f32) -> OpenPbrParams {
    OpenPbrParams {
        specular_weight: 0.0,
        base_color: [1.0; 3],
        base_diffuse_roughness: roughness,
        ..OpenPbrParams::default()
    }
}

fn metallic(roughness: f32) -> OpenPbrParams {
    OpenPbrParams {
        base_metalness: 1.0,
        base_color: [1.0; 3],
        specular_roughness: roughness,
        ..OpenPbrParams::default()
    }
}

fn glass(roughness: f32) -> OpenPbrParams {
    OpenPbrParams {
        base_weight: 0.0,
        transmission_weight: 1.0,
        specular_roughness: roughness,
        ..OpenPbrParams::default()
    }
}

fn material(params: OpenPbrParams) -> OpenPbrBsdf {
    OpenPbrBsdf::new(&params).expect("valid material")
}

fn furnace(bsdf: &OpenPbrBsdf, angles: &[f32]) -> FurnaceReport {
    white_furnace(bsdf, angles, FURNACE_SAMPLES, SEED).expect("valid furnace settings")
}

fn assert_lossless(report: &FurnaceReport, tolerance: f32) {
    for sample in &report.samples {
        for (albedo, error) in sample
            .directional_albedo
            .to_array()
            .into_iter()
            .zip(sample.standard_error.to_array())
        {
            assert!((albedo - 1.0).abs() < tolerance, "{sample:?}");
            assert!((0.0..0.005).contains(&error), "{sample:?}");
        }
    }
    assert!(report.conserves_energy(tolerance), "{report:?}");
}

fn albedos(report: &FurnaceReport) -> Vec<f32> {
    report
        .samples
        .iter()
        .map(|sample| sample.directional_albedo.to_array()[0])
        .collect()
}

#[test]
fn white_furnace_diffuse() {
    for roughness in [0.0, 0.5, 1.0] {
        let report = furnace(&material(diffuse(roughness)), &ANGLES);
        println!("Diffuse {roughness}: {:?}", albedos(&report));
        assert_lossless(&report, 0.004);
    }
}

#[test]
fn white_furnace_conductor() {
    for roughness in [0.02, 0.25, 0.5, 0.8, 1.0] {
        let report = furnace(&material(metallic(roughness)), &ANGLES);
        println!("Conductor {roughness}: {:?}", albedos(&report));
        assert_lossless(&report, 0.006);
    }
}

#[test]
fn white_furnace_near_smooth_conductor_at_grazing_angles() {
    let bsdf = material(metallic(0.01));
    let angles = [1e-6_f32.acos(), 3e-4_f32.acos()];
    let report = white_furnace(&bsdf, &angles, 1_048_576, SEED).unwrap();
    println!("Grazing conductor: {:?}", report.samples);
    assert_lossless(&report, 0.001);
}

#[test]
fn white_furnace_near_smooth_opaque_dielectric_at_grazing_angles() {
    let bsdf = material(OpenPbrParams {
        base_color: [1.0; 3],
        specular_roughness: 0.01,
        ..OpenPbrParams::default()
    });
    let angles = [1e-4_f32, 3e-4, 4e-4].map(f32::acos);
    let report = white_furnace(&bsdf, &angles, 1_048_576, SEED).unwrap();
    println!("Grazing opaque dielectric: {:?}", report.samples);
    assert_lossless(&report, 0.003);
}

#[test]
fn white_furnace_near_smooth_glass_at_grazing_angle() {
    let bsdf = material(glass(0.01));
    let report = white_furnace(&bsdf, &[3e-4_f32.acos()], 1_048_576, SEED).unwrap();
    println!("Grazing glass: {:?}", report.samples);
    assert_lossless(&report, 0.003);
}

#[test]
fn white_furnace_dielectric_from_both_media() {
    // The last three angles are inside. The middle one lies above the critical angle.
    let angles = [0.0, 0.65, 1.3, PI - 1.3, PI - 0.76, PI];
    for roughness in [0.02, 0.25, 0.5, 0.8] {
        let report = furnace(&material(glass(roughness)), &angles);
        println!("Dielectric {roughness}: {:?}", albedos(&report));
        assert_lossless(&report, 0.007);
    }
}

#[test]
fn white_furnace_layered_and_mixed_dielectrics() {
    let angles = [ANGLES[0], ANGLES[1], ANGLES[2], 0.1_f32.acos()];
    for metalness in [0.0, 0.5] {
        for (roughness, diffuse_roughness) in [
            (0.0, 0.0),
            (0.02, 0.65),
            (0.25, 0.65),
            (0.5, 0.65),
            (0.8, 0.65),
            (1.0, 0.65),
        ] {
            let bsdf = material(OpenPbrParams {
                base_color: [1.0; 3],
                base_metalness: metalness,
                base_diffuse_roughness: diffuse_roughness,
                specular_roughness: roughness,
                specular_ior: 1.5,
                ..OpenPbrParams::default()
            });
            let report = furnace(&bsdf, &angles);
            println!(
                "Layered metalness {metalness}, roughness {roughness}: {:?}",
                albedos(&report)
            );
            assert_lossless(&report, 0.006);

            if roughness == 0.0 {
                // Axisymmetric Lambertian substrate. Integrate its solid-angle
                // density separately from the discrete mirror contribution.
                for theta in angles {
                    let wo = angle(theta);
                    let mirror = bsdf.sample(wo, 0.999, [0.999; 2]).unwrap();
                    assert!(mirror.is_delta);
                    let continuous: f64 = (0..8192)
                        .map(|i| {
                            let mu = (i as f32 + 0.5) / 8192.0;
                            let wi = Vec3::new((1.0 - mu * mu).sqrt(), 0.0, mu);
                            f64::from(bsdf.eval(wo, wi).to_array()[0] * mu)
                        })
                        .sum::<f64>()
                        * f64::from(TAU)
                        / 8192.0;
                    let total = continuous + f64::from(mirror.value.to_array()[0]);
                    assert!((total - 1.0).abs() < 2e-6, "{metalness}, {wo:?}, {total}");
                }
            }
        }
    }
}

#[test]
fn smooth_high_contrast_critical_escape_cone_is_lossless() {
    for (ior, metalness, wo) in [
        (4.0, 0.0, -Vec3::Z),
        (4.0, 0.5, -Vec3::Z),
        (0.25, 0.0, Vec3::Z),
    ] {
        let bsdf = material(OpenPbrParams {
            base_color: [1.0; 3],
            base_metalness: metalness,
            specular_roughness: 0.0,
            specular_ior: ior,
            specular_weight: 2.0,
            ..OpenPbrParams::default()
        });
        let mirror = bsdf.sample(wo, 0.999, [0.999; 2]).unwrap();
        assert!(mirror.is_delta);
        // Integrate independently over the full hemisphere, including the
        // narrow escape cone, using a much finer uniform grid.
        let count = 2_097_152;
        let continuous = (0..count)
            .map(|i| {
                let mu = (i as f32 + 0.5) / count as f32;
                let wi = Vec3::new((1.0 - mu * mu).sqrt(), 0.0, mu) * wo.z;
                f64::from(bsdf.eval(wo, wi).to_array()[0] * mu)
            })
            .sum::<f64>()
            * f64::from(TAU)
            / f64::from(count);
        let total = continuous + f64::from(mirror.value.to_array()[0]);
        println!("Smooth critical IOR {ior}, metalness {metalness}: {total:.9}");
        assert!(
            (total - 1.0).abs() < 2e-5,
            "IOR {ior}, metalness {metalness}: {total}"
        );
    }
}

#[test]
fn rough_dielectric_just_above_critical_cosine_is_lossless() {
    for (ior, cosine) in [(1.5, -0.749_f32), (2.0, -0.871)] {
        let bsdf = material(OpenPbrParams {
            base_color: [1.0; 3],
            specular_roughness: 0.01,
            specular_ior: ior,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &[cosine.acos()], 1_048_576, SEED).unwrap();
        let result = &report.samples[0];
        println!(
            "Rough critical IOR {ior}, cosine {cosine}: {:?} ± {:?}",
            result.directional_albedo, result.standard_error
        );
        assert_lossless(&report, 0.005);
    }
}

#[test]
fn rough_high_contrast_critical_transition_is_lossless() {
    let bsdf = material(OpenPbrParams {
        base_color: [1.0; 3],
        specular_ior: 4.0,
        specular_weight: 2.0,
        specular_roughness: 0.01,
        ..OpenPbrParams::default()
    });
    let cosines = [-0.9966246_f32, -0.9966496];
    let report = white_furnace(&bsdf, &cosines.map(f32::acos), 4_194_304, SEED).unwrap();
    for (&cosine, sample) in cosines.iter().zip(&report.samples) {
        println!(
            "High contrast critical cosine {cosine}: {:?} ± {:?}",
            sample.directional_albedo, sample.standard_error
        );
    }
    assert_lossless(&report, 0.009);
}

#[test]
fn rough_high_contrast_critical_tail_is_lossless() {
    for (ior, wo) in [(4.0, -Vec3::Z), (0.25, Vec3::Z)] {
        let bsdf = material(OpenPbrParams {
            base_color: [1.0; 3],
            specular_ior: ior,
            specular_weight: 2.0,
            specular_roughness: 0.04,
            ..OpenPbrParams::default()
        });
        // At normal incidence the BSDF is axisymmetric. Concentrate an
        // independent solid-angle quadrature at its sharp specular peak.
        let count = 1_048_576;
        let total = (0..count)
            .map(|i| {
                let t = (f64::from(i) + 0.5) / f64::from(count);
                let mu = 1.0 - t.powi(4);
                let sine = ((1.0 - mu) * (1.0 + mu)).sqrt();
                let wi = Vec3::new(sine as f32, 0.0, mu as f32) * wo.z;
                f64::from(bsdf.eval(wo, wi).to_array()[0]) * mu * 4.0 * t.powi(3)
            })
            .sum::<f64>()
            * std::f64::consts::TAU
            / f64::from(count);
        println!("Rough critical tail IOR {ior}: {total:.9}");
        assert!((total - 1.0).abs() < 0.001, "IOR {ior}: {total}");
    }
}

#[test]
fn dielectric_weight_modulates_ior_and_keeps_glass_lossless() {
    let mut params = glass(0.0);
    params.specular_weight = 0.0;
    let matched = material(params.clone());
    for wo in [Vec3::Z, angle(0.65), -angle(0.65), -angle(1.3)] {
        for selector in [0.0, 0.99, 1.0 - f32::EPSILON] {
            let sample = matched.sample(wo, selector, [0.5; 2]).unwrap();
            assert!(sample.is_delta && sample.wi.abs_diff_eq(-wo, 1e-6));
            assert_eq!(sample.lobe, LobeKind::DielectricTransmission);
            assert_eq!(sample.pdf, 1.0);
            assert_eq!(sample.eta, 1.0);
            assert_eq!(sample.value, Rgb::ONE);
        }
    }

    for weight in [0.25, 0.5, 0.75] {
        params.specular_weight = weight;
        let smooth = material(params.clone());
        let reflection = smooth.sample(Vec3::Z, 0.9999, [0.9999; 2]).unwrap();
        let transmission = smooth.sample(Vec3::Z, 0.0, [0.5; 2]).unwrap();
        let root = (0.04 * weight).sqrt();
        assert_eq!(reflection.lobe, LobeKind::SpecularReflection);
        close(reflection.value, Rgb::ONE * (0.04 * weight), 1e-6);
        assert!((reflection.pdf - 0.04 * weight).abs() < 1e-7);
        assert!((transmission.eta - (1.0 + root) / (1.0 - root)).abs() < 1e-6);

        let rough = material(OpenPbrParams {
            specular_roughness: 0.5,
            ..params.clone()
        });
        let report = furnace(&rough, &[0.0, 1.3, PI - 1.3, PI]);
        println!("Glass weight {weight}: {:?}", albedos(&report));
        assert_lossless(&report, 0.004);
    }
}

#[test]
fn dielectric_reflection_is_tinted_only_from_the_exterior() {
    let black = material(OpenPbrParams {
        specular_color: [0.0; 3],
        ..glass(0.0)
    });
    let inside = Vec3::new(3.0_f32.sqrt() * 0.5, 0.0, -0.5);
    for selector in [0.0, 0.5, 1.0 - f32::EPSILON] {
        let tir = black.sample(inside, selector, [0.5; 2]).unwrap();
        assert!(tir.is_delta && tir.wi.abs_diff_eq(Vec3::new(-inside.x, 0.0, -0.5), 1e-6));
        assert_eq!(tir.lobe, LobeKind::SpecularReflection);
        assert_eq!(tir.pdf, 1.0);
        assert_eq!(tir.value, Rgb::ONE);
    }
    let exterior = black.sample(Vec3::Z, 0.999, [0.999; 2]).unwrap();
    assert_eq!(exterior.lobe, LobeKind::DielectricTransmission);
    assert_eq!(exterior.pdf, 1.0);
    close(exterior.value, Rgb::ONE * (0.96 / 2.25), 1e-6);

    let tint = [0.0, 0.25, 0.5];
    let tinted_smooth = material(OpenPbrParams {
        specular_color: tint,
        ..glass(0.0)
    });
    let reflection = tinted_smooth.sample(Vec3::Z, 0.999, [0.999; 2]).unwrap();
    assert_eq!(reflection.lobe, LobeKind::SpecularReflection);
    close(reflection.value, Rgb::from_array(tint) * 0.04, 1e-6);

    let tinted_rough = material(OpenPbrParams {
        specular_color: tint,
        ..glass(0.65)
    });
    let white_rough = material(glass(0.65));
    for wo in [Vec3::Z, inside] {
        let wi = Vec3::new(-wo.x, 0.0, wo.z);
        let white = white_rough.eval(wo, wi);
        assert!(white.luminance() > 0.0);
        let factor = if wo.z > 0.0 {
            Rgb::from_array(tint)
        } else {
            Rgb::ONE
        };
        close(tinted_rough.eval(wo, wi), white * factor, 1e-6);
    }
}

#[test]
fn nearly_matched_transmission_is_reciprocal() {
    let ior = 1.0002;
    let bsdf = material(OpenPbrParams {
        specular_ior: ior,
        ..glass(0.01)
    });
    let wo = Vec3::new(0.6, 0.0, 0.8);
    let wi = Vec3::new(-0.59988004, 0.0, -0.800_090_015_f64 as f32);
    let forward = bsdf.eval(wo, wi);
    let reverse = bsdf.eval(wi, wo);
    assert!(forward.is_finite() && forward.luminance() > 1e14);
    close(forward * (ior * ior), reverse, 1e-6);
    close(
        bsdf.eval_with_mode(wo, wi, TransportMode::Importance),
        reverse,
        1e-6,
    );
}

fn sphere([u, v]: [f32; 2]) -> Vec3 {
    let z = 2.0 * u - 1.0;
    let r = (1.0 - z * z).sqrt();
    let (sin, cos) = (TAU * v).sin_cos();
    Vec3::new(r * cos, r * sin, z)
}

fn angle(theta: f32) -> Vec3 {
    Vec3::new(theta.sin(), 0.0, theta.cos())
}

#[test]
fn continuous_pdf_normalizes_and_samples_match_queries() {
    let cases = [
        diffuse(0.75),
        metallic(0.7),
        OpenPbrParams {
            base_weight: 0.0,
            specular_roughness: 0.7,
            ..OpenPbrParams::default()
        },
        glass(0.7),
        OpenPbrParams {
            specular_color: [0.0; 3],
            ..glass(0.7)
        },
        OpenPbrParams {
            base_metalness: 0.4,
            transmission_weight: 0.8,
            specular_roughness: 0.7,
            ..OpenPbrParams::default()
        },
    ];
    for params in cases {
        let bsdf = OpenPbrBsdf::new(&params).unwrap();
        for wo in [Vec3::Z, angle(1.26), -angle(0.82)] {
            let mut integral = 0.0;
            for i in 0..65_536 {
                let mut rng = SobolSampler::new([3, 5], i, SEED);
                let direction = sphere(rng.next_2d());
                integral += f64::from(bsdf.pdf(wo, direction));
                if i < 4096 {
                    let sample = bsdf
                        .sample(wo, rng.next_1d(), rng.next_2d())
                        .expect("continuous mixture");
                    assert!(!sample.is_delta);
                    assert!(sample.wi.is_normalized());
                    assert!(sample.pdf > 0.0 && sample.pdf.is_finite());
                    assert_eq!(sample.pdf.to_bits(), bsdf.pdf(wo, sample.wi).to_bits());
                    assert_eq!(sample.value, bsdf.eval(wo, sample.wi));
                    assert_non_negative(sample.value);
                }
            }
            let integral = integral * (4.0 * f64::from(PI)) / 65_536.0;
            assert!(
                (integral - 1.0).abs() < 0.012,
                "{params:?}, {wo:?}, integral {integral}"
            );
        }
    }
}

fn assert_non_negative(value: Rgb) {
    assert!(
        value.is_finite() && value.to_array().into_iter().all(|v| v >= 0.0),
        "{value:?}"
    );
}

fn close(a: Rgb, b: Rgb, tolerance: f32) {
    for (x, y) in a.to_array().into_iter().zip(b.to_array()) {
        assert!(
            (x - y).abs() <= tolerance * x.abs().max(y.abs()).max(1e-6),
            "{a:?} != {b:?}"
        );
    }
}

#[test]
fn high_contrast_critical_reflection_is_reciprocal() {
    let bsdf = material(OpenPbrParams {
        base_color: [1.0; 3],
        specular_ior: 4.0,
        specular_weight: 2.0,
        specular_roughness: 0.01,
        ..OpenPbrParams::default()
    });
    let wo = Vec3::new(0.08209408, 0.0, -0.9966246);
    let wi = Vec3::new(-0.08178826, 0.0007834594, -0.9966495);
    let forward = bsdf.eval(wo, wi);
    let reverse = bsdf.eval(wi, wo);
    println!("Critical reflection forward {forward:?}, reverse {reverse:?}");
    assert!(forward.is_finite() && forward.luminance() > 0.0);
    close(forward, reverse, 1e-7);
}

#[test]
fn reflection_is_reciprocal_and_refraction_is_adjoint() {
    let bsdf = material(OpenPbrParams {
        base_metalness: 0.3,
        base_diffuse_roughness: 0.45,
        transmission_weight: 0.7,
        specular_roughness: 0.65,
        ..OpenPbrParams::default()
    });
    for i in 0..2048 {
        let mut rng = SobolSampler::new([5, 7], i, SEED);
        let wo = sphere(rng.next_2d());
        let wi = sphere(rng.next_2d());
        if wo.z.signum() == wi.z.signum() {
            close(bsdf.eval(wo, wi), bsdf.eval(wi, wo), 0.0001);
        } else {
            close(
                bsdf.eval_with_mode(wo, wi, TransportMode::Importance),
                bsdf.eval(wi, wo),
                0.001,
            );
        }
    }
}

#[test]
fn smooth_interface_handles_fresnel_tir_and_transport_scaling() {
    let bsdf = material(glass(0.0));
    let reflected = bsdf.sample(Vec3::Z, 0.99, [0.99, 0.7]).unwrap();
    let transmitted = bsdf.sample(Vec3::Z, 0.25, [0.3, 0.7]).unwrap();
    assert!(reflected.is_delta && transmitted.is_delta);
    assert_eq!(reflected.lobe, LobeKind::SpecularReflection);
    assert_eq!(transmitted.lobe, LobeKind::DielectricTransmission);
    assert_eq!(reflected.wi, Vec3::Z);
    assert_eq!(transmitted.wi, -Vec3::Z);
    assert!((reflected.pdf - 0.04).abs() < 1e-6);
    assert!((reflected.pdf + transmitted.pdf - 1.0).abs() < 1e-7);
    assert_eq!(reflected.eta, 1.0);
    assert!((transmitted.eta - 1.5).abs() < 1e-6);
    close(transmitted.value / transmitted.pdf, Rgb::ONE / 2.25, 1e-6);
    let adjoint = bsdf
        .sample_with_mode(Vec3::Z, 0.25, [0.3, 0.7], TransportMode::Importance)
        .unwrap();
    assert_eq!(adjoint.pdf, transmitted.pdf);
    close(adjoint.value / adjoint.pdf, Rgb::ONE, 1e-6);
    assert_eq!(bsdf.eval(Vec3::Z, -Vec3::Z), Rgb::ZERO);
    assert_eq!(bsdf.pdf(Vec3::Z, -Vec3::Z), 0.0);

    let inside = -angle(1.0);
    let tir = bsdf.sample(inside, 0.0, [0.0, 0.0]).unwrap();
    assert!(tir.is_delta && tir.wi.z < 0.0);
    assert_eq!(tir.pdf, 1.0);
    assert_eq!(tir.value, Rgb::ONE);
    let normal_exit = bsdf.sample(-Vec3::Z, 0.0, [0.0, 0.0]).unwrap();
    assert!((normal_exit.eta - 2.0 / 3.0).abs() < 1e-6);
    close(normal_exit.value / normal_exit.pdf, Rgb::ONE * 2.25, 1e-6);

    let oblique = bsdf.sample(angle(0.4), 0.0, [0.2, 0.4]).unwrap();
    assert!(oblique.wi.z < 0.0);
    assert!((oblique.wi.x + 0.4_f32.sin() / 1.5).abs() < 1e-6);

    let adjusted = material(OpenPbrParams {
        specular_weight: 0.5,
        ..glass(0.0)
    });
    let bounce = adjusted.sample(Vec3::Z, 0.999, [0.999; 2]).unwrap();
    assert!((bounce.pdf - 0.02).abs() < 1e-6);

    let matched = material(OpenPbrParams {
        specular_ior: 1.0,
        ..glass(0.75)
    });
    let straight = matched.sample(angle(0.4), 0.5, [0.2, 0.4]).unwrap();
    assert!(straight.is_delta && straight.wi.abs_diff_eq(-angle(0.4), 1e-6));
    assert_eq!(straight.eta, 1.0);
}

#[test]
fn smooth_mirror_combines_coincident_delta_lobes() {
    let bsdf = material(OpenPbrParams {
        base_weight: 1.0,
        base_metalness: 0.4,
        specular_roughness: 0.0,
        transmission_weight: 1.0,
        base_color: [1.0; 3],
        ..OpenPbrParams::default()
    });
    let metal = bsdf.sample(Vec3::Z, 0.1, [0.4; 2]).unwrap();
    let reflection = bsdf.sample(Vec3::Z, 0.99, [0.99; 2]).unwrap();
    let transmission = bsdf.sample(Vec3::Z, 0.6, [0.4; 2]).unwrap();
    assert_eq!(metal.lobe, LobeKind::Metallic);
    assert_eq!(reflection.lobe, LobeKind::SpecularReflection);
    assert_eq!(metal.wi, reflection.wi);
    assert_eq!(metal.pdf.to_bits(), reflection.pdf.to_bits());
    assert_eq!(metal.value, reflection.value);
    assert!((metal.pdf + transmission.pdf - 1.0).abs() < 1e-6);
}

#[test]
fn f82_tint_sets_the_reference_angle_and_preserves_normal_incidence() {
    let f0 = [0.61, 0.55, 0.34];
    let tint = [0.7, 0.8, 1.0];
    let bsdf = material(OpenPbrParams {
        base_color: f0,
        specular_color: tint,
        ..metallic(0.0)
    });
    let sample = |wo| bsdf.sample(wo, 0.5, [0.5; 2]).unwrap().value;
    assert_eq!(sample(Vec3::Z), Rgb::from_array(f0));
    let mu = 1.0 / 7.0;
    let reference = Rgb::from_array(f0.map(|f| f + (1.0 - f) * (6.0_f32 / 7.0).powi(5)));
    close(
        sample(Vec3::new((1.0_f32 - mu * mu).sqrt(), 0.0, mu)),
        reference * Rgb::from_array(tint),
        1e-6,
    );
}

#[test]
fn grazing_and_invalid_directions_are_safe() {
    let bsdf = material(glass(0.02));
    let gaze = Vec3::new(1.0, 0.0, 2e-7);
    for wo in [gaze, -gaze, Vec3::Z, -Vec3::Z] {
        for wi in [gaze, -gaze, Vec3::Z, -Vec3::Z] {
            assert_non_negative(bsdf.eval(wo, wi));
            let pdf = bsdf.pdf(wo, wi);
            assert!(pdf.is_finite() && pdf >= 0.0);
        }
        for u in [0.0, 0.001, 0.5, 1.0 - f32::EPSILON] {
            if let Some(sample) = bsdf.sample(wo, u, [u, u]) {
                assert_non_negative(sample.value);
                assert!(sample.pdf.is_finite() && sample.pdf > 0.0);
            }
        }
    }
    for invalid in [
        Vec3::ZERO,
        Vec3::X,
        Vec3::NAN,
        Vec3::splat(f32::INFINITY),
        Vec3::Z * 2.0,
    ] {
        assert_eq!(bsdf.eval(invalid, Vec3::Z), Rgb::ZERO);
        assert_eq!(bsdf.eval(Vec3::Z, invalid), Rgb::ZERO);
        assert_eq!(bsdf.pdf(Vec3::Z, invalid), 0.0);
        assert!(bsdf.sample(invalid, 0.5, [0.5; 2]).is_none());
    }
    assert!(bsdf.sample(Vec3::Z, f32::NAN, [0.5; 2]).is_none());
    assert!(bsdf.sample(Vec3::Z, 0.5, [1.0, 0.5]).is_none());
}

#[test]
fn diagnostics_expose_lobes_and_repeat_identically() {
    let bsdf = material(OpenPbrParams {
        base_metalness: 0.25,
        transmission_weight: 0.5,
        specular_roughness: 0.65,
        ..OpenPbrParams::default()
    });
    let slice = lobe_cross_section(&bsdf, 0.75, 127).unwrap();
    assert_eq!(slice.samples.len(), 127);
    assert!(slice.incident.abs_diff_eq(angle(0.75), 1e-7));
    let mut seen = [false; 4];
    for point in slice.samples {
        let lobes = point.breakdown.lobes.unwrap();
        assert_eq!(lobes.total(), point.value);
        assert_eq!(
            point.breakdown,
            bsdf.eval_lobes(point.outgoing, slice.incident)
        );
        assert_eq!(
            point.cosine_weighted.total,
            point.value * slice.incident.z.abs()
        );
        close(
            point.cosine_weighted.lobes.unwrap().total(),
            point.cosine_weighted.total,
            1e-6,
        );
        for (seen, lobe) in seen.iter_mut().zip([
            lobes.diffuse,
            lobes.specular,
            lobes.metallic,
            lobes.transmission,
        ]) {
            assert_non_negative(lobe);
            *seen |= lobe != Rgb::ZERO;
        }
    }
    assert!(seen.into_iter().all(|seen| seen));
    let first = white_furnace(&bsdf, &ANGLES, 1024, SEED).unwrap();
    let second = white_furnace(&bsdf, &ANGLES, 1024, SEED).unwrap();
    for (a, b) in first.samples.iter().zip(&second.samples) {
        for (first, second) in [
            (a.directional_albedo, b.directional_albedo),
            (a.radiance, b.radiance),
            (a.standard_error, b.standard_error),
        ] {
            assert_eq!(
                first.to_array().map(f32::to_bits),
                second.to_array().map(f32::to_bits)
            );
        }
        assert_eq!(a.sample_count, 1024);
    }
    assert_eq!(first.max_excess.to_bits(), second.max_excess.to_bits());
    assert!(white_furnace(&bsdf, &[], 1024, SEED).is_none());
    assert!(white_furnace(&bsdf, &[0.0], 1, SEED).is_none());
    assert!(lobe_cross_section(&bsdf, f32::NAN, 127).is_none());
    assert!(lobe_cross_section(&bsdf, 0.0, 0).is_none());
    let grazing = PI / 2.0;
    assert!(grazing.cos().abs() < 1e-7);
    assert!(lobe_cross_section(&bsdf, grazing, 127).is_none());
    assert!(white_furnace(&bsdf, &[0.0, grazing], 1024, SEED).is_none());
}

#[test]
fn serde_defaults_round_trip_and_reject_non_finite_parameters() {
    let legacy = r#"{"base_color":[0.8,0.8,0.8],"specular_roughness":0.3,"base_metalness":0}"#;
    let params: OpenPbrParams = serde_json::from_str(legacy).unwrap();
    assert_eq!(params, OpenPbrParams::default());
    let json = serde_json::to_string(&params).unwrap();
    assert_eq!(
        serde_json::from_str::<OpenPbrParams>(&json).unwrap(),
        params
    );

    let mut wire = serde_json::to_value(&params)
        .unwrap()
        .as_object()
        .unwrap()
        .clone();
    for (key, good) in wire.clone() {
        if good.is_boolean() {
            continue;
        }
        wire.remove(&key);
        let mut source = serde_json::to_string(&wire).unwrap();
        source.pop();
        if good.is_array() {
            source.push_str(&format!(",\"{key}\":[0,1e39,0]}}"));
        } else {
            source.push_str(&format!(",\"{key}\":1e39}}"));
        }
        assert!(
            serde_json::from_str::<OpenPbrParams>(&source).is_err(),
            "{key}"
        );
        wire.insert(key, good);
    }

    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for i in 0..17 {
            let mut bad = params.clone();
            let [br, bg, bb] = &mut bad.base_color;
            let [sr, sg, sb] = &mut bad.specular_color;
            let [tr, tg, tb] = &mut bad.transmission_color;
            let fields = [
                br,
                bg,
                bb,
                sr,
                sg,
                sb,
                tr,
                tg,
                tb,
                &mut bad.base_diffuse_roughness,
                &mut bad.base_metalness,
                &mut bad.base_weight,
                &mut bad.specular_ior,
                &mut bad.specular_roughness_anisotropy,
                &mut bad.specular_roughness,
                &mut bad.specular_weight,
                &mut bad.transmission_weight,
            ];
            *fields[i] = invalid;
            assert!(serde_json::to_string(&bad).is_err(), "{i}");
            assert!(OpenPbrBsdf::new(&bad).is_err(), "{i}");
        }
    }
}

#[test]
fn physical_ranges_are_shared_by_serde_and_runtime() {
    let valid = OpenPbrParams {
        specular_ior: 1.0,
        ..OpenPbrParams::default()
    };
    let json = serde_json::to_value(&valid).unwrap();
    assert_eq!(
        serde_json::from_value::<OpenPbrParams>(json.clone()).unwrap(),
        valid
    );
    assert!(OpenPbrBsdf::try_from(valid.clone()).is_ok());

    for (key, invalid) in [
        ("base_color", serde_json::json!([-0.1, 0.0, 1.0])),
        ("specular_color", serde_json::json!([1.0, 1.1, 0.0])),
        ("transmission_color", serde_json::json!([1.0, 1.0, -0.1])),
        ("base_weight", serde_json::json!(-0.1)),
        ("base_metalness", serde_json::json!(2.0)),
        ("base_diffuse_roughness", serde_json::json!(1.1)),
        ("specular_roughness", serde_json::json!(-0.2)),
        ("specular_weight", serde_json::json!(-0.1)),
        ("specular_ior", serde_json::json!(0.0)),
        ("specular_ior_level", serde_json::json!(-0.1)),
        ("transmission_weight", serde_json::json!(1.1)),
    ] {
        let mut wire = json.clone();
        wire[key] = invalid;
        assert!(
            serde_json::from_value::<OpenPbrParams>(wire).is_err(),
            "{key}"
        );
    }

    for bad in [
        OpenPbrParams {
            base_color: [-0.1, 0.0, 1.0],
            ..valid.clone()
        },
        OpenPbrParams {
            base_metalness: 2.0,
            ..valid.clone()
        },
        OpenPbrParams {
            specular_roughness: -0.2,
            ..valid.clone()
        },
        OpenPbrParams {
            specular_ior: 0.0,
            ..valid
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
        assert!(serde_json::to_value(&bad).is_err(), "{bad:?}");
        assert!(OpenPbrBsdf::try_from(bad.clone()).is_err(), "{bad:?}");
    }
}
#[test]
fn anisotropic_white_furnace() {
    use physalis_bsdf::diagnostics::white_furnace_at_azimuth;

    let angles = [0.0, 0.65, 1.3, 1.55, 1.7, 2.3, PI];
    let mut max_excess = 0.0_f32;
    for roughness in [0.12, 0.45, 0.85, 1.0] {
        for anisotropy in [0.35, 0.85, 1.0] {
            for params in [
                metallic(roughness),
                glass(roughness),
                OpenPbrParams {
                    base_color: [1.0; 3],
                    base_diffuse_roughness: 0.5,
                    specular_roughness: roughness,
                    ..OpenPbrParams::default()
                },
                OpenPbrParams {
                    base_color: [1.0; 3],
                    base_metalness: 0.4,
                    transmission_weight: 0.45,
                    specular_roughness: roughness,
                    ..OpenPbrParams::default()
                },
            ] {
                let bsdf = material(OpenPbrParams {
                    specular_roughness_anisotropy: anisotropy,
                    ..params.clone()
                });
                for azimuth in [0.0, 0.71, PI / 2.0] {
                    let report =
                        white_furnace_at_azimuth(&bsdf, &angles, azimuth, 65_536, SEED).unwrap();
                    max_excess = max_excess.max(report.max_excess);
                    assert!(
                        report.conserves_energy(0.01),
                        "roughness {roughness}, anisotropy {anisotropy}, metalness {}, transmission {}, azimuth {azimuth}: {:?}",
                        params.base_metalness,
                        params.transmission_weight,
                        albedos(&report)
                    );
                }
            }
        }
    }
    println!("Anisotropic white furnace maximum excess: {max_excess:.7}");
}

#[test]
fn anisotropic_pdf_and_reciprocity() {
    let mut worst_pdf_error = 0.0_f64;
    for params in [
        metallic(0.85),
        glass(0.85),
        OpenPbrParams {
            base_diffuse_roughness: 0.7,
            specular_roughness: 0.85,
            ..OpenPbrParams::default()
        },
    ] {
        for anisotropy in [0.45, 0.88] {
            let bsdf = material(OpenPbrParams {
                specular_roughness_anisotropy: anisotropy,
                ..params.clone()
            });
            for wo in [
                Vec3::Z,
                Vec3::new(0.77, 0.52, 0.36).normalize(),
                Vec3::new(-0.55, 0.16, -0.815).normalize(),
            ] {
                let count = 65_536;
                let mut integral = 0.0;
                for i in 0..count {
                    let mut sampler = SobolSampler::new([12, 67], i, SEED);
                    let [u, v] = sampler.next_2d();
                    let z = 2.0 * u - 1.0;
                    let (sin, cos) = (TAU * v).sin_cos();
                    let r = (1.0 - z * z).sqrt();
                    let wi = Vec3::new(r * cos, r * sin, z);
                    let pdf = bsdf.pdf(wo, wi);
                    let forward = bsdf.eval_with_mode(wo, wi, TransportMode::Radiance);
                    let reverse = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
                    assert!(forward.is_finite());
                    assert!(
                        forward == Rgb::ZERO || pdf > 0.0,
                        "{wo:?} {wi:?} {forward:?}"
                    );
                    close(forward, reverse, 2e-4);
                    integral += f64::from(pdf);
                }
                let integral = integral * (4.0 * std::f64::consts::PI / f64::from(count));
                worst_pdf_error = worst_pdf_error.max((integral - 1.0).abs());
                assert!(
                    (integral - 1.0).abs() < 0.012,
                    "{integral}, {wo:?}, {params:?}"
                );
            }
        }
    }
    println!("Anisotropic PDF largest integration error: {worst_pdf_error:.7}");
}

#[test]
fn sharp_anisotropic_samples_have_finite_positive_density() {
    for params in [
        glass(1.0),
        metallic(0.12),
        OpenPbrParams {
            transmission_color: [f32::from_bits(32); 3],
            specular_color: [f32::from_bits(32); 3],
            ..glass(0.85)
        },
    ] {
        let bsdf = material(OpenPbrParams {
            specular_roughness_anisotropy: 1.0,
            ..params
        });
        for wo in [
            Vec3::new(0.7520408, 0.64640063, -0.12884454),
            Vec3::new(0.82, 0.57, 0.025).normalize(),
        ] {
            for i in 0..8192 {
                let mut sampler = SobolSampler::new([0, 19], i, SEED);
                let draw = bsdf
                    .sample(wo, sampler.next_1d(), sampler.next_2d())
                    .unwrap();
                assert!(draw.value.is_finite());
                assert!(draw.pdf.is_finite() && draw.pdf > 0.0);
                assert_eq!(draw.pdf, bsdf.pdf(wo, draw.wi));
            }
        }
    }
}

#[test]
fn anisotropic_cross_sections_follow_tangent_and_bitangent() {
    use physalis_bsdf::diagnostics::adaptive_lobe_cross_section_at_azimuth;

    let bsdf = material(OpenPbrParams {
        specular_roughness_anisotropy: 0.9,
        ..metallic(0.5)
    });
    let tangent = adaptive_lobe_cross_section_at_azimuth(&bsdf, 0.6, 0.0, 65).unwrap();
    let bitangent = adaptive_lobe_cross_section_at_azimuth(&bsdf, 0.6, PI / 2.0, 65).unwrap();
    assert!(tangent.incident.y.abs() < 1e-6 && bitangent.incident.x.abs() < 1e-6);
    assert_ne!(tangent.samples[40].value, bitangent.samples[40].value);
    for slice in [tangent, bitangent] {
        for sample in slice.samples {
            assert!(sample.outgoing.dot(slice.incident.cross(Vec3::Z)).abs() < 1e-6);
            assert!(sample.value.is_finite());
        }
    }
}

#[test]
fn zero_anisotropy_and_legacy_default_have_identical_scattering() {
    let legacy = serde_json::from_str(
        r#"{"specular_ior_level":0.5,"base_metalness":0.4,"transmission_weight":0.5}"#,
    )
    .unwrap();
    let migrated = material(legacy);
    let explicit = material(OpenPbrParams {
        specular_roughness_anisotropy: 0.0,
        base_metalness: 0.4,
        transmission_weight: 0.5,
        ..OpenPbrParams::default()
    });
    for i in 0..256 {
        let mut sampler = SobolSampler::new([7, 31], i, SEED);
        let wo = angle(0.65);
        let u = sampler.next_1d();
        let uv = sampler.next_2d();
        let a = migrated.sample(wo, u, uv).unwrap();
        let b = explicit.sample(wo, u, uv).unwrap();
        assert_eq!(a.wi, b.wi);
        assert_eq!(a.value, b.value);
        assert_eq!(a.pdf.to_bits(), b.pdf.to_bits());
        assert_eq!(migrated.eval(wo, a.wi), explicit.eval(wo, a.wi));
    }
}

#[test]
fn extreme_anisotropy_off_axis_grazing_furnace() {
    use physalis_bsdf::diagnostics::white_furnace_at_azimuth;
    use std::f32::consts::FRAC_PI_2;

    for roughness in [1.0, 0.5] {
        for params in [metallic(roughness), glass(roughness)] {
            let bsdf = material(OpenPbrParams {
                specular_roughness_anisotropy: 1.0,
                ..params.clone()
            });
            let grazing = 1e-4_f32.acos();
            for offset in [0.02, 0.00037, 0.24] {
                let report = white_furnace_at_azimuth(
                    &bsdf,
                    &[grazing, PI - grazing],
                    FRAC_PI_2 - offset,
                    262_144,
                    SEED,
                )
                .unwrap();
                println!(
                    "Grazing roughness {roughness}, metalness {}, offset {offset}: {:?}",
                    params.base_metalness,
                    albedos(&report)
                );
                assert!(report.conserves_energy(0.01), "{report:?}");
            }
        }
    }
}

#[test]
fn anisotropic_opaque_diffuse_returns_screened_energy() {
    use physalis_bsdf::diagnostics::white_furnace_at_azimuth;

    for roughness in [0.0, 0.3] {
        for diffuse_roughness in [0.0, 0.65] {
            let mut reference = None;
            for anisotropy in [0.0, 1e-8, 0.8] {
                let bsdf = material(OpenPbrParams {
                    base_color: [1.0; 3],
                    base_diffuse_roughness: diffuse_roughness,
                    specular_roughness: roughness,
                    specular_roughness_anisotropy: anisotropy,
                    ..OpenPbrParams::default()
                });
                let report = white_furnace(&bsdf, &[0.0, PI], 131_072, SEED).unwrap();
                println!(
                    "Opaque roughness {roughness}, diffuse roughness {diffuse_roughness}, anisotropy {anisotropy}: {:?}",
                    albedos(&report)
                );
                assert_lossless(&report, 0.01);
                let values = [
                    bsdf.eval(Vec3::Z, Vec3::Z),
                    bsdf.eval(Vec3::NEG_Z, Vec3::NEG_Z),
                ];
                if let Some(baseline) = reference {
                    if roughness == 0.0 || anisotropy <= 1e-8 {
                        assert!(!bsdf.is_anisotropic());
                        assert_eq!(values, baseline);
                    }
                } else {
                    reference = Some(values);
                }
                if bsdf.is_anisotropic() {
                    let report = white_furnace_at_azimuth(
                        &bsdf,
                        &[0.65, 1.3, PI - 1.1, PI - 0.5],
                        0.79,
                        131_072,
                        SEED,
                    )
                    .unwrap();
                    assert_lossless(&report, 0.01);
                    let wo = Vec3::new(0.7, 0.2, 0.6).normalize();
                    let wi = Vec3::new(0.1, 0.6, 0.8).normalize();
                    assert_eq!(bsdf.eval(wo, wi), bsdf.eval(wi, wo));
                }
            }
        }
    }
}

#[test]
fn subnormal_tints_preserve_continuous_support_and_sampling_density() {
    let tint = f32::from_bits(32);
    for anisotropy in [0.0, 1.0] {
        for multiscatter in [false, true] {
            let bsdf = OpenPbrBsdf::new_with_options(
                &OpenPbrParams {
                    specular_color: [tint; 3],
                    transmission_color: [tint; 3],
                    specular_roughness_anisotropy: anisotropy,
                    ..glass(0.85)
                },
                physalis_bsdf::BsdfOptions { multiscatter },
            )
            .unwrap();
            for mode in [TransportMode::Radiance, TransportMode::Importance] {
                let transmission = if multiscatter {
                    Vec3::new(0.0, 0.8, -0.6)
                } else {
                    Vec3::new(0.0, 0.6, -0.8)
                };
                for wi in [Vec3::new(0.0, 0.8, 0.6), transmission] {
                    assert!(bsdf.eval_with_mode(Vec3::Z, wi, mode) != Rgb::ZERO);
                    assert!(bsdf.pdf(Vec3::Z, wi) > 0.0);
                }
                for wo in [Vec3::Z, Vec3::NEG_Z] {
                    let count = 262_144;
                    let mut integral = 0.0;
                    for i in 0..count {
                        let mut sampler = SobolSampler::new([15, 0], i, SEED);
                        let [u, v] = sampler.next_2d();
                        // Mix a uniform ordinate and a Cauchy warp around the
                        // narrow tangent-plane band. Solid angle is dy d(phi).
                        let width: f32 = 1e-4;
                        let limit = width.recip().atan();
                        let y = if sampler.next_1d() < 0.5 {
                            2.0 * u - 1.0
                        } else {
                            width * ((2.0 * u - 1.0) * limit).tan()
                        };
                        let r = (1.0 - y * y).sqrt();
                        let (sin, cos) = (TAU * v).sin_cos();
                        let wi = Vec3::new(r * cos, y, r * sin);
                        let ordinate_density =
                            0.25 + 0.5 * width / (2.0 * limit * (width * width + y * y));
                        let pdf = bsdf.pdf(wo, wi);
                        let value = bsdf.eval_with_mode(wo, wi, mode);
                        assert!(
                            value.is_finite() && value.to_array().into_iter().all(|v| v >= 0.0)
                        );
                        assert!(pdf.is_finite() && pdf >= 0.0);
                        assert!(value == Rgb::ZERO || pdf > 0.0);
                        if i < 8192 {
                            let sample = bsdf
                                .sample_with_mode(wo, sampler.next_1d(), sampler.next_2d(), mode)
                                .unwrap();
                            assert_eq!(sample.pdf, bsdf.pdf(wo, sample.wi));
                            assert_eq!(sample.value, bsdf.eval_with_mode(wo, sample.wi, mode));
                        }
                        integral += f64::from(pdf / ordinate_density);
                    }
                    integral *= std::f64::consts::TAU / f64::from(count);
                    println!(
                        "Subnormal anisotropy {anisotropy}, multiscatter {multiscatter}, {mode:?}, {wo:?}: PDF integral {integral:.7}"
                    );
                    assert!((integral - 1.0).abs() < 0.02, "{integral}, {wo:?}");
                }
            }
        }
    }
}

#[test]
fn rough_index_matched_delta_events_match_sampling() {
    use physalis_bsdf::diagnostics::delta_events;

    for (weight, ior) in [(0.0, 1.5), (1.0, 1.0)] {
        let bsdf = material(OpenPbrParams {
            base_metalness: 0.3,
            specular_weight: weight,
            specular_ior: ior,
            specular_roughness_anisotropy: 0.5,
            ..glass(0.3)
        });
        for theta in [0.0, 0.45, PI - 0.45, PI] {
            let wo = angle(theta);
            let sample = bsdf.sample(wo, 0.9, [0.5; 2]).unwrap();
            assert!(sample.is_delta);
            assert!(sample.wi.abs_diff_eq(-wo, 1e-6));
            let events = delta_events(&bsdf, theta);
            assert_eq!(events.len(), 1);
            assert!(events[0].direction.abs_diff_eq(sample.wi, 1e-6));
            assert_eq!(events[0].weight, sample.value);
            assert_eq!(events[0].lobe, sample.lobe);
            assert_eq!(bsdf.pdf(wo, sample.wi), 0.0);
            if weight != 0.0 {
                assert!(!bsdf.sample(wo, 0.1, [0.5; 2]).unwrap().is_delta);
            }
        }
    }
}

mod serde_api {
    use super::OpenPbrParams;
    use serde::{Deserialize, Serialize};
    #[test]
    fn public_deserializers_validate_and_migrate_the_flat_wire_format() {
        for (json, expected) in [
            (r#"{"specular_ior_level":0.25}"#, 0.5),
            (r#"{"specular_weight":2,"specular_ior_level":0.5}"#, 2.0),
            (r#"{"specular_weight":2,"specular_ior_level":0.75}"#, 3.0),
            (r#"{"future":{"n":1e400}}"#, 1.0),
        ] {
            let generic: OpenPbrParams = serde_json::from_str(json).unwrap();
            let direct =
                OpenPbrParams::deserialize(&mut serde_json::Deserializer::from_str(json)).unwrap();
            let qualified = <OpenPbrParams as Deserialize>::deserialize(
                &mut serde_json::Deserializer::from_str(json),
            )
            .unwrap();
            assert_eq!(direct, generic);
            assert_eq!(direct, qualified);
            assert_eq!(direct.specular_weight, expected);
        }

        for json in [
            r#"{"specular_ior_level":-1}"#,
            r#"{"specular_ior_level":1.5}"#,
            r#"{"specular_ior_level":"NaN"}"#,
            r#"{"specular_ior_level":null}"#,
            r#"{"specular_ior_level":NaN}"#,
            r#"{"specular_ior_level":1e400}"#,
            r#"{"specular_weight":3.4028234e38,"specular_ior_level":1}"#,
            r#"{"specular_weight":-1}"#,
        ] {
            assert!(
                serde_json::from_str::<OpenPbrParams>(json).is_err(),
                "{json}"
            );
            assert!(
                OpenPbrParams::deserialize(&mut serde_json::Deserializer::from_str(json)).is_err(),
                "{json}"
            );
        }

        use serde::de::value::{Error, MapDeserializer};
        let map = [("specular_ior_level", f32::NAN)].into_iter();
        assert!(OpenPbrParams::deserialize(MapDeserializer::<_, Error>::new(map)).is_err());
    }

    #[test]
    fn public_serializers_validate_materials_and_write_only_current_fields() {
        let good = OpenPbrParams::default();
        let mut json = Vec::new();
        OpenPbrParams::serialize(&good, &mut serde_json::Serializer::new(&mut json)).unwrap();
        assert_eq!(json, serde_json::to_vec(&good).unwrap());
        assert_eq!(good, serde_json::from_slice(&json).unwrap());
        assert!(
            !std::str::from_utf8(&json)
                .unwrap()
                .contains("specular_ior_level")
        );

        let bad = OpenPbrParams {
            specular_weight: -1.0,
            ..good
        };
        assert!(serde_json::to_vec(&bad).is_err());
        assert!(
            OpenPbrParams::serialize(&bad, &mut serde_json::Serializer::new(&mut Vec::new()))
                .is_err()
        );
    }
}

#[test]
fn sharp_mixed_material_preserves_energy_after_quadrature_reduction() {
    let mut baseline = None;
    for anisotropy in [0.0, 1e-8, 1.0] {
        let bsdf = material(OpenPbrParams {
            base_color: [1.0; 3],
            ..params(0.01, anisotropy, 0.5)
        });
        let report = white_furnace(&bsdf, &[0.0, 1.3, PI - 1.3, PI], 262_144, SEED).unwrap();
        println!(
            "Sharp mixed anisotropy {anisotropy}: {:?}",
            albedos(&report)
        );
        assert_lossless(&report, 0.01);
        let samples = (0..128)
            .map(|i| {
                let mut sampler = SobolSampler::new([2, 0], i, SEED);
                let wo = if i % 2 == 0 { Vec3::Z } else { Vec3::NEG_Z };
                let sample = bsdf
                    .sample(wo, sampler.next_1d(), sampler.next_2d())
                    .unwrap();
                close(bsdf.eval(wo, sample.wi), bsdf.eval(sample.wi, wo), 2e-4);
                sample
            })
            .collect::<Vec<_>>();
        if anisotropy == 0.0 {
            baseline = Some(samples);
        } else if anisotropy < 1e-4 {
            assert_eq!(baseline.as_ref(), Some(&samples));
        }
    }
}

#[test]
#[ignore = "run alone in release mode to measure the material compilation budget"]
fn material_compilation_budget() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let cases = [
        ("default", OpenPbrParams::default()),
        ("sharp isotropic mixed", params(0.01, 0.0, 0.5)),
        ("sharp anisotropic mixed", params(0.01, 1.0, 0.5)),
        ("anisotropic metal", params(0.6, 0.8, 1.0)),
        ("anisotropic opaque dielectric", params(0.6, 0.8, 0.0)),
        (
            "anisotropic transmitting dielectric",
            OpenPbrParams {
                transmission_weight: 1.0,
                ..params(0.6, 0.8, 0.0)
            },
        ),
    ];
    let extremes = [
        ("isotropic mixed at r=0.015", params(0.015, 0.0, 0.5)),
        ("isotropic mixed at r=0.01501", params(0.01501, 0.0, 0.5)),
        ("extreme mixed at r=0.3", params(0.3, 1.0, 0.5)),
        ("extreme mixed at r=0.5", params(0.5, 1.0, 0.5)),
        ("extreme mixed at r=1", params(1.0, 1.0, 0.5)),
        ("extreme dielectric at r=1", params(1.0, 1.0, 0.0)),
        ("near-extreme mixed at r=0.5", params(0.5, 0.99, 0.5)),
        (
            "near-matched extreme mixed",
            near_matched(1.0 + 7.0 * f32::EPSILON, 0.5, 0.0),
        ),
        (
            "near-matched extreme mixed at 1.000001",
            near_matched(1.000001, 0.5, 0.0),
        ),
        (
            "near-matched extreme dielectric",
            near_matched(1.0 + 7.0 * f32::EPSILON, 0.0, 0.0),
        ),
        (
            "near-matched extreme mixed rough diffuse",
            near_matched(1.0 + 7.0 * f32::EPSILON, 0.5, 1.0),
        ),
    ];
    let cliff = [
        (0.997, 1.01),
        (0.996, 1.01),
        (0.995, 1.1),
        (0.995, 1.5),
        (0.99, 1.25),
    ]
    .into_iter()
    .flat_map(|(anisotropy, ior)| {
        [0.0, 0.5].map(|metalness| {
            (
                format!("Width transition a={anisotropy} n={ior} m={metalness}"),
                OpenPbrParams {
                    specular_ior: ior,
                    ..params(1.0, anisotropy, metalness)
                },
            )
        })
    });
    let mut slow = Vec::new();
    for (name, params) in cases
        .into_iter()
        .chain(extremes)
        .map(|(name, params)| (name.to_owned(), params))
        .chain(cliff)
        .chain(
            [2.0, 2.0_f32.next_up(), 2.01, 2.1, 2.25, 2.5, 3.0, 3.5, 4.0]
                .into_iter()
                .flat_map(|ior| {
                    [0.0, 0.5].map(|metalness| {
                        (
                            format!("Wide critical cone n={ior} m={metalness}"),
                            OpenPbrParams {
                                specular_ior: ior,
                                ..params(1.0, 1.0, metalness)
                            },
                        )
                    })
                }),
        )
        .chain([0.8, 0.9, 0.95, 0.98, 1.0].into_iter().flat_map(|r| {
            let transition = 4.0_f32.next_up();
            [
                transition,
                transition.recip(),
                4.01,
                4.1,
                4.25,
                1.9_f32.recip(),
            ]
            .into_iter()
            .flat_map(move |ior| {
                [0.0, 0.5].map(|metalness| {
                    (
                        format!("IOR transition r={r} n={ior} m={metalness}"),
                        OpenPbrParams {
                            specular_ior: ior,
                            ..params(r, 1.0, metalness)
                        },
                    )
                })
            })
        }))
        .chain([25.0, 40.0].map(|ior| {
            (
                format!("Sharp high IOR n={ior}"),
                OpenPbrParams {
                    specular_ior: ior,
                    ..params(0.085, 1.0, 0.5)
                },
            )
        }))
        .chain([7.8023567, 10.0, 15.0].map(|ior| {
            (
                format!("High IOR n={ior}"),
                OpenPbrParams {
                    specular_ior: ior,
                    ..params(1.0, 1.0, 0.5)
                },
            )
        }))
    {
        black_box(OpenPbrBsdf::new(&params).unwrap());
        let mut durations: Vec<_> = (0..21)
            .map(|_| {
                let start = Instant::now();
                black_box(OpenPbrBsdf::new(black_box(&params)).unwrap());
                start.elapsed()
            })
            .collect();
        durations.sort_unstable();
        let median = durations[durations.len() / 2];
        println!(
            "{name}: min {:?}, median {median:?}, max {:?}",
            durations[0], durations[20]
        );
        if median >= Duration::from_millis(30) {
            slow.push((name, median));
        }
    }
    assert!(slow.is_empty(), "{slow:?}");
}

#[test]
#[ignore = "run alone in release mode to measure the compilation grid"]
fn material_compilation_grid() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let mut slow = Vec::new();
    let mut worst = Duration::ZERO;
    for r in [0.015, 0.05, 0.2, 0.5, 1.0] {
        for a in [0.5, 0.8, 0.95, 0.98, 0.99, 0.995, 0.997, 0.999, 1.0] {
            for n in [
                1.0 + 7.0 * f32::EPSILON,
                1.000001,
                1.01,
                1.1,
                1.25,
                1.5,
                2.0,
            ] {
                let material = OpenPbrParams {
                    specular_ior: n,
                    ..params(r, a, 0.5)
                };
                black_box(OpenPbrBsdf::new(&material).unwrap());
                let mut times: [Duration; 7] = std::array::from_fn(|_| {
                    let start = Instant::now();
                    black_box(OpenPbrBsdf::new(black_box(&material)).unwrap());
                    start.elapsed()
                });
                times.sort_unstable();
                let median = times[times.len() / 2];
                println!("r={r} a={a} n={n}: median {median:?}");
                if median >= Duration::from_millis(30) {
                    slow.push((r, a, n, median));
                }
                worst = worst.max(median);
            }
        }
    }
    println!("315 combinations, worst median {worst:?}");
    assert!(slow.is_empty(), "{slow:?}");
}

fn near_matched(ior: f32, metalness: f32, diffuse_roughness: f32) -> OpenPbrParams {
    OpenPbrParams {
        specular_ior: ior,
        base_diffuse_roughness: diffuse_roughness,
        ..params(1.0, 1.0, metalness)
    }
}

fn params(roughness: f32, anisotropy: f32, metalness: f32) -> OpenPbrParams {
    OpenPbrParams {
        specular_roughness: roughness,
        specular_roughness_anisotropy: anisotropy,
        base_metalness: metalness,
        ..OpenPbrParams::default()
    }
}

#[test]
fn off_grid_dielectric_furnace_regressions() {
    use physalis_bsdf::diagnostics::white_furnace_at_azimuth;

    let cases = [
        (0.15, 1.0, 1.001, 0.0, 0.045322_f32, 1.528778),
        (0.6, 1.0, 1.5, 0.0, 0.74535453, 1.4994856),
        (1.0, 0.999, 1.01, 1.0, 0.07196373, 1.4292198),
        (1.0, 1.0, 1.5, 1.0, 0.46568668, 0.5446735),
        (1.0, 1.0, 1.001, 1.0, 0.044657994, 1.5260768),
        (0.6, 0.979, 1.5, 0.0, 0.69536006, 1.1934332),
        (
            0.35,
            0.99,
            1.001,
            0.0,
            0.041048687,
            std::f32::consts::FRAC_PI_2,
        ),
        (0.6, 0.999, 1.01, 0.0, 0.10866882, 1.4812831),
        (0.6, 1.0, 1.5, 0.0, 0.6200404, 1.0154586),
        (0.25, 1.0, 1.5, 0.0, 0.7380156, 1.415534),
        (1.0, 0.8, 1.5, 1.0, 0.7093288, 0.61740005),
        (0.6, 0.979, 1.5, 1.0, 0.51655996, 0.82307696),
        (0.6, 0.979, 1.5_f32.recip(), 0.0, 0.69536006, 1.1934332),
        (1.0, 0.8, 1.5_f32.recip(), 1.0, 0.7093288, 0.61740005),
        // Near-matched grazing and critical transitions found by the Sobol screen.
        (0.15, 1.0, 1.001, 0.0, 0.04477, std::f32::consts::FRAC_PI_2),
        (
            1.0,
            1.0,
            1.0 + 7.0 * f32::EPSILON,
            0.0,
            0.0005386772,
            1.5695488,
        ),
        (1.0, 1.0, 1.0 + 7.0 * f32::EPSILON, 1.0, 0.000001, 1.3940187),
    ];
    use std::f32::consts::FRAC_PI_2 as QUADRANT;
    let critical: [(f32, f32, f32, f32, f32, f32); 11] = [
        (0.2, 1.0, 1.000004, 0.0, 0.002834365, QUADRANT),
        (0.4, 0.99, 1.01, 0.0, 0.13656981, 1.567864),
        (0.05, 1.0, 1.000005, 1.0, 0.001638064, 1.4747994),
        (0.1, 1.0, 1.000001, 1.0, 0.0007179065, 1.5609924),
        (
            0.10439435,
            0.99099857,
            1.000023,
            0.0,
            0.006891106,
            1.5656712,
        ),
        (
            0.20465475,
            1.0,
            1.0000037,
            0.0,
            0.0027113673,
            QUADRANT.next_down(),
        ),
        (0.17498696, 0.9866618, 1.0008858, 0.0, 0.04200705, QUADRANT),
        (0.4565158, 0.9914187, 1.0077807, 0.0, 0.12126598, QUADRANT),
        (
            0.051039204,
            0.9915392,
            1.0000056,
            1.0,
            0.0006785325,
            1.4386824,
        ),
        (
            0.09291464,
            0.68637973,
            1.0002204,
            1.0,
            0.004874513,
            1.5539298,
        ),
        (
            0.027131647,
            0.9999419,
            1.0000066,
            1.0,
            0.00021144748,
            1.1831087,
        ),
    ];
    let cases =
        cases
            .into_iter()
            .chain(critical.into_iter().flat_map(|(r, a, n, t, mu, phi)| {
                [(r, a, n, t, mu, phi), (r, a, n.recip(), t, mu, phi)]
            }));
    let mut excessive = Vec::new();
    for (r, a, ior, transmission_weight, mu, phi) in cases {
        let bsdf = material(OpenPbrParams {
            base_color: [1.0; 3],
            specular_ior: ior,
            transmission_weight,
            ..params(r, a, 0.0)
        });
        let report =
            white_furnace_at_azimuth(&bsdf, &[(-mu).acos(), mu.acos()], phi, 524_288, SEED)
                .unwrap();
        println!(
            "Direction pair r={r} a={a} ior={ior} t={transmission_weight} mu={mu} phi={phi}: {:?}",
            albedos(&report)
        );
        if !report.conserves_energy(0.01) {
            excessive.push((r, a, ior, transmission_weight, report.max_excess));
        }
    }
    assert!(excessive.is_empty(), "{excessive:?}");
}

#[test]
fn reflected_horizon_and_high_ior_furnace_regressions() {
    use physalis_bsdf::diagnostics::white_furnace_at_azimuth;
    use std::f32::consts::FRAC_PI_2 as QUADRANT;

    let cases: [(f32, f32, f32, f32, f32, f32, f32); 11] = [
        (0.065, 0.4, 1.5, 1.0, 0.0, 0.008238692, QUADRANT),
        (0.065, 0.4, 0.6666667, 1.0, 0.0, -0.008238692, QUADRANT),
        (0.065, 0.4, 1.5, 1.0, 0.0, 0.00825, 1.5697963),
        (0.03, 0.2, 1.5, 1.0, 0.0, 0.0020672777, QUADRANT),
        (0.065, 0.4, 1.7, 1.0, 0.0, 0.008238692, QUADRANT),
        (0.6, 0.2, 15.0, 1.0, 0.0, 0.98593265, 1.4107964),
        (0.6, 0.2, 15.0, 0.0, 0.0, 0.98593265, 1.4107964),
        (0.6, 0.2, 15.0, 0.0, 1.0, 0.98593265, 1.4107964),
        (
            0.7290896, 0.9999944, 7.8023567, 0.0, 0.0, -0.9594289, 0.47192487,
        ),
        (
            0.7290896, 0.9999944, 7.8023567, 0.0, 0.0, -0.9401902, 0.38577804,
        ),
        (0.4, 0.999, 10.0, 0.0, 0.0, -0.97894067, 0.5119947),
    ];
    let narrow_alpha = 0.065_f32.powi(2) * 0.6 * (2.0_f32 / (1.0 + 0.6 * 0.6)).sqrt();
    let narrow_axis = [2.0, 2.5, 3.0, 3.5, 4.0]
        .into_iter()
        .flat_map(|relative_mu| {
            [QUADRANT, QUADRANT - 0.003]
                .into_iter()
                .flat_map(move |phi| {
                    [0.0, 1.0].map(|metal| {
                        (
                            0.065,
                            0.4,
                            1.5,
                            1.0 - metal,
                            metal,
                            relative_mu * narrow_alpha,
                            phi,
                        )
                    })
                })
        });
    for (r, a, n, t, metal, mu, phi) in cases.into_iter().chain(narrow_axis) {
        let optical_ior: &[_] = if metal == 0.0 { &[n, n.recip()] } else { &[n] };
        for &ior in optical_ior {
            let bsdf = material(OpenPbrParams {
                base_color: [1.0; 3],
                specular_ior: ior,
                transmission_weight: t,
                ..params(r, a, metal)
            });
            let report =
                white_furnace_at_azimuth(&bsdf, &[mu.acos(), (-mu).acos()], phi, 1_048_576, SEED)
                    .unwrap();
            println!(
                "Horizon and critical cone r={r} a={a} ior={ior} t={t} m={metal} mu={mu} phi={phi}: {:?}",
                albedos(&report)
            );
            assert!(report.conserves_energy(0.01), "{report:?}");
        }
    }
}

#[test]
fn narrow_critical_cone_furnace_regressions() {
    use physalis_bsdf::diagnostics::white_furnace_at_azimuth;

    let cases: [(f32, f32, f32, f32, f32); 13] = [
        (0.17, 0.985, 38.0, -0.99936545, 0.8485281),
        (0.17, 0.985, 40.0, -0.9994351, 0.8571054),
        (0.2, 0.99, 36.0, -0.99920017, 0.7891637),
        (0.16, 0.985, 38.0, -0.99927723, 0.7860735),
        (0.17, 0.99, 40.0, -0.9995192, 0.957683),
        (0.5, 0.9999, 1.9, -0.8157258, 1.1432788),
        (0.085, 0.995, 15.0, -0.9977485, 1.4615525),
        (0.085, 0.9999944, 25.0, -0.9991728, 1.389654),
        (0.085, 0.9999944, 40.0, -0.9996631, 1.2987473),
        (0.1, 1.0, 12.0, -0.9964871, 1.4725996),
        (0.085, 1.0, 15.0, -0.99774754, 1.4610924),
        (0.085, 1.0, 25.0, -0.99917305, 1.3928021),
        (0.085, 1.0, 40.0, -0.99966276, 1.3006685),
    ];
    for (r, a, n, mu, phi, transmission) in cases
        .into_iter()
        .map(|(r, a, n, mu, phi)| (r, a, n, mu, phi, 0.0))
        .chain([(1.0, 0.95, 2.0_f32.next_up(), -0.4958226, 0.02225611, 1.0)])
    {
        for (ior, cosine) in [(n, mu), (n.recip(), -mu)] {
            let bsdf = material(OpenPbrParams {
                base_color: [1.0; 3],
                specular_ior: ior,
                transmission_weight: transmission,
                ..params(r, a, 0.0)
            });
            let report =
                white_furnace_at_azimuth(&bsdf, &[cosine.acos()], phi, 1_048_576, SEED).unwrap();
            println!(
                "Narrow critical cone r={r} a={a} ior={ior} mu={cosine} phi={phi}: {:?}",
                albedos(&report)
            );
            assert!(report.conserves_energy(0.01), "{report:?}");
        }
    }
}

#[test]
fn off_grid_dielectric_furnace_sweep() {
    use physalis_bsdf::diagnostics::white_furnace_at_azimuth;
    use std::f32::consts::FRAC_PI_2;

    let mut maximum_excess = 0.0_f32;
    for i in 0..32 {
        let mut rng = SobolSampler::new([22, 9], i, SEED);
        let r = 0.05 + 0.95 * rng.next_1d();
        let a = match i % 4 {
            0 => 1.0,
            1 => 1.0 - 0.005 * rng.next_1d(),
            _ => 0.5 + 0.5 * rng.next_1d(),
        };
        let ior = 1.0 + 10.0_f32.powf(-3.0 * rng.next_1d());
        let transmission_weight = (i / 4 % 2) as f32;
        let bsdf = material(OpenPbrParams {
            base_color: [1.0; 3],
            specular_ior: ior,
            transmission_weight,
            ..params(r, a, 0.0)
        });
        let eta = ior.recip();
        let critical = (1.0 - eta * eta).sqrt();
        let mu = (0.2 + 0.798 * rng.next_1d()) * critical;
        let center = (eta / (1.0 - mu * mu).sqrt()).asin();
        let targeted_phi = (center + 0.15 * (rng.next_1d() - 0.5)).clamp(0.0, FRAC_PI_2);
        for (mu, phi) in [
            (mu, targeted_phi),
            (0.0001 + 0.9998 * rng.next_1d(), FRAC_PI_2 * rng.next_1d()),
        ] {
            let report =
                white_furnace_at_azimuth(&bsdf, &[mu.acos(), (-mu).acos()], phi, 131_072, SEED)
                    .unwrap();
            maximum_excess = maximum_excess.max(report.max_excess);
            assert!(
                report.conserves_energy(0.01),
                "r={r} a={a} ior={ior} t={transmission_weight} mu={mu} phi={phi}: {:?}",
                albedos(&report),
            );
        }
    }
    println!("Off-grid dielectric sweep maximum excess: {maximum_excess:.7}");
}

#[test]
fn positive_smooth_reflection_and_transmission_are_both_selectable() {
    use physalis_bsdf::diagnostics::delta_events;

    for tint in [1e-7, f32::from_bits(32)] {
        let bsdf = material(OpenPbrParams {
            specular_color: [tint; 3],
            specular_roughness_anisotropy: 1.0,
            ..glass(0.0)
        });
        for (theta, wo) in [(0.0, Vec3::Z), (PI, Vec3::NEG_Z)] {
            let events = delta_events(&bsdf, theta);
            assert_eq!(events.len(), 2);
            let [transmission, reflection] = [0.0, 1.0_f32.next_down()].map(|u| {
                bsdf.sample_with_mode(wo, 1.0_f32.next_down(), [u, 0.5], TransportMode::Importance)
                    .unwrap()
            });
            assert_eq!(transmission.lobe, LobeKind::DielectricTransmission);
            assert_eq!(reflection.lobe, LobeKind::SpecularReflection);
            for sample in [transmission, reflection] {
                let event = events
                    .iter()
                    .find(|event| event.lobe == sample.lobe)
                    .unwrap();
                assert!(sample.is_delta && sample.pdf > 0.0 && sample.value != Rgb::ZERO);
                assert_eq!(sample.value, event.weight);
                assert!(sample.wi.abs_diff_eq(event.direction, 1e-6));
            }
            assert_eq!(transmission.pdf + reflection.pdf, 1.0);
        }
    }
}

#[test]
fn dark_smooth_dielectric_events_are_selectable_with_a_diffuse_base() {
    use physalis_bsdf::diagnostics::delta_events;

    let upper = 1.0_f32.next_down();
    for tint in [1e-7, f32::from_bits(32)] {
        for transmission_weight in [0.01, 0.05, 0.1, 0.2, 0.5] {
            let bsdf = material(OpenPbrParams {
                base_weight: 1.0,
                base_color: [1.0; 3],
                specular_color: [tint; 3],
                transmission_weight,
                ..glass(0.0)
            });
            for (theta, wo) in [(0.0, Vec3::Z), (PI, Vec3::NEG_Z)] {
                let sample = |group, branch| {
                    bsdf.sample_with_mode(wo, group, [branch, 0.5], TransportMode::Importance)
                        .unwrap()
                };
                let diffuse = sample(0.0, 0.25);
                let transmitted = sample(upper, 0.0);
                let reflected = sample(upper, upper);
                assert_eq!(diffuse.lobe, LobeKind::Diffuse);
                assert_eq!(transmitted.lobe, LobeKind::DielectricTransmission);
                assert_eq!(reflected.lobe, LobeKind::SpecularReflection);
                assert_eq!(diffuse.pdf, bsdf.pdf(wo, diffuse.wi));
                let diffuse_mass = diffuse.pdf * PI / diffuse.wi.z.abs();
                assert!((diffuse_mass + transmitted.pdf + reflected.pdf - 1.0).abs() < 2e-7);

                let events = delta_events(&bsdf, theta);
                assert_eq!(events.len(), 2);
                for sample in [transmitted, reflected] {
                    let event = events
                        .iter()
                        .find(|event| event.lobe == sample.lobe)
                        .unwrap();
                    assert!(sample.is_delta && sample.pdf > 0.0 && sample.value != Rgb::ZERO);
                    assert_eq!(sample.value, event.weight);
                    assert!(sample.wi.abs_diff_eq(event.direction, 1e-6));
                }
            }
        }
    }
}

#[test]
fn coat_and_fuzz_white_furnace() {
    let substrates = [diffuse(0.7), metallic(0.0), glass(0.0)];
    let angles = [0.0, 0.973, 1.567, 1.575, 2.136, PI];
    let mut maximum = 0.0_f32;
    for (name, base) in ["diffuse", "metal", "glass"].into_iter().zip(substrates) {
        for (roughness, anisotropy, color, fuzz_weight) in [
            (0.0, 0.0, [1.0; 3], 0.0),
            (0.33, 0.0, [1.0; 3], 0.0),
            (0.61, 0.99, [1.0; 3], 0.0),
            (0.61, 0.83, [1.0, 0.25, 0.0], 0.0),
            (0.018, 1.0, [1.0; 3], 0.0),
            (0.73, 0.83, [1.0; 3], 0.8),
        ] {
            let bsdf = material(OpenPbrParams {
                coat_weight: 0.78,
                coat_roughness: roughness,
                coat_roughness_anisotropy: anisotropy,
                coat_color: color,
                fuzz_weight,
                fuzz_roughness: 0.84,
                ..base.clone()
            });
            let report = white_furnace_at_azimuth(&bsdf, &angles, 0.371, FURNACE_SAMPLES, SEED)
                .expect("valid furnace settings");
            assert!(
                report.conserves_energy(0.01),
                "{name} r={roughness} a={anisotropy} color={color:?} fuzz={fuzz_weight}: {report:?}"
            );
            maximum = maximum.max(report.max_excess);
            for sample in &report.samples {
                close(
                    sample.directional_albedo_lobes.total(),
                    sample.directional_albedo,
                    2e-6,
                );
            }
            assert!(report.samples[0].directional_albedo_lobes.coat.luminance() > 0.0);
        }
    }
    println!("Coat and stacked furnace maximum excess {maximum:.7}");

    let mut maximum = 0.0_f32;
    for roughness in [0.0, 0.01, 0.1, 0.37, 0.73, 1.0] {
        for base in [diffuse(0.0), metallic(0.22)] {
            let bsdf = material(OpenPbrParams {
                fuzz_weight: 1.0,
                fuzz_roughness: roughness,
                ..base
            });
            let report = furnace(&bsdf, &angles);
            assert!(report.conserves_energy(0.01), "r={roughness}: {report:?}");
            maximum = maximum.max(report.max_excess);
            for sample in &report.samples {
                let fuzz = sample.directional_albedo_lobes.fuzz;
                assert!(fuzz.is_finite());
                if sample.outgoing.z < 0.0 {
                    assert_eq!(fuzz, Rgb::ZERO);
                }
            }
        }
    }
    println!("Fuzz furnace maximum excess {maximum:.7}");
}

#[test]
fn broad_anisotropic_coat_conserves_energy_near_the_grazing_bitangent() {
    let angles = [1.5707934, 1.5707914, 1.5707864, 1.57045];
    for coat_ior in [1.6, 4.01, 10.0] {
        for anisotropy in [0.8, 0.9, 0.99, 1.0] {
            for fuzz_weight in [0.0, 0.3] {
                let bsdf = material(OpenPbrParams {
                    specular_weight: 0.0,
                    transmission_weight: 1.0,
                    coat_weight: 1.0,
                    coat_roughness: 1.0,
                    coat_roughness_anisotropy: anisotropy,
                    coat_ior,
                    fuzz_weight,
                    fuzz_roughness: 0.8,
                    ..OpenPbrParams::default()
                });
                for azimuth in [FRAC_PI_2.next_down(), FRAC_PI_2, 1.5697963] {
                    let report =
                        white_furnace_at_azimuth(&bsdf, &angles, azimuth, 524_288, 1451).unwrap();
                    println!(
                        "grazing coat eta={coat_ior} a={anisotropy} fuzz={fuzz_weight} phi={azimuth}: excess {}",
                        report.max_excess
                    );
                    assert!(report.max_excess <= 0.01, "{report:?}");
                }
            }
        }
    }
}

#[test]
fn sharp_anisotropic_coat_conserves_energy_across_near_matched_critical_crossings() {
    let samples = if cfg!(debug_assertions) {
        131_072
    } else {
        1_048_576
    };
    for (coat_ior, anisotropy, roughness, theta, azimuth) in [
        (0.999975, 0.8, 0.025, 1.5636734, 1.5675956),
        (0.99997, 0.8, 0.025, 1.5629973, 1.5675956),
        (0.99995, 0.8, 0.03, 1.5607455, 1.5675956),
        (0.999975, 0.2, 0.014, 1.5636735, 1.5675956),
        (0.99997, 0.2, 0.014, 1.5629973, 1.5675956),
        (0.99995, 0.2, 0.014, 1.5607455, 1.5675956),
        (0.9999, 0.2, 0.02, 1.5565398, 1.5637964),
        (0.99985, 0.2, 0.022, 1.5533373, 1.5617964),
        (0.9995, 0.2, 0.03, 1.5387738, 1.5367963),
        (0.999, 0.2, 0.035, 1.5255299, 1.5257964),
        (0.996, 0.2, 0.05, 1.4808801, 1.5427964),
        (0.99, 0.2, 0.06, 1.4282931, 1.5107964),
        (0.98, 0.2, 0.07, 1.369578, 1.5107964),
    ] {
        for fuzz_weight in [0.0, 0.3] {
            let bsdf = material(OpenPbrParams {
                specular_weight: 0.0,
                transmission_weight: 1.0,
                coat_weight: 1.0,
                coat_roughness: roughness,
                coat_roughness_anisotropy: anisotropy,
                coat_ior,
                fuzz_weight,
                fuzz_roughness: 0.8,
                ..OpenPbrParams::default()
            });
            for seed in [1451, 32041] {
                let report =
                    white_furnace_at_azimuth(&bsdf, &[theta], azimuth, samples, seed).unwrap();
                println!(
                    "near-matched coat eta={coat_ior} a={anisotropy} fuzz={fuzz_weight} seed={seed}: excess {}",
                    report.max_excess
                );
                assert!(report.max_excess <= 0.01, "{report:?}");
            }
        }
    }
}

#[test]
fn coat_darkening_is_monotonic_and_reflection_is_reciprocal() {
    let wo = Vec3::new(0.3, -0.4, 0.5).normalize();
    let wi = Vec3::new(-0.2, 0.6, 0.075).normalize();
    for (base, kind) in [
        (diffuse(0.8), LobeKind::Diffuse),
        (metallic(0.2), LobeKind::Metallic),
    ] {
        let mut previous = f32::INFINITY;
        for coat_darkening in [0.0, 0.5, 1.0] {
            let bsdf = material(OpenPbrParams {
                base_color: [0.25, 0.5, 0.75],
                coat_weight: 0.65,
                coat_darkening,
                coat_roughness: 0.48,
                coat_roughness_anisotropy: 0.91,
                coat_color: [0.3, 0.7, 0.9],
                ..base.clone()
            });
            for (wo, wi) in [(wo, wi), (-wo, -wi)] {
                close(bsdf.eval(wo, wi), bsdf.eval(wi, wo), 3e-6);
            }
            let value = bsdf.eval_lobes(wo, wi).lobes.unwrap().get(kind).luminance();
            assert!(value > 0.0 && value < previous);
            previous = value;
        }
    }
}

#[test]
fn coat_transmission_uses_covered_path_and_exterior_leg() {
    let weight = 0.6;
    let params = OpenPbrParams {
        coat_ior: 1.5,
        coat_weight: weight,
        coat_color: [0.0, 0.25, 1.0],
        coat_darkening: 0.0,
        ..glass(0.0)
    };
    let coated = material(params.clone());
    let base = material(glass(0.0));
    let entering = |bsdf: &OpenPbrBsdf| {
        bsdf.sample_with_mode(Vec3::Z, 0.0, [0.0; 2], TransportMode::Importance)
            .unwrap()
    };
    let exiting = coated
        .sample_with_mode(-Vec3::Z, 0.0, [0.0; 2], TransportMode::Importance)
        .unwrap();
    let bare = entering(&base);
    let coated_entry = entering(&coated);
    let expected = Rgb::ONE * (1.0 - weight) + Rgb::new(0.0, 0.5, 1.0) * (weight * 0.96);
    close(coated_entry.value, bare.value * expected, 1e-6);
    close(exiting.value, bare.value * expected, 1e-6);
    assert_eq!(coated_entry.eta, bare.eta);

    let thin = material(OpenPbrParams {
        geometry_thin_walled: true,
        ..params.clone()
    });
    let f = 0.04_f32;
    let rs = 2.0_f32 / 26.0;
    let ts = 24.0_f32 / 26.0;
    let coat_color = [0.0_f32, 0.25, 1.0];
    let expected = Rgb::from_array(std::array::from_fn(|ch| {
        let a2 = coat_color[ch];
        let c = f * a2;
        let t2 = a2 * (1.0 - f) * (1.0 - f);
        let ep = rs + ts;
        let em = rs - ts;
        let t_cov = 0.5 * t2 * (ep / (1.0 - c * ep) - em / (1.0 - c * em));
        (1.0 - weight) * ts + weight * t_cov
    }));
    let thin_events = delta_events(&thin, 0.0);
    let thin_transmission = thin_events
        .iter()
        .find(|event| event.lobe == LobeKind::DielectricTransmission)
        .unwrap();
    close(thin_transmission.weight, expected, 1e-6);
    assert_eq!(thin_transmission.direction, -Vec3::Z);
    let total_blue: f32 = thin_events.iter().map(|e| e.weight.to_array()[2]).sum();
    assert!((total_blue - 1.0).abs() < 1e-6, "total_blue={total_blue}");

    let tir = material(OpenPbrParams {
        coat_ior: 0.7,
        coat_weight: 1.0,
        ..params
    });
    let blocked = tir
        .sample_with_mode(angle(1.1), 0.0, [0.0; 2], TransportMode::Importance)
        .unwrap();
    assert_eq!(blocked.value, Rgb::ZERO);
}

#[test]
fn rough_coat_handles_extreme_valid_indices() {
    let wo = Vec3::new(0.98, 0.02, 0.1).normalize();
    let wi = Vec3::new(-0.53, 0.23, 0.8).normalize();
    for coat_ior in [f32::MIN_POSITIVE, f32::MAX] {
        let bsdf = material(OpenPbrParams {
            coat_ior,
            coat_weight: 1.0,
            coat_roughness: 0.65,
            coat_roughness_anisotropy: 0.8,
            ..diffuse(0.4)
        });
        let coat = bsdf.eval_lobes(wo, wi).lobes.unwrap().coat;
        assert!(coat.is_finite() && coat.luminance() > 0.0, "{coat:?}");
        assert!(bsdf.pdf(wo, wi).is_finite() && bsdf.pdf(wo, wi) > 0.0);
    }
}

#[test]
fn layered_pdf_integrates_and_matches_sampling() {
    for (name, bsdf) in [
        (
            "coat",
            material(OpenPbrParams {
                coat_weight: 1.0,
                coat_roughness: 0.67,
                coat_roughness_anisotropy: 0.8,
                base_weight: 0.0,
                specular_weight: 0.0,
                ..OpenPbrParams::default()
            }),
        ),
        (
            "fuzz",
            material(OpenPbrParams {
                fuzz_weight: 1.0,
                fuzz_roughness: 0.65,
                base_weight: 0.0,
                specular_weight: 0.0,
                ..OpenPbrParams::default()
            }),
        ),
        (
            "stacked",
            material(OpenPbrParams {
                coat_weight: 0.75,
                coat_roughness: 0.67,
                coat_roughness_anisotropy: 0.75,
                fuzz_weight: 0.7,
                fuzz_roughness: 0.55,
                ..glass(0.61)
            }),
        ),
    ] {
        for wo in [Vec3::Z, Vec3::new(0.7, -0.46, 0.11).normalize()] {
            let mut integral = 0.0;
            for i in 0..FURNACE_SAMPLES {
                let mut rng = SobolSampler::new([4, 1], i, SEED);
                let wi = sphere(rng.next_2d());
                let pdf = bsdf.pdf(wo, wi);
                integral += f64::from(pdf);
                if bsdf.eval(wo, wi) != Rgb::ZERO {
                    assert!(pdf > 0.0, "{name} {wo:?} {wi:?}");
                }
                if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d()) {
                    assert!(!sample.is_delta);
                    assert_eq!(sample.pdf, bsdf.pdf(wo, sample.wi));
                    assert_eq!(sample.value, bsdf.eval(wo, sample.wi));
                }
            }
            integral *= 4.0 * f64::from(PI) / f64::from(FURNACE_SAMPLES);
            println!("{name} PDF at cosine {:.3}: {integral:.7}", wo.z);
            assert!((integral - 1.0).abs() < 0.012);
        }
    }
}

#[test]
fn smooth_coat_and_substrate_deltas_are_reachable() {
    let theta = 0.43;
    let wo = angle(theta);
    let tiny = f32::MIN_POSITIVE;
    for (params, reflection_lobe, can_transmit) in [
        (
            OpenPbrParams {
                specular_color: [tiny; 3],
                coat_weight: 0.7,
                ..glass(0.0)
            },
            LobeKind::SpecularReflection,
            true,
        ),
        (
            OpenPbrParams {
                base_metalness: tiny,
                base_weight: 0.0,
                coat_weight: 0.7,
                ..metallic(0.0)
            },
            LobeKind::Metallic,
            false,
        ),
    ] {
        let bsdf = material(params);
        let arrows = delta_events(&bsdf, theta);
        let reflection = bsdf
            .sample_with_mode(
                wo,
                0.0,
                [1.0 - f32::EPSILON, 0.0],
                TransportMode::Importance,
            )
            .unwrap();
        let coat = bsdf
            .sample_with_mode(
                wo,
                1.0 - 0.5 * f32::EPSILON,
                [0.0; 2],
                TransportMode::Importance,
            )
            .unwrap();
        assert_eq!(coat.lobe, LobeKind::Coat);
        assert_eq!(reflection.lobe, reflection_lobe);
        assert!(reflection.is_delta && coat.is_delta);
        assert_eq!(reflection.pdf, coat.pdf);
        assert_eq!(reflection.value, coat.value);
        assert_eq!(reflection.wi, coat.wi);
        let mut total_mass = reflection.pdf;
        for sample in [coat, reflection] {
            let expected = arrows
                .iter()
                .filter(|event| event.direction.dot(sample.wi) > 0.999999)
                .fold(Rgb::ZERO, |sum, event| sum + event.weight);
            close(sample.value, expected, 2e-7);
        }
        assert!(arrows.iter().any(|event| event.lobe == LobeKind::Coat));
        assert!(arrows.iter().any(|event| event.lobe == reflection_lobe));
        if can_transmit {
            let transmission = bsdf
                .sample_with_mode(wo, 0.0, [0.0; 2], TransportMode::Importance)
                .unwrap();
            assert_eq!(transmission.lobe, LobeKind::DielectricTransmission);
            let arrow = arrows
                .iter()
                .find(|event| event.lobe == transmission.lobe)
                .unwrap();
            close(transmission.value, arrow.weight, 2e-7);
            close(
                Rgb::from_array(transmission.wi.to_array()),
                Rgb::from_array(arrow.direction.to_array()),
                2e-7,
            );
            total_mass += transmission.pdf;
        }
        assert!((total_mass - 1.0).abs() < 2e-7);
    }
}

#[test]
fn layers_preserve_subnormal_channels_and_block_exact_zero() {
    let tiny = f32::from_bits(1);
    let partial = OpenPbrParams {
        base_weight: 0.0,
        specular_roughness: 0.0,
        specular_color: [f32::from_bits(32), f32::from_bits(2), 0.0],
        transmission_weight: 0.72,
        transmission_color: [f32::from_bits(2), tiny, 0.0],
        coat_weight: 0.6,
        coat_roughness: 0.0,
        coat_color: [0.0; 3],
        coat_darkening: 0.0,
        ..OpenPbrParams::default()
    };
    let bits = |value: Rgb| value.to_array().map(f32::to_bits);
    let outer_last = 1.0_f32.next_down();
    let importance = TransportMode::Importance;
    for fuzz_weight in [0.0, 0.3] {
        let bsdf = material(OpenPbrParams {
            fuzz_weight,
            fuzz_roughness: 0.8,
            ..partial
        });
        let events = delta_events(&bsdf, 0.0);
        for (lobe, u, split, expected) in [
            (LobeKind::SpecularReflection, 0.0, outer_last, [1, 1, 0]),
            (LobeKind::DielectricTransmission, 0.0, 0.0, [1, 1, 0]),
        ] {
            let event = events.iter().find(|event| event.lobe == lobe).unwrap();
            assert_eq!(bits(event.weight), expected);
            let sample = bsdf
                .sample_with_mode(Vec3::Z, u, [split, 0.0], importance)
                .unwrap();
            assert_eq!(sample.lobe, lobe);
            assert!(sample.is_delta && sample.pdf > 0.0);
            let mass = events
                .iter()
                .filter(|other| other.direction == event.direction)
                .fold(Rgb::ZERO, |sum, other| sum + other.weight);
            assert_eq!(sample.wi, event.direction);
            assert_eq!(bits(sample.value), bits(mass));
        }

        let coat_sample = (0..1024)
            .filter_map(|i| bsdf.sample_with_mode(Vec3::Z, i as f32 / 1024.0, [0.0; 2], importance))
            .find(|sample| sample.lobe == LobeKind::Coat)
            .unwrap();
        let reflected = events
            .iter()
            .filter(|other| other.direction == coat_sample.wi);
        assert!(coat_sample.is_delta && coat_sample.pdf > 0.0);
        assert_eq!(
            bits(coat_sample.value),
            bits(reflected.fold(Rgb::ZERO, |sum, other| sum + other.weight))
        );

        let mirror = material(OpenPbrParams {
            base_weight: 1.0,
            base_color: [tiny, f32::from_bits(2), 0.0],
            base_metalness: 0.5,
            specular_ior: 1.0,
            transmission_weight: 0.0,
            coat_ior: 1.0,
            fuzz_weight,
            fuzz_color: [tiny, f32::from_bits(2), 0.0],
            fuzz_roughness: 0.8,
            ..partial
        });
        let lobe = delta_events(&mirror, 0.0);
        assert_eq!(lobe.len(), 1);
        assert_eq!(lobe[0].lobe, LobeKind::Metallic);
        assert_eq!(bits(lobe[0].weight), [1, 1, 0]);
        let sample = mirror.sample(Vec3::Z, 0.6, [0.5; 2]).unwrap();
        assert!(sample.is_delta && sample.pdf > 0.0);
        assert_eq!(bits(sample.value), bits(lobe[0].weight));
        let continuous = mirror.eval_lobes(Vec3::Z, Vec3::Z).lobes.unwrap();
        assert_eq!(bits(continuous.diffuse), [1, 1, 0]);
        if fuzz_weight > 0.0 {
            assert_eq!(bits(continuous.fuzz), [1, 1, 0]);
            assert!(mirror.pdf(Vec3::Z, Vec3::Z) > 0.0);
        }
    }

    let coat = material(OpenPbrParams {
        specular_weight: 0.0,
        transmission_weight: 0.0,
        coat_weight: tiny,
        ..partial
    });
    let events = delta_events(&coat, 0.0);
    assert_eq!(events.len(), 1);
    assert_eq!(bits(events[0].weight), [1; 3]);
    let sample = coat.sample(Vec3::Z, outer_last, [0.0; 2]).unwrap();
    assert_eq!(sample.lobe, LobeKind::Coat);
    assert!(sample.is_delta && sample.pdf > 0.0);
    assert_eq!(bits(sample.value), [1; 3]);

    let blocked = material(OpenPbrParams {
        coat_weight: 1.0,
        ..partial
    });
    assert!(
        delta_events(&blocked, 0.0)
            .iter()
            .all(|event| event.lobe == LobeKind::Coat)
    );
    let tir = material(OpenPbrParams {
        coat_ior: 0.7,
        coat_color: [1.0; 3],
        coat_weight: 1.0,
        ..partial
    });
    assert!(
        delta_events(&tir, 1.3)
            .iter()
            .all(|event| event.lobe == LobeKind::Coat)
    );
}

#[test]
fn coat_diagnostics_resolve_sharp_anisotropic_peak() {
    let theta = 0.625;
    let bsdf = material(OpenPbrParams {
        coat_weight: 1.0,
        coat_roughness: 0.03,
        coat_roughness_anisotropy: 0.87,
        ..diffuse(0.5)
    });
    let slice = adaptive_lobe_cross_section(&bsdf, theta, 37).unwrap();
    assert!(slice.samples.iter().any(|sample| {
        (sample.angle + theta).abs() < 1e-5
            && sample.breakdown.lobes.unwrap().coat.luminance() > 100.0
    }));
    assert!(delta_events(&bsdf, theta).is_empty());
}

#[test]
fn inactive_layers_preserve_substrate_queries_bit_for_bit() {
    let base = params(0.21, 0.9, 0.5);
    let a = material(base.clone());
    let b = material(OpenPbrParams {
        coat_ior: 0.25,
        coat_color: [0.0, 0.2, 1.0],
        coat_roughness: 1.0,
        coat_roughness_anisotropy: 1.0,
        fuzz_roughness: 0.0,
        fuzz_color: [0.1, 0.3, 0.7],
        thin_film_ior: 2.4,
        thin_film_thickness: 3.0,
        ..base
    });
    for i in 0..4096 {
        let mut rng = SobolSampler::new([0, 0], i, SEED);
        let wo = sphere(rng.next_2d());
        let wi = sphere(rng.next_2d());
        let (u, v) = (rng.next_1d(), rng.next_2d());
        assert_eq!(
            a.eval(wo, wi).to_array().map(f32::to_bits),
            b.eval(wo, wi).to_array().map(f32::to_bits)
        );
        assert_eq!(a.pdf(wo, wi).to_bits(), b.pdf(wo, wi).to_bits());
        assert_eq!(a.sample(wo, u, v), b.sample(wo, u, v));
    }
}

#[test]
#[ignore = "run alone in release mode to measure the layered compilation budget"]
fn layered_compilation_budget() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    let mut slow = Vec::new();
    let critical_mix = OpenPbrParams {
        base_diffuse_roughness: 1.0,
        transmission_weight: 0.5,
        specular_ior: 4.01,
        ..params(0.8, 1.0, 0.5)
    };
    let transition = [
        0.2, 0.2499, 0.25, 0.35, 0.5, 0.7, 0.9, 0.98, 0.99, 0.996, 0.9995, 0.9999, 1.6, 4.01,
    ]
    .into_iter()
    .map(|ior| (ior, 4.01))
    .chain([(0.5, 1.0), (0.5, 1.6), (0.2, 0.24), (0.2, 4.1)]);
    let critical_cases = transition.map(|(coat_ior, specular_ior)| {
        (
            format!("coat IOR {coat_ior}, base IOR {specular_ior}"),
            OpenPbrParams {
                coat_ior,
                specular_ior,
                ..critical_mix
            },
            0.8,
            1.0,
        )
    });
    let effective_cases = [
        (0.25, 4.0, 1.01, 0.5),
        (0.5, 4.0, 1.01, 0.5),
        (0.5, 0.25, 1.01, 0.5),
        (0.9, 4.0, 1.01, 0.5),
        (0.5, 4.01, 0.98, 0.5),
        (0.5, 0.25, 1.01, 0.0),
    ]
    .map(|(coat_ior, specular_ior, specular_weight, transmission_weight)| {
        (
            format!(
                "coat IOR {coat_ior}, base IOR {specular_ior}, specular weight {specular_weight}, transmission {transmission_weight}"
            ),
            OpenPbrParams {
                coat_ior,
                specular_ior,
                specular_weight,
                transmission_weight,
                ..critical_mix
            },
            0.8,
            1.0,
        )
    });
    let near_matched_cases =
        [(0.999975, 0.025, 0.8), (0.99995, 0.014, 0.2)].map(|(coat_ior, roughness, anisotropy)| {
            (
                format!("sharp coat IOR {coat_ior}, base IOR 4.01"),
                OpenPbrParams {
                    coat_ior,
                    ..critical_mix
                },
                roughness,
                anisotropy,
            )
        });
    let sharp_boundary_cases = [
        (0.9999, 0.02),
        (0.9995, 0.03),
        (0.996, 0.05),
        (0.99, 0.06),
        (0.98, 0.07),
        (0.9, 0.07),
        (0.5, 0.07),
        (0.25, 0.07),
    ]
    .map(|(coat_ior, roughness)| {
        (
            format!("sharp coat IOR {coat_ior}, base IOR 4.01"),
            OpenPbrParams {
                coat_ior,
                ..critical_mix
            },
            roughness,
            0.2,
        )
    });
    let critical_cases = critical_cases
        .chain(effective_cases)
        .chain(near_matched_cases)
        .chain(sharp_boundary_cases);
    const ROUNDS: usize = 21;
    let cases = critical_cases.chain(
        [
            ("isotropic mixed", params(0.4, 0.0, 0.5), 0.5, 0.0),
            ("anisotropic mixed", params(0.58, 0.85, 0.5), 0.48, 0.87),
            (
                "sharp anisotropic coat",
                params(0.65, 0.92, 0.2),
                0.012,
                1.0,
            ),
            (
                "broad anisotropic coat",
                params(0.013, 1.0, 0.5),
                0.73,
                0.98,
            ),
            (
                "anisotropic glass",
                OpenPbrParams {
                    transmission_weight: 1.0,
                    ..params(0.14, 0.9, 0.0)
                },
                0.44,
                0.92,
            ),
        ]
        .map(|(name, base, roughness, anisotropy)| (name.to_string(), base, roughness, anisotropy)),
    );
    let mut cases: Vec<_> = cases
        .map(|(name, base, coat_r, coat_a)| {
            let params = OpenPbrParams {
                coat_weight: 0.7,
                coat_roughness: coat_r,
                coat_roughness_anisotropy: coat_a,
                fuzz_weight: 0.6,
                ..base
            };
            black_box(OpenPbrBsdf::new(&params).unwrap());
            (name, params, [Duration::ZERO; ROUNDS])
        })
        .collect();
    // Spread each material's measurements across the run so a short burst of
    // host contention cannot dominate its median.
    for round in 0..ROUNDS {
        for (_, params, elapsed) in &mut cases {
            let start = Instant::now();
            black_box(OpenPbrBsdf::new(black_box(&*params)).unwrap());
            elapsed[round] = start.elapsed();
        }
    }
    for (name, _, mut elapsed) in cases {
        elapsed.sort_unstable();
        let median = elapsed[ROUNDS / 2];
        println!(
            "{name}: min {:?}, median {median:?}, max {:?}",
            elapsed[0],
            elapsed[ROUNDS - 1]
        );
        if median >= Duration::from_millis(30) {
            slow.push((name, median));
        }
    }
    assert!(slow.is_empty(), "{slow:?}");
}

#[test]
fn thin_sheet_impulses_and_subsurface_split() {
    let normal = Vec3::Z;
    let sheet = material(OpenPbrParams {
        geometry_thin_walled: true,
        ..glass(0.0)
    });
    for wo in [normal, -normal] {
        let events = delta_events(&sheet, wo.z.acos());
        assert_eq!(events.len(), 2);
        let reflection = events
            .iter()
            .find(|event| event.lobe == LobeKind::SpecularReflection)
            .unwrap();
        let transmission = events
            .iter()
            .find(|event| event.lobe == LobeKind::DielectricTransmission)
            .unwrap();
        assert!((reflection.weight.to_array()[0] - 2.0 / 26.0).abs() < 1e-7);
        assert!((transmission.weight.to_array()[0] - 24.0 / 26.0).abs() < 1e-7);
        let reflected = sheet.sample(wo, 0.01, [0.5; 2]).unwrap();
        assert!(reflected.is_delta);
        assert_eq!(reflected.wi, wo);
        let sample = sheet.sample(wo, 0.8, [0.5; 2]).unwrap();
        assert_eq!(sample.eta, 1.0);
        assert_eq!(sample.wi, -wo);
        assert!(sample.is_delta);
    }

    for g in [-1.0, -0.4, 0.0, 0.65, 1.0] {
        let subsurface = material(OpenPbrParams {
            geometry_thin_walled: true,
            subsurface_weight: 1.0,
            subsurface_scatter_anisotropy: g,
            subsurface_color: [1.0; 3],
            specular_weight: 0.0,
            ..OpenPbrParams::default()
        });
        for wo in [normal, -normal] {
            assert!(subsurface.has_continuous_lobe(wo));
            for (wi, weight) in [(wo, (1.0 - g) * 0.5), (-wo, (1.0 + g) * 0.5)] {
                let result = subsurface.eval_lobes(wo, wi).lobes.unwrap().subsurface;
                assert_eq!(result, Rgb::from_array([weight / PI; 3]));
                assert_eq!(subsurface.pdf(wo, wi), weight / PI);
            }
            let sample = subsurface.sample(wo, 0.5, [0.5; 2]).unwrap();
            assert_eq!(sample.lobe, LobeKind::Subsurface);
            assert_eq!(sample.eta, 1.0);
        }
    }

    // Extreme near-unit anisotropy retains exact 2^-25 / PI minor lobe and positive PDF.
    for g in [1.0_f32.next_down(), (-1.0_f32).next_up()] {
        let subsurface = material(OpenPbrParams {
            geometry_thin_walled: true,
            subsurface_weight: 1.0,
            subsurface_scatter_anisotropy: g,
            subsurface_color: [1.0; 3],
            specular_weight: 0.0,
            ..OpenPbrParams::default()
        });
        let expected_r = ((1.0 - f64::from(g)) * 0.5) as f32 / PI;
        let expected_t = ((1.0 + f64::from(g)) * 0.5) as f32 / PI;
        let expected_minor = 2.0_f32.powi(-25) / PI;
        if g > 0.0 {
            assert_eq!(expected_r, expected_minor);
        } else {
            assert_eq!(expected_t, expected_minor);
        }
        for wo in [normal, -normal] {
            let eval_r = subsurface.eval_lobes(wo, wo).lobes.unwrap().subsurface;
            let eval_t = subsurface.eval_lobes(wo, -wo).lobes.unwrap().subsurface;
            assert_eq!(eval_r, Rgb::from_array([expected_r; 3]));
            assert_eq!(eval_t, Rgb::from_array([expected_t; 3]));
            let pdf_r = subsurface.pdf(wo, wo);
            let pdf_t = subsurface.pdf(wo, -wo);
            assert!(pdf_r.is_finite() && pdf_r > 0.0, "g={g}: pdf_r={pdf_r}");
            assert!(pdf_t.is_finite() && pdf_t > 0.0, "g={g}: pdf_t={pdf_t}");
            let mut drew_reflected = false;
            let mut drew_transmitted = false;
            for u0 in [0.0_f32, 0.5, 1.0 - f32::EPSILON, 1.0_f32.next_down()] {
                let sample = subsurface.sample(wo, 0.5, [u0, 0.5]).unwrap();
                assert_eq!(sample.lobe, LobeKind::Subsurface);
                assert!(sample.pdf.is_finite() && sample.pdf > 0.0);
                if sample.wi.z * wo.z > 0.0 {
                    drew_reflected = true;
                } else if sample.wi.z * wo.z < 0.0 {
                    drew_transmitted = true;
                }
                let queried = subsurface.pdf(wo, sample.wi);
                assert!(
                    (sample.pdf - queried).abs() / sample.pdf.max(queried).max(1.0) < 1e-6,
                    "g={g}, u0={u0}: sample.pdf={} queried={queried}",
                    sample.pdf
                );
            }
            assert!(
                drew_reflected && drew_transmitted,
                "g={g}, wo={wo:?}: drew_reflected={drew_reflected}, drew_transmitted={drew_transmitted}"
            );
        }
        // Also verify joint diffuse + subsurface reachability on both hemispheres.
        let mixed = material(OpenPbrParams {
            geometry_thin_walled: true,
            base_weight: 1.0,
            base_color: [1.0; 3],
            subsurface_weight: 0.5,
            subsurface_scatter_anisotropy: g,
            subsurface_color: [1.0; 3],
            specular_weight: 0.0,
            ..OpenPbrParams::default()
        });
        let mut mixed_diff = false;
        let mut mixed_sub_r = false;
        let mut mixed_sub_t = false;
        for u0 in [0.0_f32, 0.5, 0.75, 1.0 - f32::EPSILON, 1.0_f32.next_down()] {
            let sample = mixed.sample(normal, 0.5, [u0, 0.5]).unwrap();
            assert!(sample.pdf.is_finite() && sample.pdf > 0.0);
            let queried = mixed.pdf(normal, sample.wi);
            assert!(
                (sample.pdf - queried).abs() / sample.pdf.max(queried).max(1.0) < 1e-6,
                "mixed g={g}, u0={u0}: sample.pdf={} queried={queried}",
                sample.pdf
            );
            match sample.lobe {
                LobeKind::Diffuse => mixed_diff = true,
                LobeKind::Subsurface if sample.wi.z > 0.0 => mixed_sub_r = true,
                LobeKind::Subsurface if sample.wi.z < 0.0 => mixed_sub_t = true,
                other => panic!("unexpected lobe {other:?}"),
            }
        }
        assert!(
            mixed_diff && mixed_sub_r && mixed_sub_t,
            "mixed g={g}: diff={mixed_diff}, sub_r={mixed_sub_r}, sub_t={mixed_sub_t}"
        );
        println!(
            "Thin sheet near-unit subsurface anisotropy (g={g}): eval_r={expected_r:.6e}, eval_t={expected_t:.6e}, pdf_r={:.6e}, pdf_t={:.6e}, both_hemis_reachable=true",
            subsurface.pdf(normal, normal),
            subsurface.pdf(normal, -normal)
        );
    }
}

fn thin_physics_cases() -> [OpenPbrParams; 7] {
    let film = OpenPbrParams {
        base_color: [1.0; 3],
        thin_film_weight: 1.0,
        thin_film_thickness: 0.38,
        thin_film_ior: 1.35,
        specular_roughness: 0.47,
        ..OpenPbrParams::default()
    };
    let layers = OpenPbrParams {
        coat_weight: 0.75,
        coat_roughness: 0.25,
        fuzz_weight: 0.6,
        specular_roughness_anisotropy: 0.7,
        ..film.clone()
    };
    [
        film.clone(),
        OpenPbrParams {
            base_metalness: 1.0,
            ..film.clone()
        },
        OpenPbrParams {
            base_metalness: 0.4,
            ..layers.clone()
        },
        OpenPbrParams {
            transmission_weight: 1.0,
            ..film
        },
        OpenPbrParams {
            geometry_thin_walled: true,
            ..glass(0.005)
        },
        OpenPbrParams {
            geometry_thin_walled: true,
            ..glass(0.65)
        },
        OpenPbrParams {
            geometry_thin_walled: true,
            transmission_weight: 0.15,
            subsurface_weight: 0.8,
            subsurface_color: [1.0; 3],
            subsurface_scatter_anisotropy: 0.65,
            ..layers
        },
    ]
}

#[test]
fn thin_film_and_sheet_furnace_sampling_and_reciprocity() {
    let mut max_excess = 0.0_f32;
    let mut max_pdf_error = 0.0_f32;
    let mut max_reciprocity_error = 0.0_f32;
    for (case, params) in thin_physics_cases().into_iter().enumerate() {
        let bsdf = material(params);
        let report = furnace(&bsdf, &[0.0, 0.64, 1.3, 1.49, 1.67, 1.85, 2.5, PI]);
        println!(
            "Thin case {case}: albedos {:?}, excess {}",
            albedos(&report),
            report.max_excess
        );
        max_excess = max_excess.max(report.max_excess);
        for i in 0..4096 {
            let mut sampler = SobolSampler::new([0, 0], i, SEED);
            let dir = |[u, v]: [f32; 2]| {
                let mu = 2.0 * u - 1.0;
                let (sin, cos) = (TAU * v).sin_cos();
                let radius = (1.0 - mu * mu).sqrt();
                Vec3::new(radius * cos, radius * sin, mu)
            };
            let wo = dir(sampler.next_2d());
            let wi = dir(sampler.next_2d());
            let forward = bsdf.eval_with_mode(wo, wi, TransportMode::Radiance);
            let reverse = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
            for (a, b) in forward.to_array().into_iter().zip(reverse.to_array()) {
                max_reciprocity_error =
                    max_reciprocity_error.max((a - b).abs() / a.max(b).max(1.0));
            }
            if let Some(sample) = bsdf.sample(wo, sampler.next_1d(), sampler.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(wo, sample.wi);
                max_pdf_error = max_pdf_error.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf));
                assert_eq!(sample.value, bsdf.eval(wo, sample.wi));
            }
        }
    }
    println!(
        "Thin furnace max excess {max_excess:.8}, PDF relative error {max_pdf_error:.8}, adjoint error {max_reciprocity_error:.8}"
    );
    assert!(max_excess <= 0.01);
    assert!(max_pdf_error <= 1e-6);
    assert!(max_reciprocity_error <= 2e-4);
}

#[test]
fn thin_film_critical_angle_furnace_regression() {
    let bsdf = material(OpenPbrParams {
        base_color: [1.0; 3],
        thin_film_weight: 1.0,
        thin_film_ior: 0.8657,
        thin_film_thickness: 0.1,
        specular_roughness: 0.02,
        ..OpenPbrParams::default()
    });
    let report = white_furnace(&bsdf, &[PI / 3.0], 262_144, SEED).unwrap();
    let sample = &report.samples[0];
    println!(
        "Film critical angle: RGB {:?}, red diffuse {:.8}, red specular {:.8}, excess {:.8}",
        sample.directional_albedo.to_array(),
        sample.directional_albedo_lobes.diffuse.to_array()[0],
        sample.directional_albedo_lobes.specular.to_array()[0],
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
}

#[test]
fn thin_film_anisotropic_matched_delta_furnace() {
    for thin_walled in [false, true] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: thin_walled,
            specular_ior: 1.0,
            transmission_weight: 1.0,
            thin_film_weight: 1.0,
            thin_film_ior: 0.99,
            thin_film_thickness: 0.01,
            specular_roughness: 0.1,
            specular_roughness_anisotropy: 1.0,
            ..OpenPbrParams::default()
        });
        for phi in [1.52, FRAC_PI_2] {
            let report = white_furnace_at_azimuth(&bsdf, &[1.429156], phi, 262_144, 0).unwrap();
            println!(
                "Matched film sheet={thin_walled}, phi={phi}: RGB {:?}, excess {}",
                report.samples[0].directional_albedo.to_array(),
                report.max_excess
            );
            assert!(report.conserves_energy(0.01), "{report:?}");
        }
    }
}

#[test]
fn thin_film_coated_opaque_sheet_matches_absolute_indices() {
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        base_weight: 0.0,
        coat_weight: 1.0,
        coat_roughness: 0.0,
        coat_ior: 1.5,
        specular_roughness: 0.0,
        specular_ior: 1.5,
        thin_film_weight: 1.0,
        thin_film_ior: 1.5,
        thin_film_thickness: 0.4,
        ..OpenPbrParams::default()
    });
    for angle in [0.0, PI] {
        let events = delta_events(&bsdf, angle);
        println!("Matched opaque coated sheet at {angle}: {events:?}");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].lobe, LobeKind::Coat);
        assert_eq!(events[0].weight, Rgb::from_array([0.04; 3]));
    }
}

#[test]
fn thin_subsurface_coat_darkening_excludes_inactive_base_color() {
    for coverage in [0.0, 0.5, 1.0] {
        let params = OpenPbrParams {
            geometry_thin_walled: true,
            coat_weight: 1.0,
            coat_darkening: 1.0,
            specular_ior: 1.6,
            subsurface_weight: 1.0,
            subsurface_color: [1.0; 3],
            subsurface_scatter_anisotropy: -1.0,
            base_color: [0.0, 0.5, 1.0],
            thin_film_weight: coverage,
            ..OpenPbrParams::default()
        };
        let tinted = material(params.clone());
        let white = material(OpenPbrParams {
            base_color: [1.0; 3],
            ..params
        });
        if coverage == 0.0 {
            let report = white_furnace(&tinted, &[0.0], 262_144, 0).unwrap();
            let rgb = report.samples[0].directional_albedo.to_array();
            println!("Coated subsurface normal furnace RGB {rgb:?}");
            assert_eq!(rgb, [rgb[0]; 3]);
            assert!(report.conserves_energy(0.01));
        }
        for normal in [Vec3::Z, -Vec3::Z] {
            let lobe =
                |bsdf: &OpenPbrBsdf| bsdf.eval_lobes(normal, normal).lobes.unwrap().subsurface;
            let rgb = lobe(&tinted);
            println!(
                "Coated subsurface coverage={coverage}, normal={}: RGB {:?}",
                normal.z,
                rgb.to_array()
            );
            assert_eq!(rgb, lobe(&white));
            if coverage == 0.0 {
                assert_eq!(rgb, Rgb::from_array([rgb.to_array()[0]; 3]));
            }
        }
    }
}

#[test]
fn thin_film_fuzz_reciprocity_is_continuous_at_zero_coverage() {
    let a = Vec3::new(0.98, 0.0, 0.199).normalize();
    let b = Vec3::Z;
    let values = [0.0, 1e-8, 0.5, 1.0].map(|thin_film_weight| {
        let bsdf = material(OpenPbrParams {
            thin_film_weight,
            fuzz_weight: 1.0,
            ..OpenPbrParams::default()
        });
        let ab = bsdf.eval(a, b);
        let ba = bsdf.eval(b, a);
        println!(
            "Fuzz coverage={thin_film_weight}: RGB {:?} / {:?}",
            ab.to_array(),
            ba.to_array()
        );
        assert!((ab - ba).to_array().into_iter().all(|x| x.abs() < 1e-7));
        ab
    });
    assert!(
        (values[0] - values[1])
            .to_array()
            .into_iter()
            .all(|x| x.abs() < 1e-7)
    );
}

#[test]
fn thin_film_near_critical_smooth_reflection_regression() {
    let bsdf = material(OpenPbrParams {
        base_weight: 0.0,
        specular_roughness: 0.0,
        specular_ior: 1.0,
        thin_film_weight: 1.0,
        thin_film_ior: 0.500_000_06,
        thin_film_thickness: 0.01,
        ..OpenPbrParams::default()
    });
    let events = delta_events(&bsdf, PI / 6.0);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].lobe, LobeKind::SpecularReflection);
    let rgb = events[0].weight.to_array();
    println!("Near-critical smooth-film repro: RGB {rgb:?}");
    assert!((rgb[0] - 0.000_930_609).abs() < 1e-6);
}

#[test]
fn thin_film_matched_delta_furnace_regression() {
    for sheet in [false, true] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: sheet,
            specular_ior: 1.0,
            thin_film_weight: 1.0,
            thin_film_ior: 2.2,
            thin_film_thickness: 0.125,
            ..glass(0.6)
        });
        let report = white_furnace(&bsdf, &[0.0, PI], 262_144, SEED).unwrap();
        let mut reciprocity = 0.0_f32;
        for front in [0.0, 0.4, 1.2] {
            let weights = [front, PI - front].map(|theta| {
                delta_events(&bsdf, theta)
                    .into_iter()
                    .find(|event| event.lobe == LobeKind::DielectricTransmission)
                    .unwrap()
                    .weight
            });
            for error in (weights[0] - weights[1]).to_array() {
                reciprocity = reciprocity.max(error.abs());
            }
        }
        println!(
            "Matched film sheet={sheet}: RGB {:?}, excess {:.8}, delta reciprocity error {reciprocity:.8}",
            report
                .samples
                .iter()
                .map(|s| s.directional_albedo.to_array())
                .collect::<Vec<_>>(),
            report.max_excess
        );
        assert!(reciprocity < 2e-6);
        assert!(report.conserves_energy(0.01), "{report:?}");
    }
}

#[test]
fn thin_sheet_coated_back_face_mis_regression() {
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        base_weight: 0.0,
        specular_ior: 1.0,
        specular_roughness: 0.3,
        coat_weight: 1.0,
        coat_ior: 1.6,
        coat_roughness: 0.0,
        coat_darkening: 0.0,
        ..OpenPbrParams::default()
    });
    let report = white_furnace(&bsdf, &[0.0, PI], 262_144, SEED).unwrap();
    let mut reciprocity = 0.0_f32;
    let mut pdf_error = 0.0_f32;
    let mut continuous = 0;
    for sign in [-1.0, 1.0] {
        let wo = Vec3::Z * sign;
        assert!(bsdf.has_continuous_lobe(wo));
        for i in 0..4096 {
            let mut rng = SobolSampler::new([0, 0], i, SEED);
            let sample = bsdf.sample(wo, rng.next_1d(), rng.next_2d()).unwrap();
            if !sample.is_delta {
                continuous += 1;
                let pdf = bsdf.pdf(wo, sample.wi);
                assert!(pdf > 0.0);
                pdf_error = pdf_error.max((sample.pdf - pdf).abs() / pdf);
                assert_eq!(pdf, bsdf.pdf(-wo, -sample.wi));
                assert_eq!(sample.value, bsdf.eval(-wo, -sample.wi));
                for error in (sample.value - bsdf.eval(sample.wi, wo)).to_array() {
                    reciprocity = reciprocity.max(error.abs());
                }
            }
        }
    }
    let red = albedos(&report);
    println!(
        "Coated sheet: red {red:?}, continuous draws {continuous}, PDF error {pdf_error:.8}, reciprocity error {reciprocity:.8}"
    );
    assert!(continuous > 0 && pdf_error < 1e-6 && reciprocity < 1e-6);
    assert!((red[0] - red[1]).abs() < 0.001 && red[1] > 0.09);
}

#[test]
fn thin_film_coverage_is_continuous() {
    let params = OpenPbrParams {
        base_color: [1.0; 3],
        ..OpenPbrParams::default()
    };
    let measure = |weight| {
        let bsdf = material(OpenPbrParams {
            thin_film_weight: weight,
            ..params.clone()
        });
        let report = white_furnace(&bsdf, &[0.0, PI], 262_144, SEED).unwrap();
        println!(
            "Film coverage {weight:.8}: RGB {:?}",
            report
                .samples
                .iter()
                .map(|s| s.directional_albedo.to_array())
                .collect::<Vec<_>>()
        );
        assert!(report.conserves_energy(0.01), "{report:?}");
        report
            .samples
            .iter()
            .map(|s| s.directional_albedo)
            .collect::<Vec<_>>()
    };
    let bare = measure(0.0);
    let coated = measure(1.0);
    for weight in [1e-8, 1e-4, 0.5] {
        let covered = measure(weight);
        for ((bare, coated), actual) in bare.iter().zip(&coated).zip(covered) {
            let expected = *bare * (1.0 - weight) + *coated * weight;
            let tolerance = if weight <= 1e-4 { 0.0005 } else { 0.003 };
            assert!(
                (expected - actual)
                    .to_array()
                    .iter()
                    .all(|x| x.abs() < tolerance)
            );
        }
    }
}

#[test]
fn thin_film_coverage_blends_delta_mass_and_continuous_pdf() {
    let params = OpenPbrParams {
        specular_ior: 1.0,
        thin_film_ior: 2.2,
        thin_film_thickness: 0.125,
        ..glass(0.6)
    };
    let [bare, coated, mixed] = [0.0, 1.0, 0.5].map(|thin_film_weight| {
        material(OpenPbrParams {
            thin_film_weight,
            ..params.clone()
        })
    });
    for wo in [Vec3::Z, -Vec3::Z] {
        let bare_delta = bare.sample(wo, 0.6, [0.99, 0.4]).unwrap();
        let coated_delta = coated.sample(wo, 0.6, [0.99, 0.4]).unwrap();
        assert!(bare_delta.is_delta && coated_delta.is_delta);
        for u in [0.3, 0.8] {
            let sample = mixed.sample(wo, u, [0.99, 0.4]).unwrap();
            assert!(sample.is_delta);
            assert_eq!(sample.wi, -wo);
            assert_eq!(sample.pdf, (bare_delta.pdf + coated_delta.pdf) * 0.5);
            assert_eq!(sample.value, (bare_delta.value + coated_delta.value) * 0.5);
        }
        let sample = mixed.sample(wo, 0.49, [0.3, 0.4]).unwrap();
        assert!(!sample.is_delta);
        assert_eq!(sample.pdf, mixed.pdf(wo, sample.wi));
        assert_eq!(
            sample.pdf,
            (bare.pdf(wo, sample.wi) + coated.pdf(wo, sample.wi)) * 0.5
        );
        assert_eq!(sample.value, mixed.eval(wo, sample.wi));
    }
}

#[test]
fn thin_walled_pdf_integrates_on_both_sides() {
    let mut maximum = 0.0_f64;
    for params in thin_physics_cases().into_iter().skip(5) {
        let bsdf = material(params);
        for wo in [Vec3::Z, Vec3::new(0.8, 0.0, -0.6)] {
            const RESOLUTION: u32 = 768;
            const TRIALS: u32 = 65_536;
            let mut mass = [0.0; 2];
            for y in 0..RESOLUTION {
                let z = (y as f32 + 0.5) * (2.0 / RESOLUTION as f32) - 1.0;
                let radius = (1.0 - z * z).sqrt();
                for x in 0..RESOLUTION {
                    let phi = (x as f32 + 0.5) * (TAU / RESOLUTION as f32);
                    let (sin, cos) = phi.sin_cos();
                    let wi = Vec3::new(radius * cos, radius * sin, z);
                    mass[usize::from(z > 0.0)] += f64::from(bsdf.pdf(wo, wi));
                }
            }
            let integrated = mass
                .map(|sum| sum * (4.0 * std::f64::consts::PI / f64::from(RESOLUTION * RESOLUTION)));
            maximum = maximum.max((integrated.iter().sum::<f64>() - 1.0).abs());
            let mut positive = 0;
            for i in 0..TRIALS {
                let mut sampler = SobolSampler::new([0, 0], i, SEED);
                let sample = bsdf
                    .sample(wo, sampler.next_1d(), sampler.next_2d())
                    .unwrap();
                assert!(!sample.is_delta);
                positive += u32::from(sample.wi.z > 0.0);
            }
            let observed = f64::from(positive) / f64::from(TRIALS);
            maximum = maximum.max((integrated[1] - observed).abs());
        }
    }
    println!("Thin-walled PDF mass and hemisphere frequency max error {maximum:.8}");
    assert!(maximum < 0.003);
}

#[test]
#[ignore = "Run in release mode in isolation to measure material construction"]
fn thin_layer_compile_latency() {
    use std::time::Instant;

    let cases = thin_physics_cases();
    let solid_base = cases[2].clone();
    let thin_base = cases[6].clone();
    let mut configs: Vec<(&'static str, OpenPbrParams)> = (0..36)
        .map(|i| {
            let mut p = solid_base.clone();
            p.specular_roughness = [0.03, 0.3, 0.65][i % 3];
            p.specular_roughness_anisotropy = [0.0, 0.75][i / 3 % 2];
            (p.thin_film_ior, p.thin_film_thickness) =
                [(1.35, 0.12), (1.35, 0.7), (0.8657, 0.01)][i / 6 % 3];
            p.thin_film_weight = [1.0, 0.5][i / 18];
            ("solid_grid", p)
        })
        .collect();
    for (label, weight) in [("solid_extreme_full", 1.0), ("solid_extreme_half", 0.5)] {
        configs.push((
            label,
            OpenPbrParams {
                specular_ior: 1.0,
                transmission_weight: 1.0,
                specular_roughness: 0.1,
                specular_roughness_anisotropy: 1.0,
                thin_film_ior: 0.99,
                thin_film_thickness: 0.01,
                thin_film_weight: weight,
                ..solid_base.clone()
            },
        ));
    }
    // Thin-walled configurations (full and half film, coated, fuzzed, rough,
    // anisotropic, mixed transmission + subsurface, and critical coat TIR).
    let thin_start = configs.len();
    for (label, weight) in [("thin_case6_full", 1.0), ("thin_case6_half", 0.5)] {
        configs.push((
            label,
            OpenPbrParams {
                thin_film_weight: weight,
                ..thin_base.clone()
            },
        ));
    }
    for (label, weight) in [
        ("thin_aniso_coat_fuzz_full", 1.0),
        ("thin_aniso_coat_fuzz_half", 0.5),
    ] {
        configs.push((
            label,
            OpenPbrParams {
                transmission_weight: 1.0,
                subsurface_weight: 0.0,
                specular_roughness: 0.55,
                specular_roughness_anisotropy: 1.0,
                coat_ior: 2.5,
                thin_film_weight: weight,
                ..thin_base.clone()
            },
        ));
    }
    for (label, weight) in [
        ("thin_critical_coat_full", 1.0),
        ("thin_critical_coat_half", 0.5),
    ] {
        configs.push((
            label,
            OpenPbrParams {
                transmission_weight: 1.0,
                subsurface_weight: 0.0,
                specular_roughness: 0.02,
                specular_roughness_anisotropy: 0.75,
                coat_weight: 1.0,
                coat_ior: 0.9875,
                coat_roughness: 0.0,
                coat_darkening: 0.0,
                fuzz_weight: 0.6,
                thin_film_weight: weight,
                ..thin_base.clone()
            },
        ));
    }
    for (label, weight) in [
        ("thin_rough_tir_coat_full", 1.0),
        ("thin_rough_tir_coat_half", 0.5),
    ] {
        configs.push((
            label,
            OpenPbrParams {
                transmission_weight: 1.0,
                subsurface_weight: 0.0,
                specular_roughness: 0.7,
                specular_roughness_anisotropy: 0.75,
                coat_weight: 1.0,
                coat_ior: 0.8,
                coat_roughness: 0.7,
                coat_darkening: 0.0,
                fuzz_weight: 1.0,
                thin_film_weight: weight,
                ..thin_base.clone()
            },
        ));
    }

    let build = |p: &OpenPbrParams| {
        let time = Instant::now();
        let bsdf = std::hint::black_box(OpenPbrBsdf::new(p).unwrap());
        let elapsed = time.elapsed().as_secs_f64() * 1000.0;
        drop(bsdf);
        elapsed
    };
    let cold = build(&configs.last().unwrap().1);
    for (_, p) in &configs {
        build(p);
    }
    const ROUNDS: usize = 5;
    let mut rounds = vec![[0.0_f64; ROUNDS]; configs.len()];
    // Spread repeated measurements across rounds so a brief host scheduling
    // pause cannot masquerade as a steady-state compile regression.
    for round in 0..ROUNDS {
        for (samples, (_, p)) in rounds.iter_mut().zip(&configs) {
            samples[round] = build(p);
        }
    }
    let mut raw_max = (0.0_f64, 0usize);
    let mut medians: Vec<(f64, usize)> = rounds
        .into_iter()
        .enumerate()
        .map(|(i, mut samples)| {
            samples.sort_by(f64::total_cmp);
            if samples[ROUNDS - 1] > raw_max.0 {
                raw_max = (samples[ROUNDS - 1], i);
            }
            (samples[ROUNDS / 2], i)
        })
        .collect();
    let solid_worst = medians
        .iter()
        .filter(|&&(_, i)| i < thin_start)
        .copied()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap();
    let thin_worst = medians
        .iter()
        .filter(|&&(_, i)| i >= thin_start)
        .copied()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap();
    let thin_summary: Vec<String> = medians
        .iter()
        .filter(|&&(_, i)| i >= thin_start)
        .map(|&(m, i)| format!("{}={m:.2}ms", configs[i].0))
        .collect();
    medians.sort_by(|a, b| a.0.total_cmp(&b.0));
    let middle = medians.len() / 2;
    let overall_median = if medians.len() & 1 == 0 {
        (medians[middle - 1].0 + medians[middle].0) * 0.5
    } else {
        medians[middle].0
    };
    let &(worst_median, worst) = medians.last().unwrap();
    let extreme = [36, 37].map(|index| medians.iter().find(|row| row.1 == index).unwrap().0);
    println!(
        "Thin film + coat + fuzz build: {} configs x {ROUNDS} rounds, cold {cold:.3} ms, overall median {overall_median:.3} ms, solid worst {:.3} ms ({}, cfg {}), thin-walled worst {:.3} ms ({}, cfg {}), raw max outlier {:.3} ms ({}, cfg {}), extreme solid full/partial {:.3}/{:.3} ms; thin-walled: [{}]",
        medians.len(),
        solid_worst.0,
        configs[solid_worst.1].0,
        solid_worst.1,
        thin_worst.0,
        configs[thin_worst.1].0,
        thin_worst.1,
        raw_max.0,
        configs[raw_max.1].0,
        raw_max.1,
        extreme[0],
        extreme[1],
        thin_summary.join(", "),
    );
    assert!(
        worst_median < 30.0,
        "worst per-config median {worst_median:.3} ms ({}, cfg {worst}) exceeded 30 ms budget",
        configs[worst].0
    );
}

#[test]
fn thin_walled_subsurface_uses_eon_diffuse_roughness_on_both_sides() {
    let wo = Vec3::new(0.85, 0.0, 0.526_782_7).normalize();
    let wi_retro = wo;
    let wi_opp = Vec3::new(-wo.x, 0.0, wo.z);
    let lambert = 0.5 / PI;
    let base_params = OpenPbrParams {
        geometry_thin_walled: true,
        subsurface_weight: 1.0,
        subsurface_color: [1.0; 3],
        subsurface_scatter_anisotropy: 0.0,
        specular_weight: 0.0,
        ..OpenPbrParams::default()
    };
    let smooth = material(OpenPbrParams {
        base_diffuse_roughness: 0.0,
        ..base_params.clone()
    });
    let rough = material(OpenPbrParams {
        base_diffuse_roughness: 1.0,
        ..base_params.clone()
    });
    let ref_eon = material(diffuse(1.0));

    for (label, wi_r, wi_t) in [
        ("retro/forward", wi_retro, -wi_retro),
        ("opposite", wi_opp, -wi_opp),
    ] {
        let s_refl = smooth.eval(wo, wi_r).to_array()[0];
        let s_trans = smooth.eval(wo, wi_t).to_array()[0];
        let r_refl = rough.eval(wo, wi_r).to_array()[0];
        let r_trans = rough.eval(wo, wi_t).to_array()[0];
        let expected = 0.5 * ref_eon.eval(wo, wi_r).to_array()[0];
        println!(
            "Thin subsurface EON ({label}): r=0 refl={s_refl:.6} trans={s_trans:.6}, r=1 refl={r_refl:.6} trans={r_trans:.6} (expected {expected:.6})"
        );
        assert!((s_refl - lambert).abs() < 1e-6);
        assert!((s_trans - lambert).abs() < 1e-6);
        assert!((r_refl - expected).abs() < 1e-6);
        assert!((r_trans - expected).abs() < 1e-6);
        assert!((r_refl - s_refl).abs() > 0.02);
        assert!((r_trans - s_trans).abs() > 0.02);
        close(rough.eval(wo, wi_r), rough.eval(wi_r, wo), 1e-6);
        close(rough.eval(wo, wi_t), rough.eval(wi_t, wo), 1e-6);
    }

    for g in [-0.5, 0.0, 0.65] {
        let bsdf = material(OpenPbrParams {
            base_diffuse_roughness: 1.0,
            subsurface_scatter_anisotropy: g,
            ..base_params.clone()
        });
        let report = furnace(&bsdf, &[0.0, 0.65, 1.3, PI - 1.3, PI]);
        println!(
            "Thin subsurface EON r=1 g={g}: albedos {:?}, excess {:.6}",
            albedos(&report),
            report.max_excess
        );
        assert_lossless(&report, 0.01);
        for i in 0..2048 {
            let mut rng = SobolSampler::new([0, 0], i, SEED);
            let a = sphere(rng.next_2d());
            let b = sphere(rng.next_2d());
            close(bsdf.eval(a, b), bsdf.eval(b, a), 1e-6);
            if let Some(sample) = bsdf.sample(a, rng.next_1d(), rng.next_2d()) {
                assert!(!sample.is_delta);
                assert!((sample.pdf - bsdf.pdf(a, sample.wi)).abs() <= 1e-6 * sample.pdf);
                assert_eq!(sample.value, bsdf.eval(a, sample.wi));
            }
        }
    }
}

#[test]
fn thin_film_matched_and_covered_diffuse_energy_return() {
    let base = OpenPbrParams {
        base_color: [1.0; 3],
        specular_roughness: 0.0,
        specular_ior: 1.5,
        thin_film_thickness: 0.38,
        ..OpenPbrParams::default()
    };

    // Matched film (thin_film_ior == 1.0 and thin_film_ior == specular_ior)
    // must preserve bare transport and unit white furnace on both normals.
    let bare = material(OpenPbrParams {
        thin_film_weight: 0.0,
        thin_film_ior: 1.0,
        ..base.clone()
    });
    for film_ior in [1.0, 1.5] {
        for weight in [0.0, 0.5, 1.0] {
            let bsdf = material(OpenPbrParams {
                thin_film_ior: film_ior,
                thin_film_weight: weight,
                ..base.clone()
            });
            let report = white_furnace(&bsdf, &[0.0, PI], 262_144, SEED).unwrap();
            let front = report.samples[0].directional_albedo.to_array();
            let back = report.samples[1].directional_albedo.to_array();
            println!(
                "Matched film ior={film_ior} weight={weight}: front {front:?}, back {back:?}, excess {:.6}",
                report.max_excess
            );
            assert!(report.conserves_energy(0.01), "{report:?}");
            for channel in front.into_iter().chain(back) {
                assert!(
                    (channel - 1.0).abs() < 0.006,
                    "ior={film_ior} w={weight}: {report:?}"
                );
            }
            for wo in [Vec3::Z, -Vec3::Z] {
                let wi = Vec3::new(0.3, -0.4, wo.z.signum() * 0.866).normalize();
                assert_eq!(bsdf.eval(wo, wi), bare.eval(wo, wi));
            }
        }
    }

    // Non-matched film must also compensate substrate diffuse energy return
    // on covered regions without deficit or excess on both normals.
    for specular_roughness in [0.0, 0.47] {
        for diffuse_roughness in [0.0, 1.0] {
            for weight in [0.0, 0.5, 1.0] {
                let bsdf = material(OpenPbrParams {
                    specular_roughness,
                    base_diffuse_roughness: diffuse_roughness,
                    thin_film_ior: 1.35,
                    thin_film_weight: weight,
                    ..base.clone()
                });
                let report = white_furnace(&bsdf, &[0.0, PI], 65_536, SEED).unwrap();
                let front = report.samples[0].directional_albedo.to_array();
                let back = report.samples[1].directional_albedo.to_array();
                println!(
                    "Covered film sr={specular_roughness} dr={diffuse_roughness} w={weight}: front {front:?}, back {back:?}, excess {:.6}",
                    report.max_excess
                );
                assert!(report.conserves_energy(0.01), "{report:?}");
                for channel in front.into_iter().chain(back) {
                    assert!(
                        (0.985..=1.01).contains(&channel),
                        "sr={specular_roughness} dr={diffuse_roughness} w={weight}: {report:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn fuzz_white_furnace_and_reciprocity_across_thin_film_coverages() {
    let a = Vec3::new(0.98, 0.0, 0.199).normalize();
    let b = Vec3::Z;

    // Exact repro: white base, specular_weight = 0.0, white fuzz_weight = 1.0, fuzz_roughness = 1.0
    for weight in [0.0, 0.5, 1.0] {
        let bsdf = material(OpenPbrParams {
            base_color: [1.0; 3],
            specular_weight: 0.0,
            fuzz_weight: 1.0,
            fuzz_roughness: 1.0,
            thin_film_weight: weight,
            thin_film_ior: 1.35,
            thin_film_thickness: 0.38,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &[0.0, 0.65, 1.3], 65_536, SEED).unwrap();
        let ab = bsdf.eval(a, b);
        let ba = bsdf.eval(b, a);
        let recip_err = (ab - ba)
            .to_array()
            .into_iter()
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        println!(
            "Fuzz no-spec w={weight}: albedos {:?}, excess {:.6}, recip_err {:.2e}",
            albedos(&report),
            report.max_excess,
            recip_err
        );
        assert!(report.conserves_energy(0.01), "{report:?}");
        for channel in report.samples[0].directional_albedo.to_array() {
            assert!(
                (channel - 1.0).abs() < 0.005,
                "fuzz no-spec normal w={weight}: {:?}",
                report.samples[0]
            );
        }
        for sample in &report.samples {
            for channel in sample.directional_albedo.to_array() {
                assert!(
                    (0.985..=1.01).contains(&channel),
                    "fuzz no-spec w={weight}: {sample:?}"
                );
            }
        }
        assert!(recip_err < 1e-6, "ab={ab:?} ba={ba:?}");
    }

    // With dielectric interface + thin film + fuzz (and varying diffuse/fuzz roughness)
    for weight in [0.0, 0.5, 1.0] {
        let bsdf = material(OpenPbrParams {
            base_color: [1.0; 3],
            specular_weight: 1.0,
            specular_ior: 1.5,
            specular_roughness: 0.0,
            fuzz_weight: 1.0,
            fuzz_roughness: 1.0,
            thin_film_weight: weight,
            thin_film_ior: 1.35,
            thin_film_thickness: 0.38,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &[0.0, 0.65, 1.3], 65_536, SEED).unwrap();
        let ab = bsdf.eval(a, b);
        let ba = bsdf.eval(b, a);
        let recip_err = (ab - ba)
            .to_array()
            .into_iter()
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        println!(
            "Fuzz with-film w={weight}: normal {:?}, excess {:.6}, recip_err {:.2e}",
            report.samples[0].directional_albedo.to_array(),
            report.max_excess,
            recip_err
        );
        assert!(report.conserves_energy(0.01), "{report:?}");
        for channel in report.samples[0].directional_albedo.to_array() {
            assert!(
                (channel - 1.0).abs() < 0.005,
                "fuzz with-film normal w={weight}: {:?}",
                report.samples[0]
            );
        }
        for sample in &report.samples {
            for channel in sample.directional_albedo.to_array() {
                assert!(
                    (0.985..=1.01).contains(&channel),
                    "fuzz with-film w={weight}: {sample:?}"
                );
            }
        }
        assert!(recip_err < 1e-6, "ab={ab:?} ba={ba:?}");
    }

    // Rough solid dielectric + thin film + fuzz (exterior reflection fuzz deficit return)
    let angle_30 = 30.0_f32.to_radians();
    for weight in [0.0_f32, 0.5, 1.0] {
        let bsdf = material(OpenPbrParams {
            base_color: [1.0; 3],
            specular_roughness: 0.8,
            fuzz_weight: 1.0,
            thin_film_weight: weight,
            thin_film_ior: 0.7,
            ..OpenPbrParams::default()
        });
        let report =
            white_furnace(&bsdf, &[0.0, angle_30, 60.0_f32.to_radians()], 262_144, 0).unwrap();
        let a30 = report.samples[1].directional_albedo.to_array();
        let se30 = report.samples[1].standard_error.to_array();
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([29, 30], i, 0);
            let wo = sphere(rng.next_2d());
            let wo = Vec3::new(wo.x, wo.y, wo.z.abs().max(1e-4)).normalize();
            let wi = sphere(rng.next_2d());
            let wi = Vec3::new(wi.x, wi.y, wi.z.abs().max(1e-4)).normalize();
            let fwd = bsdf.eval(wo, wi).to_array();
            let rev = bsdf.eval(wi, wo).to_array();
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(wo, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "Rough solid dielectric + thin film + fuzz (w={weight}): 30deg={a30:?} (SE {se30:?}), excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "w={weight}: {report:?}");
        for sample in &report.samples {
            for ch in sample.directional_albedo.to_array() {
                assert!(
                    (0.99..=1.01).contains(&ch),
                    "rough solid dielectric + fuzz w={weight} out of [0.99, 1.01]: {sample:?}"
                );
            }
        }
        assert!(max_recip < 1e-5, "w={weight} recip={max_recip}");
        assert!(max_pdf_err < 1e-5, "w={weight} pdf_err={max_pdf_err}");
    }

    // Thin-walled zero-coat vs tiny-coat continuity under fuzz for both diffuse and full subsurface
    for subsurface_weight in [0.0_f32, 1.0] {
        let mut front_albedos = Vec::new();
        let mut back_albedos = Vec::new();
        for coat_weight in [0.0_f32, 1e-5] {
            let bsdf = material(OpenPbrParams {
                geometry_thin_walled: true,
                base_color: [1.0; 3],
                subsurface_color: [1.0; 3],
                subsurface_weight,
                specular_roughness: 0.8,
                coat_weight,
                fuzz_weight: 1.0,
                fuzz_roughness: 0.9,
                thin_film_weight: 1.0,
                thin_film_ior: 2.4,
                ..OpenPbrParams::default()
            });
            let report = white_furnace(&bsdf, &[0.0, PI], 262_144, 0).unwrap();
            let a0 = report.samples[0].directional_albedo.to_array();
            let se0 = report.samples[0].standard_error.to_array();
            let a180 = report.samples[1].directional_albedo.to_array();
            let se180 = report.samples[1].standard_error.to_array();
            let mut max_recip = 0.0_f32;
            let mut max_pdf_err = 0.0_f32;
            for i in 0..2048_u32 {
                let mut rng = SobolSampler::new([31, 32], i, 0);
                let wo = sphere(rng.next_2d());
                let wi = sphere(rng.next_2d());
                let fwd = bsdf.eval(wo, wi).to_array();
                let rev = bsdf.eval(wi, wo).to_array();
                for c in 0..3 {
                    max_recip =
                        max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
                }
                if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                    && !sample.is_delta
                {
                    let pdf = bsdf.pdf(wo, sample.wi);
                    max_pdf_err =
                        max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
                }
            }
            println!(
                "Thin-walled zero-coat fuzz continuity (sub={subsurface_weight}, coat={coat_weight}): 0deg={a0:?} (SE {se0:?}), 180deg={a180:?} (SE {se180:?}), excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
                report.max_excess
            );
            assert!(
                report.conserves_energy(0.01),
                "sub={subsurface_weight}, coat={coat_weight}: {report:?}"
            );
            for ch in a0.into_iter().chain(a180) {
                assert!(
                    (0.99..=1.01).contains(&ch),
                    "sub={subsurface_weight}, coat={coat_weight} out of [0.99, 1.01]: 0deg={a0:?}, 180deg={a180:?}"
                );
            }
            assert!(
                max_recip < 1e-5,
                "sub={subsurface_weight}, coat={coat_weight} recip={max_recip}"
            );
            assert!(
                max_pdf_err < 1e-5,
                "sub={subsurface_weight}, coat={coat_weight} pdf_err={max_pdf_err}"
            );
            front_albedos.push(a0);
            back_albedos.push(a180);
        }
        for c in 0..3 {
            assert!(
                (front_albedos[0][c] - front_albedos[1][c]).abs() < 0.005,
                "sub={subsurface_weight} 0deg coat_weight=0 vs 1e-5 jump: {front_albedos:?}"
            );
            assert!(
                (back_albedos[0][c] - back_albedos[1][c]).abs() < 0.005,
                "sub={subsurface_weight} 180deg coat_weight=0 vs 1e-5 jump: {back_albedos:?}"
            );
        }
    }
}

#[test]
fn thin_film_anisotropic_glass_loss_sampling_variance_regression() {
    let bsdf = material(OpenPbrParams {
        base_weight: 0.0,
        transmission_weight: 1.0,
        specular_ior: 1.5,
        specular_roughness: 0.8,
        specular_roughness_anisotropy: 0.99,
        thin_film_weight: 1.0,
        thin_film_ior: 1.35,
        thin_film_thickness: 0.38,
        ..OpenPbrParams::default()
    });
    let angle_150 = 150.0_f32.to_radians();
    let report = white_furnace(&bsdf, &[angle_150], 8192, FURNACE_SEED).unwrap();
    let sample = &report.samples[0];
    let rgb = sample.directional_albedo.to_array();
    let se = sample.standard_error.to_array();
    println!(
        "Film aniso=0.99 r=0.8 150deg (8192 spp): RGB {rgb:?}, SE {se:?}, excess {:.6}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for (&mean, &err) in rgb.iter().zip(&se) {
        assert!((0.95..=1.01).contains(&mean), "{sample:?}");
        assert!(err < 0.02, "high standard error {err}: {sample:?}");
    }

    // Verify PDF consistency and adjoint reciprocity on the same material.
    let mut max_pdf_err = 0.0_f32;
    let mut max_recip_err = 0.0_f32;
    for i in 0..4096 {
        let mut rng = SobolSampler::new([0, 0], i, SEED);
        let wo = sphere(rng.next_2d());
        let wi = sphere(rng.next_2d());
        let forward = bsdf.eval_with_mode(wo, wi, TransportMode::Radiance);
        let reverse = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
        for (x, y) in forward.to_array().into_iter().zip(reverse.to_array()) {
            max_recip_err = max_recip_err.max((x - y).abs() / x.max(y).max(1.0));
        }
        if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d()) {
            assert!(!s.is_delta);
            let pdf = bsdf.pdf(wo, s.wi);
            max_pdf_err = max_pdf_err.max((s.pdf - pdf).abs() / s.pdf.max(pdf));
            assert_eq!(s.value, bsdf.eval(wo, s.wi));
        }
    }
    println!("Film aniso=0.99 glass: PDF err {max_pdf_err:.8}, adjoint err {max_recip_err:.8}");
    assert!(max_pdf_err < 1e-6);
    assert!(max_recip_err < 2e-4);

    // Also verify covered rough anisotropic conductor has low variance and unit furnace.
    let metal = material(OpenPbrParams {
        base_metalness: 1.0,
        base_color: [1.0; 3],
        specular_roughness: 0.8,
        specular_roughness_anisotropy: 0.99,
        thin_film_weight: 1.0,
        thin_film_ior: 1.35,
        thin_film_thickness: 0.38,
        ..OpenPbrParams::default()
    });
    let metal_report = white_furnace(&metal, &[0.0, 0.7, 1.3], 65_536, FURNACE_SEED).unwrap();
    println!(
        "Film aniso=0.99 metal (65536 spp): albedos {:?}, SE {:?}, excess {:.6}",
        albedos(&metal_report),
        metal_report
            .samples
            .iter()
            .map(|s| s.standard_error.to_array()[0])
            .collect::<Vec<_>>(),
        metal_report.max_excess
    );
    for s in &metal_report.samples {
        for err in s.standard_error.to_array() {
            assert!(err < 0.01, "high metal SE: {s:?}");
        }
    }
    assert!(metal_report.conserves_energy(0.01), "{metal_report:?}");
}

#[test]
fn fuzz_rough_metallic_white_furnace_and_reciprocity() {
    let a = Vec3::new(0.98, 0.0, 0.199).normalize();
    let b = Vec3::Z;
    for anisotropy in [0.0, 0.85] {
        for weight in [0.0, 0.5, 1.0] {
            let bsdf = material(OpenPbrParams {
                base_color: [1.0; 3],
                base_metalness: 1.0,
                specular_roughness: 1.0,
                specular_roughness_anisotropy: anisotropy,
                fuzz_weight: 1.0,
                fuzz_roughness: 1.0,
                thin_film_weight: weight,
                thin_film_ior: 1.35,
                thin_film_thickness: 0.38,
                ..OpenPbrParams::default()
            });
            let spp = if anisotropy == 0.0 { 131_072 } else { 65_536 };
            let report = white_furnace(&bsdf, &[0.0, 0.65, 1.3], spp, SEED).unwrap();
            let ab = bsdf.eval(a, b);
            let ba = bsdf.eval(b, a);
            let mut recip_err = (ab - ba)
                .to_array()
                .into_iter()
                .map(f32::abs)
                .fold(0.0_f32, f32::max);
            let mut pdf_err = 0.0_f32;
            for i in 0..2048 {
                let mut rng = SobolSampler::new([0, 0], i, SEED);
                let wo = sphere(rng.next_2d());
                let wi = sphere(rng.next_2d());
                let f1 = bsdf.eval(wo, wi);
                let f2 = bsdf.eval(wi, wo);
                for (x, y) in f1.to_array().into_iter().zip(f2.to_array()) {
                    recip_err = recip_err.max((x - y).abs() / x.max(y).max(1.0));
                }
                if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                    && !s.is_delta
                {
                    let pdf = bsdf.pdf(wo, s.wi);
                    pdf_err = pdf_err.max((s.pdf - pdf).abs() / s.pdf.max(pdf));
                    assert_eq!(s.value, bsdf.eval(wo, s.wi));
                }
            }
            println!(
                "Fuzz rough metal a={anisotropy} w={weight}: normal {:?} (SE {:.5}), albedos {:?}, excess {:.6}, recip_err {:.2e}, pdf_err {:.2e}",
                report.samples[0].directional_albedo.to_array(),
                report.samples[0].standard_error.to_array()[0],
                albedos(&report),
                report.max_excess,
                recip_err,
                pdf_err
            );
            assert!(report.conserves_energy(0.01), "{report:?}");
            for channel in report.samples[0].directional_albedo.to_array() {
                assert!(
                    (0.99..=1.01).contains(&channel),
                    "fuzz metal normal a={anisotropy} w={weight}: {:?}",
                    report.samples[0]
                );
            }
            for sample in &report.samples {
                for channel in sample.directional_albedo.to_array() {
                    assert!(
                        (0.985..=1.01).contains(&channel),
                        "fuzz metal a={anisotropy} w={weight}: {sample:?}"
                    );
                }
            }
            assert!(recip_err < 1e-6, "recip_err={recip_err}");
            assert!(pdf_err < 1e-6, "pdf_err={pdf_err}");
        }
    }
}

#[test]
fn thin_film_transmission_weight_is_continuous() {
    let angles = [0.0, 100.0_f32.to_radians()];
    // Exact repro: black transmission_color, base_weight = 0, roughness = 1, thin_film_weight = 1.
    let black_base = OpenPbrParams {
        base_weight: 0.0,
        specular_roughness: 1.0,
        specular_ior: 1.5,
        thin_film_weight: 1.0,
        thin_film_ior: 1.35,
        thin_film_thickness: 0.38,
        transmission_color: [0.0; 3],
        ..OpenPbrParams::default()
    };
    let mut black_results = Vec::new();
    for tw in [0.0, 1e-6, 0.5, 1.0] {
        let bsdf = material(OpenPbrParams {
            transmission_weight: tw,
            ..black_base.clone()
        });
        let report = white_furnace(&bsdf, &angles, 65_536, SEED).unwrap();
        let a0 = report.samples[0].directional_albedo.to_array()[0];
        let a100 = report.samples[1].directional_albedo.to_array()[0];
        println!(
            "Black trans film tw={tw}: 0deg={a0:.6}, 100deg={a100:.6}, excess {:.6}",
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "{report:?}");
        black_results.push((a0, a100));
    }
    for &(a0, a100) in &black_results[1..] {
        assert!((a0 - black_results[0].0).abs() < 1e-5, "{black_results:?}");
        assert!(
            (a100 - black_results[0].1).abs() < 1e-5,
            "{black_results:?}"
        );
    }

    // White transmission + white base across transmission_weight = 0, 1e-6, 0.5, 1.0.
    let white_base = OpenPbrParams {
        base_color: [1.0; 3],
        base_weight: 1.0,
        specular_roughness: 1.0,
        specular_ior: 1.5,
        thin_film_weight: 1.0,
        thin_film_ior: 1.35,
        thin_film_thickness: 0.38,
        transmission_color: [1.0; 3],
        ..OpenPbrParams::default()
    };
    for tw in [0.0, 1e-6, 0.5, 1.0] {
        let bsdf = material(OpenPbrParams {
            transmission_weight: tw,
            ..white_base.clone()
        });
        let report = white_furnace(&bsdf, &angles, 65_536, SEED).unwrap();
        let mut max_pdf_err = 0.0_f32;
        let mut max_recip_err = 0.0_f32;
        for i in 0..2048 {
            let mut rng = SobolSampler::new([0, 0], i, SEED);
            let wo = sphere(rng.next_2d());
            let wi = sphere(rng.next_2d());
            let fwd = bsdf.eval_with_mode(wo, wi, TransportMode::Radiance);
            let rev = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
            for (x, y) in fwd.to_array().into_iter().zip(rev.to_array()) {
                max_recip_err = max_recip_err.max((x - y).abs() / x.max(y).max(1.0));
            }
            if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !s.is_delta
            {
                let pdf = bsdf.pdf(wo, s.wi);
                max_pdf_err = max_pdf_err.max((s.pdf - pdf).abs() / s.pdf.max(pdf));
                assert_eq!(s.value, bsdf.eval(wo, s.wi));
            }
        }
        println!(
            "White trans film tw={tw}: albedos {:?}, excess {:.6}, pdf_err {:.2e}, adjoint_err {:.2e}",
            albedos(&report),
            report.max_excess,
            max_pdf_err,
            max_recip_err
        );
        assert!(report.conserves_energy(0.01), "{report:?}");
        assert!(max_pdf_err < 1e-6);
        assert!(max_recip_err < 2e-4);
    }
}

#[test]
fn thin_film_near_matched_anisotropic_glass_variance_regression() {
    let bsdf = material(OpenPbrParams {
        base_weight: 0.0,
        transmission_weight: 1.0,
        specular_ior: 1.01,
        specular_roughness: 0.1,
        specular_roughness_anisotropy: 0.99,
        thin_film_weight: 1.0,
        thin_film_ior: 1.35,
        thin_film_thickness: 0.38,
        ..OpenPbrParams::default()
    });
    let angle_80 = 80.0_f32.to_radians();
    let report = white_furnace(&bsdf, &[angle_80], 8192, FURNACE_SEED).unwrap();
    let sample = &report.samples[0];
    let rgb = sample.directional_albedo.to_array();
    let se = sample.standard_error.to_array();

    let mut max_pdf_err = 0.0_f32;
    let mut max_recip_err = 0.0_f32;
    for i in 0..4096 {
        let mut rng = SobolSampler::new([0, 0], i, SEED);
        let wo = sphere(rng.next_2d());
        let wi = sphere(rng.next_2d());
        let fwd = bsdf.eval_with_mode(wo, wi, TransportMode::Radiance);
        let rev = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
        for (x, y) in fwd.to_array().into_iter().zip(rev.to_array()) {
            max_recip_err = max_recip_err.max((x - y).abs() / x.max(y).max(1.0));
        }
        if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
            && !s.is_delta
        {
            let pdf = bsdf.pdf(wo, s.wi);
            max_pdf_err = max_pdf_err.max((s.pdf - pdf).abs() / s.pdf.max(pdf));
            assert_eq!(s.value, bsdf.eval(wo, s.wi));
        }
    }
    println!(
        "Near-matched film glass ior=1.01 film=1.35 r=0.1 a=0.99 80deg (8192 spp): RGB {rgb:?}, SE {se:?}, excess {:.6}, pdf_err {max_pdf_err:.2e}, adjoint_err {max_recip_err:.2e}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for (&mean, &err) in rgb.iter().zip(&se) {
        assert!((0.97..=1.01).contains(&mean), "{sample:?}");
        assert!(err < 0.015, "high SE {err}: {sample:?}");
    }
    assert!(max_pdf_err < 1e-6);
    assert!(max_recip_err < 2e-4);
}

#[test]
fn thin_walled_rough_transmission_restores_multiscatter_energy() {
    let angle_60 = 60.0_f32.to_radians();
    for weight in [0.0, 0.5, 1.0] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            base_color: [1.0; 3],
            base_weight: 0.0,
            transmission_weight: 1.0,
            specular_ior: 1.5,
            specular_roughness: 1.0,
            thin_film_weight: weight,
            thin_film_ior: 1.35,
            thin_film_thickness: 0.38,
            ..OpenPbrParams::default()
        });
        let report =
            white_furnace(&bsdf, &[0.0, angle_60, PI - angle_60, PI], 65_536, SEED).unwrap();
        let at_60 = report.samples[1].directional_albedo.to_array();
        let mut max_pdf_err = 0.0_f32;
        let mut max_recip_err = 0.0_f32;
        for i in 0..2048 {
            let mut rng = SobolSampler::new([0, 0], i, SEED);
            let wo = sphere(rng.next_2d());
            let wi = sphere(rng.next_2d());
            let fwd = bsdf.eval(wo, wi);
            let rev = bsdf.eval(wi, wo);
            for (x, y) in fwd.to_array().into_iter().zip(rev.to_array()) {
                max_recip_err = max_recip_err.max((x - y).abs() / x.max(y).max(1.0));
            }
            if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !s.is_delta
            {
                let pdf = bsdf.pdf(wo, s.wi);
                max_pdf_err = max_pdf_err.max((s.pdf - pdf).abs() / s.pdf.max(pdf));
                assert_eq!(s.value, bsdf.eval(wo, s.wi));
            }
        }
        println!(
            "Thin-walled rough trans w={weight}: 60deg {at_60:?}, albedos {:?}, excess {:.6}, pdf_err {max_pdf_err:.2e}, recip_err {max_recip_err:.2e}",
            albedos(&report),
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "{report:?}");
        for channel in at_60 {
            assert!(
                (0.97..=1.01).contains(&channel),
                "thin-walled 60deg w={weight}: {:?}",
                report.samples[1]
            );
        }
        assert!(max_pdf_err < 1e-6);
        assert!(max_recip_err < 1e-6);
    }
}

#[test]
fn thin_walled_low_ior_full_film_restores_guarded_residual() {
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        base_color: [1.0; 3],
        base_weight: 0.0,
        transmission_weight: 1.0,
        specular_ior: 1.1,
        specular_roughness: 1.0,
        thin_film_weight: 1.0,
        thin_film_ior: 1.35,
        thin_film_thickness: 0.38,
        ..OpenPbrParams::default()
    });
    let angles = [60.0_f32.to_radians(), 80.0_f32.to_radians()];
    let report = white_furnace(&bsdf, &angles, 262_144, 0).unwrap();
    let at_60 = report.samples[0].directional_albedo.to_array();
    let at_80 = report.samples[1].directional_albedo.to_array();
    let mut max_pdf_err = 0.0_f32;
    let mut max_recip_err = 0.0_f32;
    for i in 0..4096 {
        let mut rng = SobolSampler::new([0, 0], i, SEED);
        let wo = sphere(rng.next_2d());
        let wi = sphere(rng.next_2d());
        let fwd = bsdf.eval(wo, wi);
        let rev = bsdf.eval(wi, wo);
        for (x, y) in fwd.to_array().into_iter().zip(rev.to_array()) {
            max_recip_err = max_recip_err.max((x - y).abs() / x.max(y).max(1.0));
        }
        if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
            && !s.is_delta
        {
            let pdf = bsdf.pdf(wo, s.wi);
            max_pdf_err = max_pdf_err.max((s.pdf - pdf).abs() / s.pdf.max(pdf));
            assert_eq!(s.value, bsdf.eval(wo, s.wi));
        }
    }
    println!(
        "Thin-walled ior=1.1 full film (262144 spp, seed 0): 60deg {at_60:?}, 80deg {at_80:?}, excess {:.6}, pdf_err {max_pdf_err:.2e}, recip_err {max_recip_err:.2e}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for channel in at_60.into_iter().chain(at_80) {
        assert!((0.98..=1.01).contains(&channel), "{report:?}");
    }
    assert!(max_pdf_err < 1e-6);
    assert!(max_recip_err < 1e-6);
}

#[test]
fn thin_film_coated_transmission_weight_is_continuous() {
    let angles = [0.0, 100.0_f32.to_radians()];
    let base = OpenPbrParams {
        base_weight: 0.0,
        specular_roughness: 1.0,
        specular_ior: 1.5,
        thin_film_weight: 1.0,
        thin_film_ior: 1.35,
        thin_film_thickness: 0.38,
        transmission_color: [0.0; 3],
        coat_weight: 1.0,
        coat_ior: 1.5,
        coat_darkening: 0.0,
        ..OpenPbrParams::default()
    };
    let mut results = Vec::new();
    for tw in [0.0, 1e-6, 0.5, 1.0] {
        let bsdf = material(OpenPbrParams {
            transmission_weight: tw,
            ..base.clone()
        });
        let report = white_furnace(&bsdf, &angles, 131_072, 0).unwrap();
        let a0 = report.samples[0].directional_albedo.to_array()[0];
        let a100 = report.samples[1].directional_albedo.to_array()[0];
        println!(
            "Coated black trans film tw={tw}: 0deg={a0:.6}, 100deg={a100:.6}, excess {:.6}",
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "{report:?}");
        results.push((a0, a100));
    }
    for &(a0, a100) in &results[1..] {
        assert!((a0 - results[0].0).abs() < 1e-5, "{results:?}");
        assert!((a100 - results[0].1).abs() < 1e-5, "{results:?}");
    }
}

#[test]
fn metallic_coat_darkening_respects_metal_weight_when_specular_zero() {
    for thin_film_weight in [0.0, 1.0] {
        let base = OpenPbrParams {
            geometry_thin_walled: true,
            coat_weight: 1.0,
            coat_darkening: 1.0,
            base_metalness: 0.5,
            specular_weight: 0.0,
            subsurface_weight: 1.0,
            subsurface_color: [1.0; 3],
            thin_film_weight,
            thin_film_ior: 1.35,
            thin_film_thickness: 0.38,
            ..OpenPbrParams::default()
        };
        let black = material(OpenPbrParams {
            base_color: [0.0; 3],
            ..base.clone()
        });
        let white = material(OpenPbrParams {
            base_color: [1.0; 3],
            ..base
        });
        let r_black = white_furnace(&black, &[0.0], 131_072, 0).unwrap();
        let r_white = white_furnace(&white, &[0.0], 131_072, 0).unwrap();
        let a_black = r_black.samples[0].directional_albedo.to_array();
        let a_white = r_white.samples[0].directional_albedo.to_array();
        println!(
            "Coated subsurface spec=0 film={thin_film_weight}: black base {a_black:?}, white base {a_white:?}"
        );
        assert_eq!(a_black, a_white);
        for wi in [Vec3::Z, -Vec3::Z, Vec3::new(0.6, 0.0, 0.8).normalize()] {
            assert_eq!(black.eval(Vec3::Z, wi), white.eval(Vec3::Z, wi));
        }
    }
}

#[test]
fn thin_film_matched_delta_80deg_furnace_and_reciprocity() {
    let angles = [80.0_f32.to_radians(), 100.0_f32.to_radians()];
    for sheet in [false, true] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: sheet,
            specular_ior: 1.0,
            thin_film_weight: 1.0,
            thin_film_ior: 2.2,
            thin_film_thickness: 0.125,
            ..glass(0.6)
        });
        let report = white_furnace(&bsdf, &angles, 262_144, 0).unwrap();
        let a80 = report.samples[0].directional_albedo.to_array();
        let a100 = report.samples[1].directional_albedo.to_array();
        let se80 = report.samples[0].standard_error.to_array();
        let w_front = delta_events(&bsdf, angles[0])
            .into_iter()
            .find(|e| e.lobe == LobeKind::DielectricTransmission)
            .unwrap()
            .weight;
        let w_back = delta_events(&bsdf, angles[1])
            .into_iter()
            .find(|e| e.lobe == LobeKind::DielectricTransmission)
            .unwrap()
            .weight;
        let delta_recip = (w_front - w_back)
            .to_array()
            .into_iter()
            .fold(0.0_f32, |m, v| m.max(v.abs()));
        let mut max_pdf_err = 0.0_f32;
        let wo = angle(angles[0]);
        for i in 0..4096_u32 {
            let mut rng = SobolSampler::new([1, 2], i, 0);
            if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !s.is_delta
            {
                max_pdf_err = max_pdf_err.max((s.pdf - bsdf.pdf(wo, s.wi)).abs());
            }
        }
        println!(
            "Matched delta film 80deg sheet={sheet}: 80deg={a80:?} (SE {se80:?}), 100deg={a100:?}, excess={:.6}, delta_recip={delta_recip:.8}, pdf_err={max_pdf_err:.8}",
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "{report:?}");
        for c in 0..3 {
            assert!(a80[c] >= 0.985, "sheet={sheet} a80={a80:?}");
            assert!(a100[c] >= 0.985, "sheet={sheet} a100={a100:?}");
        }
        assert!(delta_recip < 2e-6, "delta_recip={delta_recip}");
        assert!(max_pdf_err < 1e-5, "max_pdf_err={max_pdf_err}");
    }
}

#[test]
fn thin_sheet_near_matched_anisotropic_residual_variance() {
    let theta = 80.0_f32.to_radians();
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        specular_ior: 1.000_001,
        specular_roughness: 0.6,
        specular_roughness_anisotropy: 0.9,
        thin_film_weight: 1.0,
        thin_film_ior: 2.2,
        thin_film_thickness: 0.125,
        ..glass(0.6)
    });
    let report = white_furnace(&bsdf, &[theta], 8192, 0).unwrap();
    let mean = report.samples[0].directional_albedo.to_array();
    let se = report.samples[0].standard_error.to_array();
    let wo = angle(theta);
    let mut max_pdf_err = 0.0_f32;
    for i in 0..4096_u32 {
        let mut rng = SobolSampler::new([3, 4], i, 0);
        if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
            && !s.is_delta
        {
            max_pdf_err = max_pdf_err.max((s.pdf - bsdf.pdf(wo, s.wi)).abs());
        }
    }
    println!(
        "Near-matched anisotropic thin sheet 80deg: mean={mean:?}, SE={se:?}, excess={:.6}, pdf_err={max_pdf_err:.8}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for c in 0..3 {
        assert!(mean[c] >= 0.97, "mean={mean:?}");
        assert!(se[c] < 0.02, "se={se:?}");
    }
    assert!(max_pdf_err < 1e-5, "max_pdf_err={max_pdf_err}");
}

#[test]
fn thin_sheet_partial_transmission_weight_budgets_opaque_and_sheet_separately() {
    let angles = [0.0, 60.0_f32.to_radians(), 120.0_f32.to_radians(), PI];
    for roughness in [0.0_f32, 0.6] {
        for thin_film_weight in [0.0_f32, 1.0] {
            let bsdf = material(OpenPbrParams {
                geometry_thin_walled: true,
                base_color: [1.0; 3],
                base_weight: 1.0,
                specular_ior: 1.5,
                specular_roughness: roughness,
                transmission_weight: 0.5,
                transmission_color: [1.0; 3],
                thin_film_weight,
                thin_film_ior: 1.35,
                thin_film_thickness: 0.38,
                ..OpenPbrParams::default()
            });
            let report = white_furnace(&bsdf, &angles, 262_144, 0).unwrap();
            let albedos: Vec<_> = report
                .samples
                .iter()
                .map(|s| s.directional_albedo.to_array())
                .collect();
            let mut max_recip = 0.0_f32;
            let mut max_pdf_err = 0.0_f32;
            let pairs = [
                (
                    Vec3::new(0.4, 0.2, 0.89).normalize(),
                    Vec3::new(-0.3, 0.5, 0.81).normalize(),
                ),
                (
                    Vec3::new(0.4, 0.2, 0.89).normalize(),
                    Vec3::new(-0.3, 0.5, -0.81).normalize(),
                ),
            ];
            for (wo, wi) in pairs {
                let fwd = bsdf.eval_with_mode(wo, wi, TransportMode::Importance);
                let rev = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
                for d in (fwd - rev).to_array() {
                    max_recip = max_recip.max(d.abs());
                }
            }
            for i in 0..4096_u32 {
                let mut rng = SobolSampler::new([5, 6], i, 0);
                let wo = angle(60.0_f32.to_radians());
                if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                    && !s.is_delta
                {
                    max_pdf_err = max_pdf_err.max((s.pdf - bsdf.pdf(wo, s.wi)).abs());
                }
            }
            println!(
                "Partial thin-sheet tw=0.5 r={roughness} film={thin_film_weight}: albedos={albedos:?}, excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
                report.max_excess
            );
            assert!(report.conserves_energy(0.01), "{report:?}");
            for a in &albedos {
                for &ch in a {
                    assert!(
                        ch >= 0.99,
                        "r={roughness} film={thin_film_weight} albedos={albedos:?}"
                    );
                }
            }
            assert!(max_recip < 1e-5, "max_recip={max_recip}");
            assert!(max_pdf_err < 1e-5, "max_pdf_err={max_pdf_err}");
        }
    }
}

#[test]
fn coated_bare_and_partial_film_transmission_weight_is_continuous() {
    let angles = [0.0, 100.0_f32.to_radians()];
    for roughness in [0.0_f32, 1.0] {
        for thin_film_weight in [0.0_f32, 0.5, 1.0] {
            let base = OpenPbrParams {
                base_weight: 0.0,
                specular_roughness: roughness,
                specular_ior: 1.5,
                thin_film_weight,
                thin_film_ior: 1.35,
                thin_film_thickness: 0.38,
                transmission_color: [0.0; 3],
                coat_weight: 1.0,
                coat_ior: 1.5,
                coat_darkening: 0.0,
                ..OpenPbrParams::default()
            };
            let mut prev: Option<(f32, f32)> = None;
            for tw in [0.0_f32, 1e-6] {
                let bsdf = material(OpenPbrParams {
                    transmission_weight: tw,
                    ..base.clone()
                });
                let report = white_furnace(&bsdf, &angles, 131_072, 0).unwrap();
                let a0 = report.samples[0].directional_albedo.to_array()[0];
                let a100 = report.samples[1].directional_albedo.to_array()[0];
                println!(
                    "Coated transmission continuity r={roughness} film={thin_film_weight} tw={tw}: 0deg={a0:.6}, 100deg={a100:.6}, excess={:.6}",
                    report.max_excess
                );
                assert!(report.conserves_energy(0.01), "{report:?}");
                if let Some((p0, p100)) = prev {
                    assert!(
                        (a0 - p0).abs() < 1e-5,
                        "jump at 0deg r={roughness} film={thin_film_weight}: {p0} -> {a0}"
                    );
                    assert!(
                        (a100 - p100).abs() < 1e-5,
                        "jump at 100deg r={roughness} film={thin_film_weight}: {p100} -> {a100}"
                    );
                }
                prev = Some((a0, a100));
            }
        }
    }
}

#[test]
fn coated_thin_sheet_cavity_interreflections_smooth_and_rough() {
    let angles = [
        0.0,
        60.0_f32.to_radians(),
        80.0_f32.to_radians(),
        120.0_f32.to_radians(),
        PI,
    ];
    let smooth_sheet = material(OpenPbrParams {
        geometry_thin_walled: true,
        base_color: [1.0; 3],
        transmission_weight: 1.0,
        transmission_color: [1.0; 3],
        thin_film_weight: 1.0,
        thin_film_ior: 1.35,
        thin_film_thickness: 0.38,
        coat_weight: 1.0,
        coat_roughness: 0.0,
        coat_ior: 1.5,
        coat_darkening: 0.0,
        specular_ior: 1.5,
        specular_roughness: 0.0,
        ..OpenPbrParams::default()
    });
    let smooth_report = white_furnace(&smooth_sheet, &angles, 262_144, 0).unwrap();
    let smooth_albedos: Vec<_> = smooth_report
        .samples
        .iter()
        .map(|s| s.directional_albedo.to_array())
        .collect();
    println!(
        "Smooth coated full-film thin sheet: albedos={smooth_albedos:?}, excess={:.6}",
        smooth_report.max_excess
    );
    assert!(smooth_report.conserves_energy(0.01), "{smooth_report:?}");
    for a in &smooth_albedos {
        for &ch in a {
            assert!(
                (ch - 1.0).abs() < 0.005,
                "smooth coated sheet albedo={smooth_albedos:?}"
            );
        }
    }

    for (label, coat_r, spec_r, tw, film_w) in [
        ("rough_full_film_t1", 0.25_f32, 0.5_f32, 1.0_f32, 1.0_f32),
        ("rough_bare_t1", 0.25, 0.5, 1.0, 0.0),
        ("rough_full_film_t05", 0.25, 0.5, 0.5, 1.0),
    ] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            base_color: [1.0; 3],
            base_weight: 1.0,
            transmission_weight: tw,
            transmission_color: [1.0; 3],
            thin_film_weight: film_w,
            thin_film_ior: 1.35,
            thin_film_thickness: 0.38,
            coat_weight: 1.0,
            coat_roughness: coat_r,
            coat_ior: 1.5,
            coat_darkening: 0.0,
            specular_ior: 1.5,
            specular_roughness: spec_r,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &angles, 131_072, 0).unwrap();
        let albedos: Vec<_> = report
            .samples
            .iter()
            .map(|s| s.directional_albedo.to_array())
            .collect();
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for (wo, wi) in [
            (
                Vec3::new(0.45, 0.2, 0.87).normalize(),
                Vec3::new(-0.35, 0.5, 0.79).normalize(),
            ),
            (
                Vec3::new(0.45, 0.2, 0.87).normalize(),
                Vec3::new(-0.35, 0.5, -0.79).normalize(),
            ),
        ] {
            let fwd = bsdf.eval_with_mode(wo, wi, TransportMode::Importance);
            let rev = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
            for d in (fwd - rev).to_array() {
                max_recip = max_recip.max(d.abs());
            }
        }
        for i in 0..4096_u32 {
            let mut rng = SobolSampler::new([7, 8], i, 0);
            let wo = angle(60.0_f32.to_radians());
            if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !s.is_delta
            {
                max_pdf_err = max_pdf_err.max((s.pdf - bsdf.pdf(wo, s.wi)).abs());
            }
        }
        println!(
            "Rough coated thin sheet {label}: albedos={albedos:?}, excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "{label}: {report:?}");
        for a in &albedos {
            for &ch in a {
                assert!(ch >= 0.97, "{label}: albedos={albedos:?}");
            }
        }
        assert!(max_recip < 1e-5, "{label}: max_recip={max_recip}");
        assert!(max_pdf_err < 1e-5, "{label}: max_pdf_err={max_pdf_err}");
    }
}

#[test]
fn thin_sheet_subnormal_subsurface_color_preserves_support() {
    let tiny = f32::from_bits(1);
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        base_weight: 0.0,
        specular_ior: 1.0,
        subsurface_weight: 0.25,
        subsurface_color: [tiny; 3],
        ..OpenPbrParams::default()
    });
    let wo = Vec3::Z;
    let wi_refl = Vec3::new(0.3, 0.4, 0.866).normalize();
    let wi_trans = Vec3::new(0.3, 0.4, -0.866).normalize();
    let refl = bsdf.eval(wo, wi_refl).to_array();
    let trans = bsdf.eval(wo, wi_trans).to_array();
    let pdf_refl = bsdf.pdf(wo, wi_refl);
    let pdf_trans = bsdf.pdf(wo, wi_trans);
    println!(
        "Subnormal thin-sheet subsurface: refl={refl:?} (pdf={pdf_refl:.6}), trans={trans:?} (pdf={pdf_trans:.6})"
    );
    for c in 0..3 {
        assert!(refl[c] > 0.0, "refl={refl:?}");
        assert!(trans[c] > 0.0, "trans={trans:?}");
    }
    assert!(pdf_refl > 0.0);
    assert!(pdf_trans > 0.0);
}

#[test]
fn coated_thin_sheet_tir_prevents_cavity_leak() {
    let angles = [
        0.0,
        55.0_f32.to_radians(),
        60.0_f32.to_radians(),
        120.0_f32.to_radians(),
    ];
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        coat_weight: 1.0,
        coat_roughness: 0.0,
        coat_darkening: 0.0,
        coat_ior: 0.866_02,
        specular_ior: 1.0,
        ..glass(0.3)
    });
    let report = white_furnace(&bsdf, &angles, 262_144, 0).unwrap();
    let a60 = report.samples[2].directional_albedo.to_array();
    let se60 = report.samples[2].standard_error.to_array();
    let albedos: Vec<_> = report
        .samples
        .iter()
        .map(|s| s.directional_albedo.to_array())
        .collect();
    let mut max_recip = 0.0_f32;
    let mut max_pdf_err = 0.0_f32;
    for (wo, wi) in [
        (angle(55.0_f32.to_radians()), angle(60.0_f32.to_radians())),
        (
            Vec3::new(0.4, 0.2, 0.89).normalize(),
            Vec3::new(-0.3, 0.5, -0.81).normalize(),
        ),
    ] {
        let fwd = bsdf.eval_with_mode(wo, wi, TransportMode::Importance);
        let rev = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
        for d in (fwd - rev).to_array() {
            max_recip = max_recip.max(d.abs());
        }
    }
    for theta in [55.0_f32.to_radians(), 60.0_f32.to_radians()] {
        let wo = angle(theta);
        for i in 0..4096_u32 {
            let mut rng = SobolSampler::new([9, 10], i, 0);
            if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !s.is_delta
            {
                max_pdf_err = max_pdf_err.max((s.pdf - bsdf.pdf(wo, s.wi)).abs());
            }
        }
    }
    println!(
        "Coated thin sheet TIR (coat_ior=0.86602): 60deg={a60:?} (SE {se60:?}), all={albedos:?}, excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for ch in a60 {
        assert!((ch - 1.0).abs() < 0.005, "a60={a60:?}");
    }
    assert!(max_recip < 1e-5, "max_recip={max_recip}");
    assert!(max_pdf_err < 1e-5, "max_pdf_err={max_pdf_err}");
}

#[test]
fn coated_thin_sheet_high_anisotropy_cavity_conserves_energy() {
    let angles = [0.0, 60.0_f32.to_radians(), PI];
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        coat_weight: 1.0,
        coat_roughness: 0.0,
        coat_darkening: 0.0,
        coat_ior: 2.5,
        specular_ior: 1.5,
        specular_roughness_anisotropy: 1.0,
        ..glass(0.55)
    });
    let report = white_furnace(&bsdf, &angles, 262_144, 0).unwrap();
    let a0 = report.samples[0].directional_albedo.to_array();
    let se0 = report.samples[0].standard_error.to_array();
    let albedos: Vec<_> = report
        .samples
        .iter()
        .map(|s| s.directional_albedo.to_array())
        .collect();
    let mut max_recip = 0.0_f32;
    let mut max_pdf_err = 0.0_f32;
    for (wo, wi) in [
        (
            Vec3::new(0.45, 0.2, 0.87).normalize(),
            Vec3::new(-0.35, 0.5, 0.79).normalize(),
        ),
        (
            Vec3::new(0.45, 0.2, 0.87).normalize(),
            Vec3::new(-0.35, 0.5, -0.79).normalize(),
        ),
    ] {
        let fwd = bsdf.eval_with_mode(wo, wi, TransportMode::Importance);
        let rev = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
        for d in (fwd - rev).to_array() {
            max_recip = max_recip.max(d.abs());
        }
    }
    let wo = Vec3::Z;
    for i in 0..4096_u32 {
        let mut rng = SobolSampler::new([11, 12], i, 0);
        if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
            && !s.is_delta
        {
            max_pdf_err = max_pdf_err.max((s.pdf - bsdf.pdf(wo, s.wi)).abs());
        }
    }
    println!(
        "Coated anisotropic thin sheet (coat_ior=2.5, aniso=1.0): 0deg={a0:?} (SE {se0:?}), all={albedos:?}, excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for a in &albedos {
        for &ch in a {
            assert!(ch >= 0.98, "albedos={albedos:?}");
        }
    }
    assert!(max_recip < 1e-5, "max_recip={max_recip}");
    assert!(max_pdf_err < 1e-5, "max_pdf_err={max_pdf_err}");
}

#[test]
fn rough_thin_sheet_with_fuzz_preserves_two_sided_energy_and_reciprocity() {
    let angles = [0.0, 30.0_f32.to_radians(), 150.0_f32.to_radians(), PI];
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        fuzz_weight: 1.0,
        ..glass(0.8)
    });
    let report = white_furnace(&bsdf, &angles, 262_144, 0).unwrap();
    let a30 = report.samples[1].directional_albedo.to_array();
    let se30 = report.samples[1].standard_error.to_array();
    let a150 = report.samples[2].directional_albedo.to_array();
    let albedos: Vec<_> = report
        .samples
        .iter()
        .map(|s| s.directional_albedo.to_array())
        .collect();
    let mut max_recip = 0.0_f32;
    let mut max_pdf_err = 0.0_f32;
    for (wo, wi) in [
        (
            Vec3::new(0.5, 0.0, 0.866_025_4).normalize(),
            Vec3::new(-0.2, 0.8, 0.565_685_4).normalize(),
        ),
        (
            Vec3::new(0.5, 0.0, 0.866_025_4).normalize(),
            Vec3::new(-0.2, 0.8, -0.565_685_4).normalize(),
        ),
        (
            Vec3::new(0.95, 0.0, 0.312_249_9).normalize(),
            Vec3::new(0.0, 0.0, -1.0),
        ),
    ] {
        let fwd = bsdf.eval_with_mode(wo, wi, TransportMode::Importance);
        let rev = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
        for d in (fwd - rev).to_array() {
            max_recip = max_recip.max(d.abs());
        }
    }
    let wo = angle(30.0_f32.to_radians());
    for i in 0..4096_u32 {
        let mut rng = SobolSampler::new([13, 14], i, 0);
        if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
            && !s.is_delta
        {
            max_pdf_err = max_pdf_err.max((s.pdf - bsdf.pdf(wo, s.wi)).abs());
        }
    }
    println!(
        "Rough thin sheet with fuzz (r=0.8): 30deg={a30:?} (SE {se30:?}), 150deg={a150:?}, all={albedos:?}, excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for a in &albedos {
        for &ch in a {
            assert!(ch >= 0.985, "albedos={albedos:?}");
        }
    }
    assert!(max_recip < 1e-5, "max_recip={max_recip}");
    assert!(max_pdf_err < 1e-5, "max_pdf_err={max_pdf_err}");
}

#[test]
fn thin_film_matched_conductor_is_continuous_at_unit_ior() {
    let theta = 80.0_f32.to_radians();
    let mut albedos = Vec::new();
    for film_ior in [1.0_f32, 1.000_001] {
        let bsdf = material(OpenPbrParams {
            base_metalness: 1.0,
            base_color: [0.9; 3],
            thin_film_weight: 1.0,
            thin_film_ior: film_ior,
            thin_film_thickness: 0.38,
            specular_roughness: 0.0,
            ..OpenPbrParams::default()
        });
        let w = delta_events(&bsdf, theta)
            .into_iter()
            .find(|e| e.lobe == LobeKind::Metallic)
            .unwrap()
            .weight
            .to_array();
        println!("Matched conductor film_ior={film_ior} at 80deg: RGB={w:?}");
        albedos.push(w);
    }
    for c in 0..3 {
        assert!(
            (albedos[0][c] - albedos[1][c]).abs() < 1e-4,
            "conductor jump at unit film IOR: {albedos:?}"
        );
    }
}

#[test]
fn thin_film_coated_glass_is_continuous_at_matched_coat_ior() {
    let theta = 80.0_f32.to_radians();
    let mut trans_lobes = Vec::new();
    let mut totals = Vec::new();
    for film_ior in [1.499_999_f32, 1.5, 1.500_001] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            coat_weight: 1.0,
            coat_roughness: 0.0,
            coat_darkening: 0.0,
            coat_ior: 1.5,
            specular_ior: 1.5,
            thin_film_weight: 1.0,
            thin_film_ior: film_ior,
            thin_film_thickness: 0.38,
            ..glass(0.0)
        });
        let report = white_furnace(&bsdf, &[theta], 65_536, 0).unwrap();
        let trans = report.samples[0]
            .directional_albedo_lobes
            .transmission
            .to_array();
        let total = report.samples[0].directional_albedo.to_array();
        println!(
            "Coated glass film_ior={film_ior} at 80deg: trans={trans:?}, total={total:?}, excess={:.6}",
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "{report:?}");
        trans_lobes.push(trans);
        totals.push(total);
    }
    for c in 0..3 {
        assert!(
            (trans_lobes[1][c] - trans_lobes[0][c]).abs() < 1e-3,
            "coated glass trans jump (1.499999 vs 1.5): {trans_lobes:?}"
        );
        assert!(
            (trans_lobes[1][c] - trans_lobes[2][c]).abs() < 1e-3,
            "coated glass trans jump (1.5 vs 1.500001): {trans_lobes:?}"
        );
        assert!(
            (totals[1][c] - 1.0).abs() < 0.005,
            "coated glass total at 1.5: {totals:?}"
        );
    }
}

#[test]
fn thin_sheet_film_critical_angle_brackets_discontinuity() {
    let angles = [60.0_f32.to_radians(), 120.0_f32.to_radians()];
    for film_ior in [0.866_025_f32, 0.866_026] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            coat_darkening: 0.0,
            thin_film_weight: 1.0,
            thin_film_thickness: 0.01,
            thin_film_ior: film_ior,
            ..glass(0.012)
        });
        let report = white_furnace(&bsdf, &angles, 262_144, 0).unwrap();
        let a60 = report.samples[0].directional_albedo.to_array();
        let se60 = report.samples[0].standard_error.to_array();
        let a120 = report.samples[1].directional_albedo.to_array();
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for (wo, wi) in [
            (angle(angles[0]), Vec3::new(-0.3, 0.4, 0.866).normalize()),
            (angle(angles[0]), Vec3::new(-0.3, 0.4, -0.866).normalize()),
        ] {
            let fwd = bsdf.eval_with_mode(wo, wi, TransportMode::Importance);
            let rev = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
            for d in (fwd - rev).to_array() {
                max_recip = max_recip.max(d.abs());
            }
        }
        let wo = angle(angles[0]);
        for i in 0..4096_u32 {
            let mut rng = SobolSampler::new([15, 16], i, 0);
            if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !s.is_delta
            {
                max_pdf_err = max_pdf_err.max((s.pdf - bsdf.pdf(wo, s.wi)).abs());
            }
        }
        println!(
            "Film critical-angle thin sheet (film_ior={film_ior}, r=0.012): 60deg={a60:?} (SE {se60:?}), 120deg={a120:?}, excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            report.max_excess
        );
        assert!(
            report.conserves_energy(0.01),
            "film_ior={film_ior}: {report:?}"
        );
        for c in 0..3 {
            assert!(a60[c] >= 0.975, "film_ior={film_ior} a60={a60:?}");
            assert!(a120[c] >= 0.975, "film_ior={film_ior} a120={a120:?}");
        }
        assert!(max_recip < 1e-5, "max_recip={max_recip}");
        assert!(max_pdf_err < 1e-5, "max_pdf_err={max_pdf_err}");
    }
}

#[test]
fn coated_thin_sheet_tir_preserves_trapped_cavity_energy() {
    let angles = [
        30.0_f32.to_radians(),
        60.0_f32.to_radians(),
        120.0_f32.to_radians(),
        150.0_f32.to_radians(),
    ];
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        coat_weight: 1.0,
        coat_ior: 0.8,
        coat_darkening: 0.0,
        ..glass(0.7)
    });
    let report = white_furnace(&bsdf, &angles, 262_144, 0).unwrap();
    let a30 = report.samples[0].directional_albedo.to_array();
    let a150 = report.samples[3].directional_albedo.to_array();
    let albedos: Vec<_> = report
        .samples
        .iter()
        .map(|s| s.directional_albedo.to_array())
        .collect();
    let mut max_recip = 0.0_f32;
    let mut max_pdf_err = 0.0_f32;
    for (wo, wi) in [
        (angle(angles[0]), Vec3::new(-0.3, 0.2, 0.93).normalize()),
        (angle(angles[0]), Vec3::new(-0.3, 0.2, -0.93).normalize()),
    ] {
        let fwd = bsdf.eval_with_mode(wo, wi, TransportMode::Importance);
        let rev = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
        for d in (fwd - rev).to_array() {
            max_recip = max_recip.max(d.abs());
        }
    }
    let wo = angle(angles[0]);
    for i in 0..4096_u32 {
        let mut rng = SobolSampler::new([17, 18], i, 0);
        if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
            && !s.is_delta
        {
            max_pdf_err = max_pdf_err.max((s.pdf - bsdf.pdf(wo, s.wi)).abs());
        }
    }
    println!(
        "Coated thin sheet TIR trapped cavity (coat_ior=0.8, r=0.7): 30deg={a30:?}, 150deg={a150:?}, all={albedos:?}, excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for c in 0..3 {
        assert!(a30[c] >= 0.985, "a30={a30:?}");
        assert!(a150[c] >= 0.985, "a150={a150:?}");
    }
    assert!(max_recip < 1e-5, "max_recip={max_recip}");
    assert!(max_pdf_err < 1e-5, "max_pdf_err={max_pdf_err}");
}

#[test]
fn coated_rough_thin_sheet_with_fuzz_preserves_cavity_energy() {
    let angles = [0.0, 60.0_f32.to_radians(), PI];
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        coat_weight: 1.0,
        coat_ior: 2.5,
        coat_roughness: 0.5,
        coat_darkening: 0.0,
        fuzz_weight: 1.0,
        fuzz_roughness: 1.0,
        ..glass(0.7)
    });
    let report = white_furnace(&bsdf, &angles, 262_144, 0).unwrap();
    let a0 = report.samples[0].directional_albedo.to_array();
    let se0 = report.samples[0].standard_error.to_array();
    let albedos: Vec<_> = report
        .samples
        .iter()
        .map(|s| s.directional_albedo.to_array())
        .collect();
    let mut max_recip = 0.0_f32;
    let mut max_pdf_err = 0.0_f32;
    for (wo, wi) in [
        (
            Vec3::new(0.4, 0.2, 0.89).normalize(),
            Vec3::new(-0.3, 0.5, 0.81).normalize(),
        ),
        (
            Vec3::new(0.4, 0.2, 0.89).normalize(),
            Vec3::new(-0.3, 0.5, -0.81).normalize(),
        ),
    ] {
        let fwd = bsdf.eval_with_mode(wo, wi, TransportMode::Importance);
        let rev = bsdf.eval_with_mode(wi, wo, TransportMode::Importance);
        for d in (fwd - rev).to_array() {
            max_recip = max_recip.max(d.abs());
        }
    }
    for i in 0..4096_u32 {
        let mut rng = SobolSampler::new([19, 20], i, 0);
        if let Some(s) = bsdf.sample(Vec3::Z, rng.next_1d(), rng.next_2d())
            && !s.is_delta
        {
            max_pdf_err = max_pdf_err.max((s.pdf - bsdf.pdf(Vec3::Z, s.wi)).abs());
        }
    }
    println!(
        "Coated rough thin sheet with fuzz (coat_ior=2.5, r=0.7): 0deg={a0:?} (SE {se0:?}), all={albedos:?}, excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for c in 0..3 {
        assert!(a0[c] >= 0.985, "a0={a0:?}");
    }
    assert!(max_recip < 1e-5, "max_recip={max_recip}");
    assert!(max_pdf_err < 1e-5, "max_pdf_err={max_pdf_err}");
}

#[test]
fn coated_thin_subsurface_with_fuzz_preserves_two_sided_energy_and_reciprocity() {
    let angles = [30.0_f32.to_radians(), 150.0_f32.to_radians()];
    let spp = 262_144_u32;
    for thin_film_weight in [0.0_f32, 0.5, 1.0] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            base_color: [1.0; 3],
            subsurface_color: [1.0; 3],
            subsurface_weight: 1.0,
            coat_weight: 1.0,
            coat_ior: 1.5,
            coat_roughness: 0.4,
            coat_darkening: 0.0,
            fuzz_weight: 1.0,
            fuzz_roughness: 0.5,
            thin_film_weight,
            thin_film_ior: 1.35,
            thin_film_thickness: 0.38,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &angles, spp, 0).unwrap();
        let a30 = report.samples[0].directional_albedo.to_array();
        let se30 = report.samples[0].standard_error.to_array();
        let a150 = report.samples[1].directional_albedo.to_array();
        let se150 = report.samples[1].standard_error.to_array();
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([21, 22], i, 0);
            let wo = sphere(rng.next_2d());
            let wi = sphere(rng.next_2d());
            let fwd = bsdf.eval(wo, wi).to_array();
            let rev = bsdf.eval(wi, wo).to_array();
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(s) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !s.is_delta
            {
                let pdf = bsdf.pdf(wo, s.wi);
                max_pdf_err = max_pdf_err.max((s.pdf - pdf).abs() / s.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "Coated thin subsurface with fuzz (film={thin_film_weight}, spp={spp}): 30deg={a30:?} (SE {se30:?}), 150deg={a150:?} (SE {se150:?}), excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            report.max_excess
        );
        assert!(
            report.conserves_energy(0.01),
            "film={thin_film_weight}: {report:?}"
        );
        for ch in a30.into_iter().chain(a150) {
            assert!(
                (0.99..=1.01).contains(&ch),
                "film={thin_film_weight} out of [0.99, 1.01]: 30deg={a30:?}, 150deg={a150:?}"
            );
        }
        assert!(
            max_recip < 1e-5,
            "film={thin_film_weight} recip={max_recip}"
        );
        assert!(
            max_pdf_err < 1e-5,
            "film={thin_film_weight} pdf_err={max_pdf_err}"
        );
    }
}

#[test]
fn thin_sheet_matched_film_preserves_polarization_continuity() {
    let theta = 80.0_f32.to_radians();
    let mut specs = Vec::new();
    let mut trans = Vec::new();
    for film_ior in [1.499_999_f32, 1.5, 1.500_001] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            thin_film_weight: 1.0,
            thin_film_ior: film_ior,
            thin_film_thickness: 0.38,
            ..glass(0.0)
        });
        let events = delta_events(&bsdf, theta);
        let r = events
            .iter()
            .find(|e| e.lobe == LobeKind::SpecularReflection)
            .unwrap()
            .weight
            .to_array();
        let t = events
            .iter()
            .find(|e| e.lobe == LobeKind::DielectricTransmission)
            .unwrap()
            .weight
            .to_array();
        println!(
            "Thin sheet polarization continuity film_ior={film_ior} at 80deg: spec={r:?}, trans={t:?}"
        );
        specs.push(r);
        trans.push(t);
    }
    for c in 0..3 {
        assert!(
            (specs[1][c] - specs[0][c]).abs() < 1e-4,
            "spec jump 1.499999 vs 1.5: {specs:?}"
        );
        assert!(
            (specs[1][c] - specs[2][c]).abs() < 1e-4,
            "spec jump 1.5 vs 1.500001: {specs:?}"
        );
        assert!(
            (trans[1][c] - trans[0][c]).abs() < 1e-4,
            "trans jump 1.499999 vs 1.5: {trans:?}"
        );
        assert!(
            (trans[1][c] - trans[2][c]).abs() < 1e-4,
            "trans jump 1.5 vs 1.500001: {trans:?}"
        );
    }
}

#[test]
fn coated_smooth_mixed_thin_sheet_is_continuous_at_unit_transmission() {
    let theta = 80.0_f32.to_radians();
    let mut trans_lobes = Vec::new();
    for tw in [1.0_f32, 0.999_999, 0.5] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            base_color: [1.0; 3],
            base_weight: 1.0,
            specular_ior: 1.5,
            specular_roughness: 0.0,
            transmission_weight: tw,
            transmission_color: [1.0; 3],
            coat_weight: 1.0,
            coat_ior: 1.5,
            coat_roughness: 0.0,
            coat_darkening: 0.0,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &[theta], 262_144, 0).unwrap();
        let t = report.samples[0]
            .directional_albedo_lobes
            .transmission
            .to_array();
        let total = report.samples[0].directional_albedo.to_array();
        println!(
            "Coated smooth mixed sheet tw={tw} at 80deg: trans={t:?}, total={total:?}, excess={:.6}",
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "tw={tw}: {report:?}");
        for ch in total {
            assert!(ch >= 0.985, "tw={tw} total={total:?}");
        }
        trans_lobes.push(t);
    }
    for c in 0..3 {
        assert!(
            (trans_lobes[0][c] - trans_lobes[1][c]).abs() < 1e-4,
            "coated smooth mixed sheet trans jump: {trans_lobes:?}"
        );
    }
}

#[test]
fn coated_thin_sheet_off_grid_critical_angle_conserves_energy() {
    let bsdf = material(OpenPbrParams {
        base_color: [1.0; 3],
        subsurface_color: [1.0; 3],
        geometry_thin_walled: true,
        transmission_weight: 1.0,
        coat_weight: 1.0,
        coat_ior: 0.9875,
        coat_roughness: 0.0,
        coat_darkening: 0.0,
        specular_roughness: 0.02,
        ..OpenPbrParams::default()
    });
    let spp = if cfg!(debug_assertions) {
        262_144
    } else {
        1_048_576
    };
    let angles = [
        80.0_f32.to_radians(),
        100.0_f32.to_radians(),
        79.5_f32.to_radians(),
        80.4_f32.to_radians(),
        80.8_f32.to_radians(),
        99.2_f32.to_radians(),
    ];
    let report = white_furnace(&bsdf, &angles, spp, 0).unwrap();
    let a80 = report.samples[0].directional_albedo.to_array();
    let se80 = report.samples[0].standard_error.to_array();
    let a100 = report.samples[1].directional_albedo.to_array();
    let se100 = report.samples[1].standard_error.to_array();
    let mut max_recip = 0.0_f32;
    let mut max_pdf_err = 0.0_f32;
    for i in 0..2048_u32 {
        let mut rng = SobolSampler::new([0, 0], i, SEED);
        let wo = sphere(rng.next_2d());
        let wi = sphere(rng.next_2d());
        let fwd = bsdf.eval(wo, wi).to_array();
        let rev = bsdf.eval(wi, wo).to_array();
        for c in 0..3 {
            max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
        }
        if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
            && !sample.is_delta
        {
            let pdf = bsdf.pdf(wo, sample.wi);
            max_pdf_err = max_pdf_err.max((pdf - sample.pdf).abs() / pdf.max(sample.pdf).max(1.0));
        }
    }
    println!(
        "Coated thin sheet off-grid critical angle (coat_ior=0.9875, r=0.02, spp={spp}): 80deg={a80:?} (SE {se80:?}), 100deg={a100:?} (SE {se100:?}), max_excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for (idx, sample) in report.samples.iter().enumerate() {
        for ch in sample.directional_albedo.to_array() {
            assert!(
                (0.985..=1.01).contains(&ch),
                "sample {idx} out of bounds: {:?}",
                sample.directional_albedo
            );
        }
    }
    assert!(max_recip < 1e-5, "reciprocity error {max_recip}");
    assert!(max_pdf_err < 1e-5, "PDF mismatch {max_pdf_err}");
}

#[test]
fn rough_coat_macro_tir_thin_sheet_preserves_energy_and_reciprocity() {
    let bsdf = material(OpenPbrParams {
        base_color: [1.0; 3],
        subsurface_color: [1.0; 3],
        geometry_thin_walled: true,
        transmission_weight: 1.0,
        coat_weight: 1.0,
        coat_ior: 0.8,
        coat_roughness: 0.7,
        coat_darkening: 0.0,
        specular_roughness: 0.7,
        ..OpenPbrParams::default()
    });
    let spp = 262_144_u32;
    let angles = [
        0.0_f32,
        30.0_f32.to_radians(),
        60.0_f32.to_radians(),
        80.0_f32.to_radians(),
        100.0_f32.to_radians(),
        120.0_f32.to_radians(),
        150.0_f32.to_radians(),
        PI,
    ];
    let report = white_furnace(&bsdf, &angles, spp, 0).unwrap();
    let a60 = report.samples[2].directional_albedo.to_array();
    let se60 = report.samples[2].standard_error.to_array();
    let a120 = report.samples[5].directional_albedo.to_array();
    let se120 = report.samples[5].standard_error.to_array();
    let mut max_recip = 0.0_f32;
    let mut max_pdf_err = 0.0_f32;
    for i in 0..2048_u32 {
        let mut rng = SobolSampler::new([0, 0], i, SEED);
        let wo = sphere(rng.next_2d());
        let wi = sphere(rng.next_2d());
        let fwd = bsdf.eval(wo, wi).to_array();
        let rev = bsdf.eval(wi, wo).to_array();
        for c in 0..3 {
            max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
        }
        if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
            && !sample.is_delta
        {
            let pdf = bsdf.pdf(wo, sample.wi);
            max_pdf_err = max_pdf_err.max((pdf - sample.pdf).abs() / pdf.max(sample.pdf).max(1.0));
        }
    }
    println!(
        "Rough coat macro TIR thin sheet (coat_ior=0.8, cr=0.7, sr=0.7, spp={spp}): 60deg={a60:?} (SE {se60:?}), 120deg={a120:?} (SE {se120:?}), max_excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for ch in a60.into_iter().chain(a120) {
        assert!(
            (0.985..=1.01).contains(&ch),
            "rough coat macro TIR deficit/excess: 60deg={a60:?}, 120deg={a120:?}"
        );
    }
    assert!(max_recip < 1e-5, "reciprocity error {max_recip}");
    assert!(max_pdf_err < 1e-5, "PDF mismatch {max_pdf_err}");
}

#[test]
fn coated_thin_sheet_smooth_to_rough_threshold_is_continuous() {
    let spp = 262_144_u32;
    let angles = [80.0_f32.to_radians(), 100.0_f32.to_radians()];
    let mut trans_80 = Vec::new();
    let mut trans_100 = Vec::new();
    for roughness in [0.0001_f32, 0.000_100_01] {
        let bsdf = material(OpenPbrParams {
            base_color: [1.0; 3],
            base_weight: 0.0,
            subsurface_color: [1.0; 3],
            geometry_thin_walled: true,
            transmission_weight: 1.0,
            coat_weight: 1.0,
            coat_ior: 1.5,
            coat_roughness: 0.0,
            coat_darkening: 0.0,
            specular_ior: 1.5,
            specular_roughness: roughness,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &angles, spp, 0).unwrap();
        let t80 = report.samples[0]
            .directional_albedo_lobes
            .transmission
            .to_array();
        let t100 = report.samples[1]
            .directional_albedo_lobes
            .transmission
            .to_array();
        let a80 = report.samples[0].directional_albedo.to_array();
        let a100 = report.samples[1].directional_albedo.to_array();
        println!(
            "Coated thin sheet threshold roughness={roughness} (spp={spp}): 80deg alb={a80:?} trans={t80:?}, 100deg alb={a100:?} trans={t100:?}, max_excess={:.6}",
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "r={roughness}: {report:?}");
        for ch in a80.into_iter().chain(a100) {
            assert!(
                (0.985..=1.01).contains(&ch),
                "r={roughness} alb out of bounds: 80deg={a80:?}, 100deg={a100:?}"
            );
        }
        trans_80.push(t80);
        trans_100.push(t100);
    }
    for c in 0..3 {
        assert!(
            (trans_80[0][c] - trans_80[1][c]).abs() < 0.003,
            "80deg transmission jump across smooth-to-rough threshold: {trans_80:?}"
        );
        assert!(
            (trans_100[0][c] - trans_100[1][c]).abs() < 0.003,
            "100deg transmission jump across smooth-to-rough threshold: {trans_100:?}"
        );
    }
}

#[test]
fn coated_thin_sheet_film_critical_angle_caps_cavity_return() {
    let angles = [60.0_f32.to_radians(), 120.0_f32.to_radians()];
    let spp = 262_144_u32;
    for film_ior in [0.866_f32, 0.86605] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            base_color: [1.0; 3],
            subsurface_color: [1.0; 3],
            subsurface_weight: 1.0,
            specular_roughness: 0.0,
            coat_weight: 1.0,
            coat_ior: 1.5,
            coat_roughness: 0.0,
            coat_darkening: 0.0,
            thin_film_weight: 1.0,
            thin_film_ior: film_ior,
            thin_film_thickness: 0.01,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &angles, spp, 0).unwrap();
        let a60 = report.samples[0].directional_albedo.to_array();
        let se60 = report.samples[0].standard_error.to_array();
        let a120 = report.samples[1].directional_albedo.to_array();
        let se120 = report.samples[1].standard_error.to_array();
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([23, 24], i, 0);
            let wo = sphere(rng.next_2d());
            let wi = sphere(rng.next_2d());
            let fwd = bsdf.eval(wo, wi).to_array();
            let rev = bsdf.eval(wi, wo).to_array();
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(wo, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "Coated thin sheet film critical angle (film_ior={film_ior}, spp={spp}): 60deg={a60:?} (SE {se60:?}), 120deg={a120:?} (SE {se120:?}), excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            report.max_excess
        );
        assert!(
            report.conserves_energy(0.01),
            "film_ior={film_ior}: {report:?}"
        );
        for ch in a60.into_iter().chain(a120) {
            assert!(
                (0.99..=1.01).contains(&ch),
                "film_ior={film_ior} out of [0.99, 1.01]: 60deg={a60:?}, 120deg={a120:?}"
            );
        }
        assert!(
            max_recip < 1e-5,
            "film_ior={film_ior} reciprocity error {max_recip}"
        );
        assert!(
            max_pdf_err < 1e-5,
            "film_ior={film_ior} PDF mismatch {max_pdf_err}"
        );
    }
}

#[test]
fn coated_thin_sheet_film_critical_angle_with_fuzz_caps_return() {
    let angles = [30.0_f32.to_radians(), 150.0_f32.to_radians()];
    let spp = 262_144_u32;
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        base_color: [1.0; 3],
        subsurface_color: [1.0; 3],
        subsurface_weight: 1.0,
        specular_roughness: 0.0,
        coat_weight: 1.0,
        coat_ior: 1.5,
        coat_roughness: 0.0,
        coat_darkening: 0.0,
        thin_film_weight: 1.0,
        thin_film_ior: 0.4999,
        thin_film_thickness: 0.01,
        fuzz_weight: 1.0,
        fuzz_roughness: 0.5,
        ..OpenPbrParams::default()
    });
    let report = white_furnace(&bsdf, &angles, spp, 0).unwrap();
    let a30 = report.samples[0].directional_albedo.to_array();
    let se30 = report.samples[0].standard_error.to_array();
    let a150 = report.samples[1].directional_albedo.to_array();
    let se150 = report.samples[1].standard_error.to_array();
    let mut max_recip = 0.0_f32;
    let mut max_pdf_err = 0.0_f32;
    for i in 0..2048_u32 {
        let mut rng = SobolSampler::new([25, 26], i, 0);
        let wo = sphere(rng.next_2d());
        let wi = sphere(rng.next_2d());
        let fwd = bsdf.eval(wo, wi).to_array();
        let rev = bsdf.eval(wi, wo).to_array();
        for c in 0..3 {
            max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
        }
        if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
            && !sample.is_delta
        {
            let pdf = bsdf.pdf(wo, sample.wi);
            max_pdf_err = max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
        }
    }
    println!(
        "Coated thin sheet film critical angle with fuzz (film_ior=0.4999, spp={spp}): 30deg={a30:?} (SE {se30:?}), 150deg={a150:?} (SE {se150:?}), excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for ch in a30.into_iter().chain(a150) {
        assert!(
            (0.99..=1.01).contains(&ch),
            "out of [0.99, 1.01]: 30deg={a30:?}, 150deg={a150:?}"
        );
    }
    assert!(max_recip < 1e-5, "reciprocity error {max_recip}");
    assert!(max_pdf_err < 1e-5, "PDF mismatch {max_pdf_err}");
}

#[test]
fn partial_coat_exterior_critical_cosine_brackets_thin_film_reflection() {
    let spp = 262_144_u32;
    let cases = [
        (0.5_f32, 30.0_f32, 150.0_f32, 0.0_f32),
        (0.5_f32, 30.0_f32, 150.0_f32, 1.0_f32),
        (0.86605_f32, 60.0_f32, 120.0_f32, 0.0_f32),
        (0.86605_f32, 60.0_f32, 120.0_f32, 1.0_f32),
    ];
    for (idx, (coat_ior, front_deg, back_deg, fuzz_weight)) in cases.into_iter().enumerate() {
        let angles = [front_deg.to_radians(), back_deg.to_radians()];
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            specular_roughness: 0.01,
            coat_weight: 0.5,
            coat_ior,
            coat_darkening: 0.0,
            thin_film_weight: 1.0,
            thin_film_ior: 1.35,
            subsurface_weight: 1.0,
            subsurface_color: [1.0; 3],
            fuzz_weight,
            fuzz_roughness: 0.5,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &angles, spp, 0).unwrap();
        let front = report.samples[0].directional_albedo.to_array();
        let front_se = report.samples[0].standard_error.to_array();
        let back = report.samples[1].directional_albedo.to_array();
        let back_se = report.samples[1].standard_error.to_array();
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        let px = 27 + idx as u32 * 2;
        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([px, px + 1], i, 0);
            let wo = sphere(rng.next_2d());
            let wi = sphere(rng.next_2d());
            let fwd = bsdf.eval(wo, wi).to_array();
            let rev = bsdf.eval(wi, wo).to_array();
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(wo, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "Partial coat exterior critical cosine (coat_ior={coat_ior}, fuzz={fuzz_weight}, spp={spp}): {front_deg}deg={front:?} (SE {front_se:?}), {back_deg}deg={back:?} (SE {back_se:?}), excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            report.max_excess
        );
        assert!(
            report.conserves_energy(0.01),
            "coat_ior={coat_ior}, fuzz={fuzz_weight}: {report:?}"
        );
        for ch in front.into_iter().chain(back) {
            assert!(
                (0.99..=1.01).contains(&ch),
                "coat_ior={coat_ior}, fuzz={fuzz_weight} out of [0.99, 1.01]: {front_deg}deg={front:?}, {back_deg}deg={back:?}"
            );
        }
        assert!(
            max_recip < 1e-5,
            "coat_ior={coat_ior}, fuzz={fuzz_weight} reciprocity error {max_recip}"
        );
        assert!(
            max_pdf_err < 1e-5,
            "coat_ior={coat_ior}, fuzz={fuzz_weight} PDF mismatch {max_pdf_err}"
        );
    }
}

#[test]
fn thick_low_roughness_thin_film_resolves_off_grid_airy_fringes() {
    let spp = 262_144_u32;
    let angles = [22.0_f32.to_radians(), 30.0_f32.to_radians()];
    for thin_walled in [false, true] {
        for thickness in [0.75_f32, 1.5, 3.0] {
            let bsdf = material(OpenPbrParams {
                geometry_thin_walled: thin_walled,
                base_color: [1.0; 3],
                specular_roughness: 0.02,
                thin_film_weight: 1.0,
                thin_film_ior: 0.6,
                thin_film_thickness: thickness,
                ..OpenPbrParams::default()
            });
            let report = white_furnace(&bsdf, &angles, spp, 0).unwrap();
            let a22 = report.samples[0].directional_albedo.to_array();
            let a30 = report.samples[1].directional_albedo.to_array();
            let se30 = report.samples[1].standard_error.to_array();
            let mut max_recip = 0.0_f32;
            let mut max_pdf_err = 0.0_f32;
            for i in 0..2048_u32 {
                let mut rng = SobolSampler::new([33, 34], i, 0);
                let wo = sphere(rng.next_2d());
                let wo = if thin_walled {
                    wo
                } else {
                    Vec3::new(wo.x, wo.y, wo.z.abs().max(1e-4)).normalize()
                };
                let wi = sphere(rng.next_2d());
                let wi = if thin_walled {
                    wi
                } else {
                    Vec3::new(wi.x, wi.y, wi.z.abs().max(1e-4)).normalize()
                };
                let fwd = bsdf.eval(wo, wi).to_array();
                let rev = bsdf.eval(wi, wo).to_array();
                for c in 0..3 {
                    max_recip =
                        max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
                }
                if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                    && !sample.is_delta
                {
                    let pdf = bsdf.pdf(wo, sample.wi);
                    max_pdf_err =
                        max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
                }
            }
            println!(
                "Thick low-roughness Airy fringes (thin_walled={thin_walled}, d={thickness}um, spp={spp}): 22deg={a22:?}, 30deg={a30:?} (SE {se30:?}), excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
                report.max_excess
            );
            assert!(
                report.conserves_energy(0.01),
                "thin_walled={thin_walled}, d={thickness}: {report:?}"
            );
            for sample in &report.samples {
                for ch in sample.directional_albedo.to_array() {
                    assert!(
                        (0.985..=1.01).contains(&ch),
                        "thin_walled={thin_walled}, d={thickness} out of [0.985, 1.01]: {sample:?}"
                    );
                }
            }
            assert!(
                max_recip < 1e-5,
                "thin_walled={thin_walled}, d={thickness} recip={max_recip}"
            );
            assert!(
                max_pdf_err < 1e-5,
                "thin_walled={thin_walled}, d={thickness} pdf_err={max_pdf_err}"
            );
        }
    }
}

#[test]
fn bare_and_filmed_solid_dielectric_under_fuzz_preserves_energy_and_reciprocity() {
    let spp = 262_144_u32;
    let angles = [0.0_f32, 30.0_f32.to_radians(), 60.0_f32.to_radians()];
    for weight in [0.0_f32, 0.5, 1.0] {
        let bsdf = material(OpenPbrParams {
            base_color: [1.0; 3],
            specular_ior: 0.75,
            specular_roughness: 0.8,
            fuzz_weight: 1.0,
            thin_film_weight: weight,
            thin_film_ior: 0.7,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &angles, spp, 0).unwrap();
        let a30 = report.samples[1].directional_albedo.to_array();
        let se30 = report.samples[1].standard_error.to_array();
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([35, 36], i, 0);
            let wo = sphere(rng.next_2d());
            let wo = Vec3::new(wo.x, wo.y, wo.z.abs().max(1e-4)).normalize();
            let wi = sphere(rng.next_2d());
            let wi = Vec3::new(wi.x, wi.y, wi.z.abs().max(1e-4)).normalize();
            let fwd = bsdf.eval(wo, wi).to_array();
            let rev = bsdf.eval(wi, wo).to_array();
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(wo, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "Bare/filmed solid dielectric + fuzz (ior=0.75, w={weight}, spp={spp}): 30deg={a30:?} (SE {se30:?}), excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "w={weight}: {report:?}");
        for sample in &report.samples {
            for ch in sample.directional_albedo.to_array() {
                assert!(
                    (0.99..=1.01).contains(&ch),
                    "w={weight} out of [0.99, 1.01]: {sample:?}"
                );
            }
        }
        assert!(max_recip < 1e-5, "w={weight} recip={max_recip}");
        assert!(max_pdf_err < 1e-5, "w={weight} pdf_err={max_pdf_err}");
    }
}

#[test]
fn thin_sheet_subsurface_fuzz_return_attributes_to_subsurface_lobe() {
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        base_color: [1.0; 3],
        subsurface_color: [1.0; 3],
        subsurface_weight: 1.0,
        specular_weight: 0.0,
        fuzz_weight: 1.0,
        fuzz_roughness: 0.9,
        subsurface_scatter_anisotropy: 0.0,
        ..OpenPbrParams::default()
    });
    let report = white_furnace(&bsdf, &[0.0], 65_536, 0).unwrap();
    let lobes = report.samples[0].directional_albedo_lobes;
    let total = report.samples[0].directional_albedo.to_array();
    let mut sampled_specular = 0_u32;
    let mut sampled_diffuse = 0_u32;
    let mut sampled_subsurface = 0_u32;
    let mut sampled_fuzz = 0_u32;
    let mut max_lobe_mismatch = 0.0_f32;
    for i in 0..4096_u32 {
        let mut rng = SobolSampler::new([37, 38], i, 0);
        if let Some(sample) = bsdf.sample(Vec3::Z, rng.next_1d(), rng.next_2d()) {
            match sample.lobe {
                LobeKind::SpecularReflection => sampled_specular += 1,
                LobeKind::Diffuse => sampled_diffuse += 1,
                LobeKind::Subsurface => sampled_subsurface += 1,
                LobeKind::Fuzz => sampled_fuzz += 1,
                other => panic!("unexpected lobe {other:?}"),
            }
            let eval = bsdf.eval_lobes(Vec3::Z, sample.wi);
            let el = eval.lobes.unwrap();
            for ch in el
                .specular
                .to_array()
                .into_iter()
                .chain(el.diffuse.to_array())
            {
                max_lobe_mismatch = max_lobe_mismatch.max(ch.abs());
            }
        }
    }
    println!(
        "Thin sheet subsurface fuzz attribution: total={total:?}, spec={:?}, diff={:?}, sub={:?}, fuzz={:?}, sampled(spec={sampled_specular}, diff={sampled_diffuse}, sub={sampled_subsurface}, fuzz={sampled_fuzz}), max_lobe_mismatch={max_lobe_mismatch:.8}",
        lobes.specular.to_array(),
        lobes.diffuse.to_array(),
        lobes.subsurface.to_array(),
        lobes.fuzz.to_array()
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    assert_eq!(lobes.specular, Rgb::ZERO);
    assert_eq!(lobes.diffuse, Rgb::ZERO);
    assert!(lobes.subsurface.to_array()[0] > 0.7);
    assert!(lobes.fuzz.to_array()[0] > 0.2);
    assert_eq!(sampled_specular, 0);
    assert_eq!(sampled_diffuse, 0);
    assert!(sampled_subsurface > 0);
    assert!(sampled_fuzz > 0);
    assert_eq!(max_lobe_mismatch, 0.0);
}

#[test]
fn thin_sheet_subsurface_non_reflecting_coat_preserves_subsurface_attribution() {
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        base_color: [1.0; 3],
        subsurface_color: [1.0; 3],
        subsurface_weight: 1.0,
        specular_weight: 0.0,
        coat_weight: 1.0,
        coat_ior: 1.0,
        coat_roughness: 0.0,
        fuzz_weight: 1.0,
        fuzz_roughness: 0.9,
        subsurface_scatter_anisotropy: 0.0,
        ..OpenPbrParams::default()
    });
    let report = white_furnace(&bsdf, &[0.0], 131_072, 0).unwrap();
    let lobes = report.samples[0].directional_albedo_lobes;
    let total = report.samples[0].directional_albedo.to_array();
    let mut sampled_coat = 0_u32;
    let mut sampled_specular = 0_u32;
    let mut sampled_diffuse = 0_u32;
    let mut sampled_subsurface = 0_u32;
    let mut sampled_fuzz = 0_u32;
    let mut max_lobe_mismatch = 0.0_f32;
    for i in 0..4096_u32 {
        let mut rng = SobolSampler::new([39, 40], i, 0);
        if let Some(sample) = bsdf.sample(Vec3::Z, rng.next_1d(), rng.next_2d()) {
            match sample.lobe {
                LobeKind::Coat => sampled_coat += 1,
                LobeKind::SpecularReflection => sampled_specular += 1,
                LobeKind::Diffuse => sampled_diffuse += 1,
                LobeKind::Subsurface => sampled_subsurface += 1,
                LobeKind::Fuzz => sampled_fuzz += 1,
                other => panic!("unexpected lobe {other:?}"),
            }
            let eval = bsdf.eval_lobes(Vec3::Z, sample.wi);
            let el = eval.lobes.unwrap();
            for ch in el
                .coat
                .to_array()
                .into_iter()
                .chain(el.specular.to_array())
                .chain(el.diffuse.to_array())
            {
                max_lobe_mismatch = max_lobe_mismatch.max(ch.abs());
            }
        }
    }
    println!(
        "Thin sheet subsurface non-reflecting coat attribution (spp=131072): total={total:?}, coat={:?}, spec={:?}, diff={:?}, sub={:?}, fuzz={:?}, sampled(coat={sampled_coat}, spec={sampled_specular}, diff={sampled_diffuse}, sub={sampled_subsurface}, fuzz={sampled_fuzz}), max_lobe_mismatch={max_lobe_mismatch:.8}",
        lobes.coat.to_array(),
        lobes.specular.to_array(),
        lobes.diffuse.to_array(),
        lobes.subsurface.to_array(),
        lobes.fuzz.to_array()
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    assert_eq!(lobes.coat, Rgb::ZERO);
    assert_eq!(lobes.specular, Rgb::ZERO);
    assert_eq!(lobes.diffuse, Rgb::ZERO);
    assert!(lobes.subsurface.to_array()[0] > 0.72);
    assert!(lobes.fuzz.to_array()[0] > 0.25);
    assert_eq!(sampled_coat, 0);
    assert_eq!(sampled_specular, 0);
    assert_eq!(sampled_diffuse, 0);
    assert!(sampled_subsurface > 0);
    assert!(sampled_fuzz > 0);
    assert_eq!(max_lobe_mismatch, 0.0);
}

#[test]
fn solid_interior_fuzz_transmission_return_conserves_energy_and_reciprocity() {
    let spp = 65_536_u32;

    // Index-matched solid glass with fuzz across hemispheres and smooth IOR=1.5 glass.
    for (label, ior, roughness, angles) in [
        (
            "ior=1.0",
            1.0_f32,
            0.3_f32,
            [0.0_f32, 60.0_f32.to_radians(), 100.0_f32.to_radians(), PI],
        ),
        (
            "ior=1.5 smooth",
            1.5_f32,
            0.0_f32,
            [
                100.0_f32.to_radians(),
                140.0_f32.to_radians(),
                150.0_f32.to_radians(),
                PI,
            ],
        ),
    ] {
        let bsdf = material(OpenPbrParams {
            specular_ior: ior,
            specular_roughness: roughness,
            transmission_weight: 1.0,
            fuzz_weight: 1.0,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &angles, spp, 0).unwrap();
        let albedos: Vec<_> = report
            .samples
            .iter()
            .map(|s| s.directional_albedo.to_array()[0])
            .collect();
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([41, 42], i, 0);
            let wo = sphere(rng.next_2d());
            let wi = sphere(rng.next_2d());
            let (fwd, rev) = if wo.z.signum() == wi.z.signum() {
                (bsdf.eval(wo, wi).to_array(), bsdf.eval(wi, wo).to_array())
            } else {
                (
                    bsdf.eval_with_mode(wo, wi, TransportMode::Importance)
                        .to_array(),
                    bsdf.eval(wi, wo).to_array(),
                )
            };
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(wo, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "Solid interior fuzz return ({label}, spp={spp}): albedos={albedos:?}, excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "{label}: {report:?}");
        for sample in &report.samples {
            for ch in sample.directional_albedo.to_array() {
                assert!(
                    (0.99..=1.01).contains(&ch),
                    "{label} out of [0.99, 1.01]: {sample:?}"
                );
            }
        }
        assert!(max_recip < 1e-5, "{label} recip={max_recip}");
        assert!(max_pdf_err < 1e-5, "{label} pdf_err={max_pdf_err}");
    }

    // Rough solid glass with fuzz across bare, partial, and full thin film at 100 deg.
    let angles_b = [30.0_f32.to_radians(), 100.0_f32.to_radians(), PI];
    for weight in [0.0_f32, 0.5, 1.0] {
        let bsdf = material(OpenPbrParams {
            specular_ior: 0.75,
            specular_roughness: 0.8,
            transmission_weight: 1.0,
            fuzz_weight: 1.0,
            thin_film_weight: weight,
            thin_film_ior: 0.7,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &angles_b, spp, 0).unwrap();
        let a100 = report.samples[1].directional_albedo.to_array();
        let se100 = report.samples[1].standard_error.to_array();
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([43, 44], i, 0);
            let wo = sphere(rng.next_2d());
            let wi = sphere(rng.next_2d());
            let (fwd, rev) = if wo.z.signum() == wi.z.signum() {
                (bsdf.eval(wo, wi).to_array(), bsdf.eval(wi, wo).to_array())
            } else {
                (
                    bsdf.eval_with_mode(wo, wi, TransportMode::Importance)
                        .to_array(),
                    bsdf.eval(wi, wo).to_array(),
                )
            };
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(wo, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "Solid rough glass interior fuzz return (w={weight}, spp={spp}): 100deg={a100:?} (SE {se100:?}), excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "w={weight}: {report:?}");
        for sample in &report.samples {
            for ch in sample.directional_albedo.to_array() {
                assert!(
                    (0.99..=1.01).contains(&ch),
                    "w={weight} out of [0.99, 1.01]: {sample:?}"
                );
            }
        }
        assert!(max_recip < 1e-5, "w={weight} recip={max_recip}");
        assert!(max_pdf_err < 1e-5, "w={weight} pdf_err={max_pdf_err}");
    }
}

#[test]
fn solid_interior_fuzz_rough_critical_angle_transitions() {
    let spp = 262_144_u32;
    let seed = 123_u64;
    let angles = [100.0_f32.to_radians()];

    for (ior, thin_film_weight) in [
        (1.01616_f32, 0.0_f32),
        (1.01616_f32, 0.5_f32),
        (1.0147_f32, 0.0_f32),
        (1.0147_f32, 0.5_f32),
    ] {
        let bsdf = material(OpenPbrParams {
            specular_ior: ior,
            specular_roughness: 0.05,
            transmission_weight: 1.0,
            fuzz_weight: 1.0,
            thin_film_weight,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &angles, spp, seed).unwrap();
        let a100 = report.samples[0].directional_albedo.to_array();
        let se100 = report.samples[0].standard_error.to_array();
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([45, 46], i, 0);
            let wo = sphere(rng.next_2d());
            let wi = sphere(rng.next_2d());
            let (fwd, rev) = if wo.z.signum() == wi.z.signum() {
                (bsdf.eval(wo, wi).to_array(), bsdf.eval(wi, wo).to_array())
            } else {
                (
                    bsdf.eval_with_mode(wo, wi, TransportMode::Importance)
                        .to_array(),
                    bsdf.eval(wi, wo).to_array(),
                )
            };
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(wo, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "Solid rough critical-angle interior fuzz (ior={ior}, film_w={thin_film_weight}, spp={spp}, seed={seed}): 100deg={a100:?} (SE {se100:?}), excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            report.max_excess
        );
        assert!(
            report.conserves_energy(0.01),
            "ior={ior}, film_w={thin_film_weight}: {report:?}"
        );
        for ch in a100 {
            assert!(
                (0.99..=1.01).contains(&ch),
                "ior={ior}, film_w={thin_film_weight} out of [0.99, 1.01]: a100={a100:?}"
            );
        }
        assert!(
            max_recip < 1e-5,
            "ior={ior}, film_w={thin_film_weight} recip={max_recip}"
        );
        assert!(
            max_pdf_err < 1e-5,
            "ior={ior}, film_w={thin_film_weight} pdf_err={max_pdf_err}"
        );
    }
}

#[test]
fn thin_sheet_subsurface_fuzz_return_preserves_neutral_glass_lobes() {
    let spp = 262_144_u32;
    let seed = 123_u64;

    for transmission_weight in [0.0_f32, 0.45_f32] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            specular_roughness: 0.0,
            transmission_weight,
            subsurface_weight: 1.0,
            subsurface_color: [1.0, 0.0, 0.0],
            fuzz_weight: 1.0,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &[0.0], spp, seed).unwrap();
        let lobes = report.samples[0].directional_albedo_lobes;
        let total = report.samples[0].directional_albedo.to_array();
        let spec = lobes.specular.to_array();
        let trans = lobes.transmission.to_array();
        let sub = lobes.subsurface.to_array();
        let fuzz = lobes.fuzz.to_array();

        let mut sampled_specular = 0_u32;
        let mut sampled_transmission = 0_u32;
        let mut sampled_subsurface = 0_u32;
        let mut sampled_fuzz = 0_u32;
        let mut max_glass_chroma_err = 0.0_f32;
        let mut max_continuous_glass = 0.0_f32;
        let mut max_subsurface_gb = 0.0_f32;
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;

        for i in 0..4096_u32 {
            let mut rng = SobolSampler::new([47, 48], i, 0);
            if let Some(sample) = bsdf.sample(Vec3::Z, rng.next_1d(), rng.next_2d()) {
                let v = sample.value.to_array();
                match sample.lobe {
                    LobeKind::SpecularReflection => {
                        sampled_specular += 1;
                        max_glass_chroma_err = max_glass_chroma_err
                            .max((v[0] - v[1]).abs())
                            .max((v[0] - v[2]).abs());
                    }
                    LobeKind::DielectricTransmission => {
                        sampled_transmission += 1;
                        max_glass_chroma_err = max_glass_chroma_err
                            .max((v[0] - v[1]).abs())
                            .max((v[0] - v[2]).abs());
                    }
                    LobeKind::Subsurface => {
                        sampled_subsurface += 1;
                    }
                    LobeKind::Fuzz => {
                        sampled_fuzz += 1;
                    }
                    other => panic!("unexpected lobe {other:?} for trans_w={transmission_weight}"),
                }
                if !sample.is_delta {
                    let pdf = bsdf.pdf(Vec3::Z, sample.wi);
                    max_pdf_err =
                        max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
                    let el = bsdf.eval_lobes(Vec3::Z, sample.wi).lobes.unwrap();
                    for ch in el
                        .specular
                        .to_array()
                        .into_iter()
                        .chain(el.transmission.to_array())
                    {
                        max_continuous_glass = max_continuous_glass.max(ch.abs());
                    }
                    let es = el.subsurface.to_array();
                    max_subsurface_gb = max_subsurface_gb.max(es[1].abs()).max(es[2].abs());
                }
            }
        }

        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([49, 50], i, 0);
            let wo = sphere(rng.next_2d());
            let wi = sphere(rng.next_2d());
            let fwd = bsdf.eval_lobes(wo, wi);
            let rev = bsdf.eval_lobes(wi, wo);
            let fa = fwd.total.to_array();
            let ra = rev.total.to_array();
            for c in 0..3 {
                max_recip = max_recip.max((fa[c] - ra[c]).abs() / fa[c].max(ra[c]).max(1.0));
            }
            let el = fwd.lobes.unwrap();
            for ch in el
                .specular
                .to_array()
                .into_iter()
                .chain(el.transmission.to_array())
            {
                max_continuous_glass = max_continuous_glass.max(ch.abs());
            }
            let es = el.subsurface.to_array();
            max_subsurface_gb = max_subsurface_gb.max(es[1].abs()).max(es[2].abs());
        }

        println!(
            "Thin sheet neutral glass + red subsurface fuzz return (trans_w={transmission_weight}, spp={spp}, seed={seed}): total={total:?}, spec={spec:?}, trans={trans:?}, sub={sub:?}, fuzz={fuzz:?}, sampled(spec={sampled_specular}, trans={sampled_transmission}, sub={sampled_subsurface}, fuzz={sampled_fuzz}), glass_chroma_err={max_glass_chroma_err:.8}, cont_glass={max_continuous_glass:.8}, sub_gb={max_subsurface_gb:.8}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}"
        );

        assert!(
            report.conserves_energy(0.01),
            "trans_w={transmission_weight}: {report:?}"
        );
        assert!(
            spec[0] > 0.02 && (spec[0] - spec[1]).abs() < 1e-6 && (spec[0] - spec[2]).abs() < 1e-6,
            "trans_w={transmission_weight} specular not neutral: {spec:?}"
        );
        if transmission_weight == 0.0 {
            assert_eq!(lobes.transmission, Rgb::ZERO);
            assert_eq!(sampled_transmission, 0);
        } else {
            assert!(
                trans[0] > 0.25
                    && (trans[0] - trans[1]).abs() < 1e-6
                    && (trans[0] - trans[2]).abs() < 1e-6,
                "trans_w={transmission_weight} transmission not neutral: {trans:?}"
            );
            assert!(sampled_transmission > 0);
        }
        assert!(
            sub[0] > 0.05 && sub[1].abs() < 1e-6 && sub[2].abs() < 1e-6,
            "trans_w={transmission_weight} subsurface should hold red return: {sub:?}"
        );
        assert!(sampled_specular > 0);
        assert!(sampled_subsurface > 0);
        assert!(sampled_fuzz > 0);
        assert!(
            max_glass_chroma_err < 1e-6,
            "trans_w={transmission_weight} glass_chroma_err={max_glass_chroma_err}"
        );
        assert_eq!(
            max_continuous_glass, 0.0,
            "trans_w={transmission_weight} delta glass leaked continuous value"
        );
        assert_eq!(
            max_subsurface_gb, 0.0,
            "trans_w={transmission_weight} subsurface leaked green/blue"
        );
        assert!(
            max_recip < 1e-5,
            "trans_w={transmission_weight} recip={max_recip}"
        );
        assert!(
            max_pdf_err < 1e-5,
            "trans_w={transmission_weight} pdf_err={max_pdf_err}"
        );
    }

    // Reflective smooth coat over smooth glass + red subsurface across bare and fuzzed sheets.
    let coated_spp = 131_072_u32;
    let coated_seed = 0_u64;
    for (transmission_weight, fuzz_weight) in [
        (1e-6_f32, 0.0_f32),
        (1e-6_f32, 1.0_f32),
        (0.45_f32, 0.0_f32),
        (0.45_f32, 1.0_f32),
    ] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            specular_roughness: 0.0,
            transmission_weight,
            subsurface_weight: 1.0,
            subsurface_color: [1.0, 0.0, 0.0],
            coat_weight: 1.0,
            coat_roughness: 0.0,
            coat_ior: 1.5,
            coat_darkening: 0.0,
            fuzz_weight,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &[0.0], coated_spp, coated_seed).unwrap();
        let lobes = report.samples[0].directional_albedo_lobes;
        let total = report.samples[0].directional_albedo.to_array();
        let coat = lobes.coat.to_array();
        let spec = lobes.specular.to_array();
        let trans = lobes.transmission.to_array();
        let sub = lobes.subsurface.to_array();
        let fuzz = lobes.fuzz.to_array();

        let mut sampled_coat = 0_u32;
        let mut sampled_specular = 0_u32;
        let mut sampled_transmission = 0_u32;
        let mut sampled_subsurface = 0_u32;
        let mut sampled_fuzz = 0_u32;
        let mut continuous_delta_lobe_samples = 0_u32;
        let mut sample_eval_lobe_mismatches = 0_u32;
        let mut max_neutral_chroma_err = 0.0_f32;
        let mut max_continuous_glass_or_coat = 0.0_f32;
        let mut max_subsurface_gb = 0.0_f32;
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;

        for i in 0..4096_u32 {
            let mut rng = SobolSampler::new([51, 52], i, 0);
            if let Some(sample) = bsdf.sample(Vec3::Z, rng.next_1d(), rng.next_2d()) {
                let v = sample.value.to_array();
                match sample.lobe {
                    LobeKind::Coat => {
                        sampled_coat += 1;
                        if !sample.is_delta {
                            continuous_delta_lobe_samples += 1;
                        }
                        max_neutral_chroma_err = max_neutral_chroma_err
                            .max((v[0] - v[1]).abs())
                            .max((v[0] - v[2]).abs());
                    }
                    LobeKind::SpecularReflection => {
                        sampled_specular += 1;
                        if !sample.is_delta {
                            continuous_delta_lobe_samples += 1;
                        }
                        max_neutral_chroma_err = max_neutral_chroma_err
                            .max((v[0] - v[1]).abs())
                            .max((v[0] - v[2]).abs());
                    }
                    LobeKind::DielectricTransmission => {
                        sampled_transmission += 1;
                        if !sample.is_delta {
                            continuous_delta_lobe_samples += 1;
                        }
                        max_neutral_chroma_err = max_neutral_chroma_err
                            .max((v[0] - v[1]).abs())
                            .max((v[0] - v[2]).abs());
                    }
                    LobeKind::Subsurface => {
                        sampled_subsurface += 1;
                    }
                    LobeKind::Fuzz => {
                        sampled_fuzz += 1;
                    }
                    other => panic!(
                        "unexpected lobe {other:?} for coated tw={transmission_weight}, fuzz={fuzz_weight}"
                    ),
                }
                if !sample.is_delta {
                    let pdf = bsdf.pdf(Vec3::Z, sample.wi);
                    max_pdf_err =
                        max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
                    let el = bsdf.eval_lobes(Vec3::Z, sample.wi).lobes.unwrap();
                    let sampled_val = match sample.lobe {
                        LobeKind::Subsurface => el.subsurface,
                        LobeKind::Fuzz => el.fuzz,
                        _ => Rgb::ZERO,
                    };
                    if sampled_val == Rgb::ZERO {
                        sample_eval_lobe_mismatches += 1;
                    }
                    for ch in el
                        .coat
                        .to_array()
                        .into_iter()
                        .chain(el.specular.to_array())
                        .chain(el.transmission.to_array())
                    {
                        max_continuous_glass_or_coat = max_continuous_glass_or_coat.max(ch.abs());
                    }
                    let es = el.subsurface.to_array();
                    max_subsurface_gb = max_subsurface_gb.max(es[1].abs()).max(es[2].abs());
                }
            }
        }

        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([53, 54], i, 0);
            let wo = sphere(rng.next_2d());
            let wi = sphere(rng.next_2d());
            let fwd = bsdf.eval_lobes(wo, wi);
            let rev = bsdf.eval_lobes(wi, wo);
            let fa = fwd.total.to_array();
            let ra = rev.total.to_array();
            for c in 0..3 {
                max_recip = max_recip.max((fa[c] - ra[c]).abs() / fa[c].max(ra[c]).max(1.0));
            }
            let fl = fwd.lobes.unwrap();
            let rl = rev.lobes.unwrap();
            for (a, b) in [
                (fl.coat, rl.coat),
                (fl.specular, rl.specular),
                (fl.transmission, rl.transmission),
                (fl.subsurface, rl.subsurface),
                (fl.fuzz, rl.fuzz),
            ] {
                let aa = a.to_array();
                let ba = b.to_array();
                for c in 0..3 {
                    max_recip = max_recip.max((aa[c] - ba[c]).abs() / aa[c].max(ba[c]).max(1.0));
                }
            }
            for ch in fl
                .coat
                .to_array()
                .into_iter()
                .chain(fl.specular.to_array())
                .chain(fl.transmission.to_array())
            {
                max_continuous_glass_or_coat = max_continuous_glass_or_coat.max(ch.abs());
            }
            let es = fl.subsurface.to_array();
            max_subsurface_gb = max_subsurface_gb.max(es[1].abs()).max(es[2].abs());
        }

        println!(
            "Coated thin sheet neutral glass+coat + red subsurface (tw={transmission_weight}, fuzz_w={fuzz_weight}, spp={coated_spp}, seed={coated_seed}): total={total:?}, coat={coat:?}, spec={spec:?}, trans={trans:?}, sub={sub:?}, fuzz={fuzz:?}, sampled(coat={sampled_coat}, spec={sampled_specular}, trans={sampled_transmission}, sub={sampled_subsurface}, fuzz={sampled_fuzz}), cont_delta={continuous_delta_lobe_samples}, lobe_mismatch={sample_eval_lobe_mismatches}, neutral_err={max_neutral_chroma_err:.8}, cont_glass_coat={max_continuous_glass_or_coat:.8}, sub_gb={max_subsurface_gb:.8}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}"
        );

        assert!(
            report.conserves_energy(0.01),
            "coated tw={transmission_weight}, fuzz={fuzz_weight}: {report:?}"
        );
        assert!(
            coat[0] > 0.02 && (coat[0] - coat[1]).abs() < 1e-6 && (coat[0] - coat[2]).abs() < 1e-6,
            "coated tw={transmission_weight}, fuzz={fuzz_weight} coat not neutral: {coat:?}"
        );
        assert!(
            (spec[0] - spec[1]).abs() < 1e-6 && (spec[0] - spec[2]).abs() < 1e-6,
            "coated tw={transmission_weight}, fuzz={fuzz_weight} specular not neutral: {spec:?}"
        );
        assert!(
            (trans[0] - trans[1]).abs() < 1e-6 && (trans[0] - trans[2]).abs() < 1e-6,
            "coated tw={transmission_weight}, fuzz={fuzz_weight} transmission not neutral: {trans:?}"
        );
        if transmission_weight < 0.01 {
            assert!(
                spec[0] > 0.0 && spec[0] < 1e-4,
                "coated tw={transmission_weight}, fuzz={fuzz_weight} specular leaked subsurface: {spec:?}"
            );
            assert!(
                trans[0] > 0.0 && trans[0] < 1e-4,
                "coated tw={transmission_weight}, fuzz={fuzz_weight} transmission leaked subsurface: {trans:?}"
            );
        } else {
            assert!(
                spec[0] > 0.02,
                "coated tw={transmission_weight}, fuzz={fuzz_weight} specular too small: {spec:?}"
            );
            assert!(
                trans[0] > 0.25,
                "coated tw={transmission_weight}, fuzz={fuzz_weight} transmission too small: {trans:?}"
            );
            assert!(sampled_transmission > 0);
        }
        assert!(
            sub[0] > 0.05 && sub[1].abs() < 1e-6 && sub[2].abs() < 1e-6,
            "coated tw={transmission_weight}, fuzz={fuzz_weight} subsurface should hold red return: {sub:?}"
        );
        assert!(sampled_coat > 0);
        assert!(sampled_specular > 0);
        assert!(sampled_subsurface > 0);
        if fuzz_weight > 0.0 {
            assert!(sampled_fuzz > 0);
        } else {
            assert_eq!(sampled_fuzz, 0);
            assert_eq!(lobes.fuzz, Rgb::ZERO);
        }
        assert_eq!(
            continuous_delta_lobe_samples, 0,
            "coated tw={transmission_weight}, fuzz={fuzz_weight} sampled continuous coat/glass on delta-only layers"
        );
        assert_eq!(
            sample_eval_lobe_mismatches, 0,
            "coated tw={transmission_weight}, fuzz={fuzz_weight} sample.lobe disagreed with eval_lobes"
        );
        assert!(
            max_neutral_chroma_err < 1e-6,
            "coated tw={transmission_weight}, fuzz={fuzz_weight} neutral_err={max_neutral_chroma_err}"
        );
        assert_eq!(
            max_continuous_glass_or_coat, 0.0,
            "coated tw={transmission_weight}, fuzz={fuzz_weight} delta coat/glass leaked continuous value"
        );
        assert_eq!(
            max_subsurface_gb, 0.0,
            "coated tw={transmission_weight}, fuzz={fuzz_weight} subsurface leaked green/blue"
        );
        assert!(
            max_recip < 1e-5,
            "coated tw={transmission_weight}, fuzz={fuzz_weight} recip={max_recip}"
        );
        assert!(
            max_pdf_err < 1e-5,
            "coated tw={transmission_weight}, fuzz={fuzz_weight} pdf_err={max_pdf_err}"
        );
    }
}

#[test]
fn thin_film_subnormal_and_near_unit_coverage_preserves_finite_pdf_and_energy() {
    let subnormal = f32::from_bits(1);
    let near_unit = 1.0 - f32::EPSILON;
    let boundary_u = [
        0.0_f32,
        subnormal,
        1e-8_f32,
        5e-8_f32,
        1e-7_f32,
        0.5_f32,
        1.0 - 2.0 * f32::EPSILON,
        near_unit,
    ];
    let u_dirs = [[0.0_f32, 0.0], [0.25, 0.37], [0.75, 0.81], [0.999999, 0.5]];

    for thin_walled in [false, true] {
        for roughness in [0.0_f32, 0.2_f32] {
            for coverage in [subnormal, near_unit] {
                let bsdf = material(OpenPbrParams {
                    geometry_thin_walled: thin_walled,
                    specular_ior: 1.0,
                    specular_roughness: roughness,
                    transmission_weight: 1.0,
                    thin_film_weight: coverage,
                    ..OpenPbrParams::default()
                });

                // Exact 2-spp boundary seed check.
                let two_spp = white_furnace(&bsdf, &[0.0], 2, 3_052_579_836_232_902_212).unwrap();
                let s0 = &two_spp.samples[0];
                for ch in s0
                    .directional_albedo
                    .to_array()
                    .into_iter()
                    .chain(s0.radiance.to_array())
                {
                    assert!(
                        ch.is_finite() && ch >= 0.0,
                        "thin_walled={thin_walled}, r={roughness}, cov={coverage:e} non-finite 2-spp result: {s0:?}"
                    );
                }

                // Boundary u_lobe proposal & PDF positivity / consistency checks.
                let mut max_pdf_err = 0.0_f32;
                let mut min_positive_pdf = f32::INFINITY;
                for &u_lobe in &boundary_u {
                    for &u_dir in &u_dirs {
                        if let Some(sample) = bsdf.sample(Vec3::Z, u_lobe, u_dir) {
                            assert!(
                                sample.pdf.is_finite() && sample.pdf > 0.0,
                                "thin_walled={thin_walled}, r={roughness}, cov={coverage:e}, u={u_lobe:e}: non-positive pdf {sample:?}"
                            );
                            min_positive_pdf = min_positive_pdf.min(sample.pdf);
                            for ch in sample.value.to_array() {
                                assert!(
                                    ch.is_finite() && (ch / sample.pdf).is_finite(),
                                    "thin_walled={thin_walled}, r={roughness}, cov={coverage:e}, u={u_lobe:e}: non-finite weight {sample:?}"
                                );
                            }
                            if !sample.is_delta {
                                let queried = bsdf.pdf(Vec3::Z, sample.wi);
                                assert!(
                                    queried.is_finite() && queried > 0.0,
                                    "thin_walled={thin_walled}, r={roughness}, cov={coverage:e}: zero queried pdf for {sample:?}"
                                );
                                max_pdf_err = max_pdf_err.max(
                                    (sample.pdf - queried).abs() / sample.pdf.max(queried).max(1.0),
                                );
                            }
                        }
                    }
                }

                // Full furnace energy conservation check.
                let report =
                    white_furnace(&bsdf, &[0.0, 60.0_f32.to_radians()], 65_536, 0).unwrap();
                let a0 = report.samples[0].directional_albedo.to_array();
                let a60 = report.samples[1].directional_albedo.to_array();
                println!(
                    "Extreme thin-film coverage (sheet={thin_walled}, r={roughness}, cov={coverage:e}): 2spp_0deg={:?}, 65k_0deg={a0:?}, 65k_60deg={a60:?}, min_pdf={min_positive_pdf:.3e}, pdf_err={max_pdf_err:.8}",
                    s0.directional_albedo.to_array()
                );
                assert!(
                    report.conserves_energy(0.01),
                    "thin_walled={thin_walled}, r={roughness}, cov={coverage:e}: {report:?}"
                );
                for sample in &report.samples {
                    for ch in sample.directional_albedo.to_array() {
                        assert!(
                            ch.is_finite() && (0.99..=1.01).contains(&ch),
                            "thin_walled={thin_walled}, r={roughness}, cov={coverage:e} out of [0.99, 1.01]: {sample:?}"
                        );
                    }
                }
                assert!(
                    max_pdf_err < 1e-5,
                    "thin_walled={thin_walled}, r={roughness}, cov={coverage:e} pdf_err={max_pdf_err}"
                );
            }
        }
    }

    // Subnormal transmission_weight on opaque exterior blend must also keep positive PDF support.
    let subnormal_tw = material(OpenPbrParams {
        specular_weight: 0.0,
        specular_ior: 1.5,
        specular_roughness: 0.2,
        transmission_weight: subnormal,
        transmission_color: [0.0; 3],
        ..OpenPbrParams::default()
    });
    for &u_lobe in &boundary_u {
        if let Some(sample) = subnormal_tw.sample(Vec3::Z, u_lobe, [0.25, 0.37]) {
            assert!(sample.pdf.is_finite() && sample.pdf > 0.0, "{sample:?}");
            let queried = subnormal_tw.pdf(Vec3::Z, sample.wi);
            assert!(
                (sample.pdf - queried).abs() / sample.pdf.max(queried).max(1.0) < 1e-5,
                "sample={sample:?}, queried={queried}"
            );
        }
    }
    let tw_report = white_furnace(&subnormal_tw, &[0.0], 8192, 0).unwrap();
    assert!(tw_report.conserves_energy(0.01), "{tw_report:?}");
}

#[test]
fn thin_film_narrow_near_normal_critical_cone_conserves_energy() {
    let spp = 131_072_u32;
    let seed = 17_u64;
    let angles = [0.0_f32];

    for thin_walled in [false, true] {
        for film_ior in [0.0005_f32, 0.0003_f32] {
            let bsdf = material(OpenPbrParams {
                geometry_thin_walled: thin_walled,
                base_color: [1.0; 3],
                specular_roughness: 0.02,
                thin_film_weight: 1.0,
                thin_film_ior: film_ior,
                thin_film_thickness: 0.01,
                ..OpenPbrParams::default()
            });
            let report = white_furnace(&bsdf, &angles, spp, seed).unwrap();
            let a0 = report.samples[0].directional_albedo.to_array();
            let se0 = report.samples[0].standard_error.to_array();
            let lobes = report.samples[0].directional_albedo_lobes;
            let mut max_recip = 0.0_f32;
            let mut max_pdf_err = 0.0_f32;
            for i in 0..2048_u32 {
                let mut rng = SobolSampler::new([55, 56], i, 0);
                let wo = {
                    let w = sphere(rng.next_2d());
                    Vec3::new(w.x, w.y, w.z.abs().max(1e-4)).normalize()
                };
                let wi = {
                    let w = sphere(rng.next_2d());
                    Vec3::new(w.x, w.y, w.z.abs().max(1e-4)).normalize()
                };
                let fwd = bsdf.eval(wo, wi).to_array();
                let rev = bsdf.eval(wi, wo).to_array();
                for c in 0..3 {
                    max_recip =
                        max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
                }
                if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                    && !sample.is_delta
                {
                    let pdf = bsdf.pdf(wo, sample.wi);
                    max_pdf_err =
                        max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
                }
            }
            println!(
                "Near-normal thin-film critical cone (sheet={thin_walled}, film_ior={film_ior}, spp={spp}, seed={seed}): 0deg={a0:?} (SE {se0:?}), diff={:?}, spec={:?}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
                lobes.diffuse.to_array(),
                lobes.specular.to_array()
            );
            assert!(
                report.conserves_energy(0.01),
                "sheet={thin_walled}, film_ior={film_ior}: {report:?}"
            );
            for ch in a0 {
                assert!(
                    (0.99..=1.01).contains(&ch),
                    "sheet={thin_walled}, film_ior={film_ior} out of [0.99, 1.01]: a0={a0:?}"
                );
            }
            assert!(
                max_recip < 1e-5,
                "sheet={thin_walled}, film_ior={film_ior} recip={max_recip}"
            );
            assert!(
                max_pdf_err < 1e-5,
                "sheet={thin_walled}, film_ior={film_ior} pdf_err={max_pdf_err}"
            );
        }
    }

    // Smooth (r=0.0) and mixed smooth/rough (r=0.005) opaque solid & thin-walled at thin_film_ior=0.0003.
    for thin_walled in [false, true] {
        for roughness in [0.0_f32, 0.005_f32] {
            let bsdf = material(OpenPbrParams {
                geometry_thin_walled: thin_walled,
                base_color: [1.0; 3],
                specular_roughness: roughness,
                thin_film_weight: 1.0,
                thin_film_ior: 0.0003,
                thin_film_thickness: 0.01,
                ..OpenPbrParams::default()
            });
            let report = white_furnace(&bsdf, &angles, spp, seed).unwrap();
            let a0 = report.samples[0].directional_albedo.to_array();
            let se0 = report.samples[0].standard_error.to_array();
            let lobes = report.samples[0].directional_albedo_lobes;
            let mut max_recip = 0.0_f32;
            let mut max_pdf_err = 0.0_f32;
            for i in 0..2048_u32 {
                let mut rng = SobolSampler::new([57, 58], i, 0);
                let wo = {
                    let w = sphere(rng.next_2d());
                    Vec3::new(w.x, w.y, w.z.abs().max(1e-4)).normalize()
                };
                let wi = {
                    let w = sphere(rng.next_2d());
                    Vec3::new(w.x, w.y, w.z.abs().max(1e-4)).normalize()
                };
                let fwd = bsdf.eval(wo, wi).to_array();
                let rev = bsdf.eval(wi, wo).to_array();
                for c in 0..3 {
                    max_recip =
                        max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
                }
                if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                    && !sample.is_delta
                {
                    let pdf = bsdf.pdf(wo, sample.wi);
                    max_pdf_err =
                        max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
                }
            }
            println!(
                "Near-normal smooth/mixed opaque thin-film (sheet={thin_walled}, r={roughness}, film_ior=0.0003, spp={spp}, seed={seed}): 0deg={a0:?} (SE {se0:?}), diff={:?}, spec={:?}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
                lobes.diffuse.to_array(),
                lobes.specular.to_array()
            );
            assert!(
                report.conserves_energy(0.01),
                "sheet={thin_walled}, r={roughness}: {report:?}"
            );
            for ch in a0 {
                assert!(
                    (0.99..=1.01).contains(&ch),
                    "sheet={thin_walled}, r={roughness} out of [0.99, 1.01]: a0={a0:?}"
                );
            }
            assert!(
                max_recip < 1e-5,
                "sheet={thin_walled}, r={roughness} recip={max_recip}"
            );
            assert!(
                max_pdf_err < 1e-5,
                "sheet={thin_walled}, r={roughness} pdf_err={max_pdf_err}"
            );
        }
    }

    // Solid transmissive rough glass at thin_film_ior=0.0003, r=0.02 (consistent f64 refraction/proposal cosines).
    {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: false,
            transmission_weight: 1.0,
            specular_roughness: 0.02,
            thin_film_weight: 1.0,
            thin_film_ior: 0.0003,
            thin_film_thickness: 0.01,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &angles, spp, seed).unwrap();
        let a0 = report.samples[0].directional_albedo.to_array();
        let se0 = report.samples[0].standard_error.to_array();
        let lobes = report.samples[0].directional_albedo_lobes;
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([59, 60], i, 0);
            let wo = sphere(rng.next_2d());
            let wi = sphere(rng.next_2d());
            let (fwd, rev) = if wo.z.signum() == wi.z.signum() {
                (bsdf.eval(wo, wi).to_array(), bsdf.eval(wi, wo).to_array())
            } else {
                (
                    bsdf.eval_with_mode(wo, wi, TransportMode::Importance)
                        .to_array(),
                    bsdf.eval(wi, wo).to_array(),
                )
            };
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(wo, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "Near-normal solid transmissive thin-film (r=0.02, film_ior=0.0003, spp={spp}, seed={seed}): 0deg={a0:?} (SE {se0:?}), spec={:?}, trans={:?}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            lobes.specular.to_array(),
            lobes.transmission.to_array()
        );
        assert!(report.conserves_energy(0.01), "solid trans: {report:?}");
        for ch in a0 {
            assert!(
                (0.99..=1.01).contains(&ch),
                "solid trans out of [0.99, 1.01]: a0={a0:?}"
            );
        }
        assert!(max_recip < 1e-5, "solid trans recip={max_recip}");
        assert!(max_pdf_err < 1e-5, "solid trans pdf_err={max_pdf_err}");
    }
}

#[test]
fn thin_film_narrow_cone_delta_glass_and_metal_precision() {
    // Smooth solid and thin-walled glass: wo just past thin_film_ior=0.0003 must return unit TIR.
    let wo_tir = Vec3::new(0.00032, 0.0, 1.0).normalize();
    for thin_walled in [false, true] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: thin_walled,
            transmission_weight: 1.0,
            specular_roughness: 0.0,
            thin_film_weight: 1.0,
            thin_film_ior: 0.0003,
            thin_film_thickness: 0.01,
            ..OpenPbrParams::default()
        });
        let sample = bsdf.sample(wo_tir, 0.5, [0.5; 2]).unwrap();
        println!(
            "Smooth glass TIR (sheet={thin_walled}, wo=normalize(0.00032,0,1)): lobe={:?}, delta={}, pdf={}, value={:?}",
            sample.lobe,
            sample.is_delta,
            sample.pdf,
            sample.value.to_array()
        );
        assert!(sample.is_delta);
        assert_eq!(sample.lobe, LobeKind::SpecularReflection);
        assert!((sample.pdf - 1.0).abs() < 1e-6);
        for ch in sample.value.to_array() {
            assert!(
                (ch - 1.0).abs() < 1e-5,
                "sheet={thin_walled}: expected TIR 1.0, got {:?}",
                sample.value.to_array()
            );
        }

        // White furnace past critical angle at thin_film_ior=0.0002, theta=0.00022 rad.
        let glass_0002 = material(OpenPbrParams {
            geometry_thin_walled: thin_walled,
            transmission_weight: 1.0,
            specular_roughness: 0.0,
            thin_film_weight: 1.0,
            thin_film_ior: 0.0002,
            thin_film_thickness: 0.01,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&glass_0002, &[0.00022], 4096, 17).unwrap();
        let a0 = report.samples[0].directional_albedo.to_array();
        println!(
            "Smooth glass TIR furnace (sheet={thin_walled}, film_ior=0.0002, theta=0.00022): albedo={a0:?}"
        );
        assert!(report.conserves_energy(0.01), "{report:?}");
        for ch in a0 {
            assert!(
                (ch - 1.0).abs() < 1e-4,
                "sheet={thin_walled}: expected 1.0, got {a0:?}"
            );
        }
    }

    // Rough and smooth metal: f64 cosine retention avoids premature TIR jump between x=0.00024 and x=0.00025.
    let rough_metal = material(OpenPbrParams {
        specular_roughness: 0.02,
        base_metalness: 1.0,
        base_color: [0.04; 3],
        thin_film_weight: 1.0,
        thin_film_ior: 0.0003,
        thin_film_thickness: 0.01,
        ..OpenPbrParams::default()
    });
    let eval_at = |x: f32| {
        let wo = Vec3::new(x, 0.0, 1.0).normalize();
        let wi = Vec3::new(-x, 0.0, 1.0).normalize();
        rough_metal.eval(wo, wi).to_array()[0]
    };
    let r24 = eval_at(0.00024);
    let r25 = eval_at(0.00025);
    let r32 = eval_at(0.00032);
    println!(
        "Rough metal film eval (r=0.02, ior=0.0003): x=0.00024 -> {r24:.2}, x=0.00025 -> {r25:.2}, x=0.00032 -> {r32:.2}"
    );
    assert!(
        r25 / r24 < 1.25 && r24 > 1e4 && r25 < 1e5,
        "unexpected jump before critical boundary: r24={r24}, r25={r25}"
    );
    assert!(
        r32 > 4e5,
        "expected TIR past critical boundary at x=0.00032: r32={r32}"
    );

    let smooth_metal = material(OpenPbrParams {
        specular_roughness: 0.0,
        base_metalness: 1.0,
        base_color: [0.04; 3],
        thin_film_weight: 1.0,
        thin_film_ior: 0.0003,
        thin_film_thickness: 0.01,
        ..OpenPbrParams::default()
    });
    let delta_at = |x: f32| {
        let wo = Vec3::new(x, 0.0, 1.0).normalize();
        smooth_metal
            .sample(wo, 0.5, [0.5; 2])
            .unwrap()
            .value
            .to_array()[0]
    };
    let s24 = delta_at(0.00024);
    let s25 = delta_at(0.00025);
    let s32 = delta_at(0.00032);
    println!(
        "Smooth metal film delta (r=0.0, ior=0.0003): x=0.00024 -> {s24:.6}, x=0.00025 -> {s25:.6}, x=0.00032 -> {s32:.6}"
    );
    assert!(
        s25 / s24 < 1.25 && s25 < 0.2,
        "unexpected smooth metal jump before critical boundary: s24={s24}, s25={s25}"
    );
    assert!(
        (s32 - 1.0).abs() < 1e-5,
        "expected smooth metal TIR past critical boundary: s32={s32}"
    );
}

#[test]
fn thin_film_narrow_cone_subsurface_and_coated_sheet() {
    let spp = 131_072_u32;
    let seed = 17_u64;
    let angles = [0.0_f32];

    // Bilateral thin-walled subsurface with narrow thin-film critical cone across smooth, mixed, and rough.
    for roughness in [0.0_f32, 0.005_f32, 0.02_f32] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            base_color: [1.0; 3],
            subsurface_weight: 1.0,
            subsurface_color: [1.0; 3],
            specular_roughness: roughness,
            thin_film_weight: 1.0,
            thin_film_ior: 0.0003,
            thin_film_thickness: 0.01,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &angles, spp, seed).unwrap();
        let a0 = report.samples[0].directional_albedo.to_array();
        let se0 = report.samples[0].standard_error.to_array();
        let lobes = report.samples[0].directional_albedo_lobes;
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([61, 62], i, 0);
            let wo = sphere(rng.next_2d());
            let wi = sphere(rng.next_2d());
            let fwd = bsdf.eval(wo, wi).to_array();
            let rev = bsdf.eval(wi, wo).to_array();
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(wo, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "Thin-walled subsurface narrow cone (r={roughness}, film_ior=0.0003, spp={spp}, seed={seed}): 0deg={a0:?} (SE {se0:?}), sub={:?}, spec={:?}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            lobes.subsurface.to_array(),
            lobes.specular.to_array()
        );
        assert!(
            report.conserves_energy(0.01),
            "subsurface r={roughness}: {report:?}"
        );
        for ch in a0 {
            assert!(
                (0.99..=1.01).contains(&ch),
                "subsurface r={roughness} out of [0.99, 1.01]: a0={a0:?}"
            );
        }
        assert!(
            max_recip < 1e-5,
            "subsurface r={roughness} recip={max_recip}"
        );
        assert!(
            max_pdf_err < 1e-5,
            "subsurface r={roughness} pdf_err={max_pdf_err}"
        );
    }

    // Verify +/-g hemisphere reachability is preserved with thin-film survival CDF active.
    for g in [1.0_f32.next_down(), (-1.0_f32).next_up()] {
        for roughness in [0.0_f32, 0.02_f32] {
            let bsdf = material(OpenPbrParams {
                geometry_thin_walled: true,
                base_color: [1.0; 3],
                subsurface_weight: 1.0,
                subsurface_color: [1.0; 3],
                subsurface_scatter_anisotropy: g,
                specular_roughness: roughness,
                thin_film_weight: 1.0,
                thin_film_ior: 0.0003,
                thin_film_thickness: 0.01,
                ..OpenPbrParams::default()
            });
            let mut drew_r = false;
            let mut drew_t = false;
            for u0 in [0.0_f32, 0.5, 1.0 - f32::EPSILON, 1.0_f32.next_down()] {
                let sample = bsdf.sample(Vec3::Z, 0.0, [u0, 0.5]).unwrap();
                assert_eq!(sample.lobe, LobeKind::Subsurface);
                let queried = bsdf.pdf(Vec3::Z, sample.wi);
                assert!(
                    (sample.pdf - queried).abs() / sample.pdf.max(queried).max(1.0) < 1e-5,
                    "film sub g={g}, r={roughness}, u0={u0}: sample.pdf={} queried={queried}",
                    sample.pdf
                );
                if sample.wi.z > 0.0 {
                    drew_r = true;
                } else if sample.wi.z < 0.0 {
                    drew_t = true;
                }
            }
            assert!(
                drew_r && drew_t,
                "film sub g={g}, r={roughness}: drew_r={drew_r}, drew_t={drew_t}"
            );
        }
    }

    // Coated smooth thin sheet cavity quadrature and proposal across narrow critical cones.
    for film_ior in [0.0003_f32, 0.1_f32] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            base_color: [1.0; 3],
            subsurface_weight: 0.0,
            specular_roughness: 0.0,
            coat_weight: 1.0,
            coat_ior: 1.5,
            coat_darkening: 0.0,
            thin_film_weight: 1.0,
            thin_film_ior: film_ior,
            thin_film_thickness: 0.01,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&bsdf, &angles, spp, seed).unwrap();
        let a0 = report.samples[0].directional_albedo.to_array();
        let se0 = report.samples[0].standard_error.to_array();
        let normal_eval = bsdf.eval(Vec3::Z, Vec3::Z).to_array()[0];
        let normal_pdf = bsdf.pdf(Vec3::Z, Vec3::Z);
        let eval_pdf_ratio = normal_eval / normal_pdf;
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for i in 0..2048_u32 {
            let mut rng = SobolSampler::new([63, 64], i, 0);
            let wo = {
                let w = sphere(rng.next_2d());
                Vec3::new(w.x, w.y, w.z.abs().max(1e-4)).normalize()
            };
            let wi = {
                let w = sphere(rng.next_2d());
                Vec3::new(w.x, w.y, w.z.abs().max(1e-4)).normalize()
            };
            let fwd = bsdf.eval(wo, wi).to_array();
            let rev = bsdf.eval(wi, wo).to_array();
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(wo, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "Coated smooth sheet narrow cone (film_ior={film_ior}, spp={spp}, seed={seed}): 0deg={a0:?} (SE {se0:?}), normal_eval={normal_eval:.2}, normal_pdf={normal_pdf:.2}, ratio={eval_pdf_ratio:.4}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}"
        );
        assert!(
            report.conserves_energy(0.01),
            "coated sheet film_ior={film_ior}: {report:?}"
        );
        for ch in a0 {
            assert!(
                (0.99..=1.01).contains(&ch),
                "coated sheet film_ior={film_ior} out of [0.99, 1.01]: a0={a0:?}"
            );
        }
        assert!(
            normal_pdf > 0.0 && eval_pdf_ratio < 5.0,
            "coated sheet film_ior={film_ior} unbounded eval/pdf: eval={normal_eval}, pdf={normal_pdf}"
        );
        assert!(
            max_recip < 1e-5,
            "coated sheet film_ior={film_ior} recip={max_recip}"
        );
        assert!(
            max_pdf_err < 1e-5,
            "coated sheet film_ior={film_ior} pdf_err={max_pdf_err}"
        );
    }
}

#[test]
fn thin_film_coat_boundary_interior_fuzz_and_flat_mix_reachability() {
    // Coat mirror/legs and smooth thin-sheet cavity share precise_abs_z at coat_ior=0.0059.
    {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            specular_roughness: 0.0,
            transmission_weight: 1.0,
            coat_weight: 1.0,
            coat_darkening: 0.0,
            coat_ior: 0.0059,
            ..OpenPbrParams::default()
        });
        let wo = Vec3::new(0.005_899_999_3, 0.0, 0.999_982_6);
        let mut refl_sum = [0.0_f64; 3];
        let mut trans_sum = [0.0_f64; 3];
        let mut refl_draws = 0_u32;
        let mut trans_draws = 0_u32;
        let trials = 4096_u32;
        for i in 0..trials {
            let mut rng = SobolSampler::new([71, 72], i, 17);
            let sample = bsdf.sample(wo, rng.next_1d(), rng.next_2d()).unwrap();
            assert!(sample.is_delta);
            assert!(sample.pdf > 0.0);
            let val = sample.value.to_array();
            for c in 0..3 {
                let contrib = f64::from(val[c]) / f64::from(sample.pdf);
                if sample.wi.z > 0.0 {
                    refl_sum[c] += contrib;
                } else {
                    trans_sum[c] += contrib;
                }
            }
            if sample.wi.z > 0.0 {
                refl_draws += 1;
            } else {
                trans_draws += 1;
            }
        }
        let refl_est = refl_sum.map(|v| v / f64::from(trials));
        let trans_est = trans_sum.map(|v| v / f64::from(trials));
        let total_est: [f64; 3] = std::array::from_fn(|c| refl_est[c] + trans_est[c]);
        let theta = wo.x.atan2(wo.z);
        let events = delta_events(&bsdf, theta);
        let event_sum = events
            .iter()
            .fold(Rgb::ZERO, |acc, e| acc + e.weight)
            .to_array();
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for i in 0..512_u32 {
            let mut rng = SobolSampler::new([73, 74], i, 0);
            let a = sphere(rng.next_2d());
            let b = sphere(rng.next_2d());
            let fwd = bsdf.eval(a, b).to_array();
            let rev = bsdf.eval(b, a).to_array();
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(sample) = bsdf.sample(a, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(a, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "Coat critical boundary (coat_ior=0.0059, wo={wo:?}): refl_est={refl_est:?} ({refl_draws}), trans_est={trans_est:?} ({trans_draws}), total={total_est:?}, event_sum={event_sum:?}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}"
        );
        for c in 0..3 {
            assert!(
                (total_est[c] - 1.0).abs() < 1e-4,
                "expected unit total mass at coat critical boundary, got {total_est:?}"
            );
            assert!(
                (event_sum[c] - 1.0).abs() < 1e-5,
                "expected unit delta_events sum, got {event_sum:?}"
            );
        }
        assert!(max_recip < 1e-5, "coat boundary recip={max_recip}");
        assert!(max_pdf_err < 1e-5, "coat boundary pdf_err={max_pdf_err}");
    }

    // InteriorFuzzLayer uses f64 critical brackets and survival cone on solid glass.
    for film_ior in [0.0002_f32, 0.0003_f32] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: false,
            specular_roughness: 0.0,
            transmission_weight: 1.0,
            thin_film_weight: 1.0,
            thin_film_ior: film_ior,
            thin_film_thickness: 0.01,
            fuzz_weight: 1.0,
            fuzz_roughness: 1.0,
            ..OpenPbrParams::default()
        });
        let wo = Vec3::new(0.01, 0.0, -0.99995).normalize();
        let theta = PI - wo.x.atan2(-wo.z);
        let report = white_furnace(&bsdf, &[theta, PI], 8192, 17).unwrap();
        let a_tir = report.samples[0].directional_albedo.to_array();
        let a_norm = report.samples[1].directional_albedo.to_array();
        // Inside TIR, InteriorFuzzLayer must evaluate to exact zero.
        assert_eq!(
            bsdf.eval(wo, Vec3::new(0.0, 0.0, -1.0)),
            Rgb::ZERO,
            "film_ior={film_ior}: InteriorFuzzLayer leaked into TIR"
        );
        let mut max_recip = 0.0_f32;
        let mut max_pdf_err = 0.0_f32;
        for i in 0..1024_u32 {
            let mut rng = SobolSampler::new([75, 76], i, 0);
            let a = sphere(rng.next_2d());
            let b = sphere(rng.next_2d());
            let (fwd, rev) = if a.z.signum() == b.z.signum() {
                (bsdf.eval(a, b).to_array(), bsdf.eval(b, a).to_array())
            } else {
                (
                    bsdf.eval_with_mode(a, b, TransportMode::Importance)
                        .to_array(),
                    bsdf.eval(b, a).to_array(),
                )
            };
            for c in 0..3 {
                max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
            }
            if let Some(sample) = bsdf.sample(a, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let pdf = bsdf.pdf(a, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
            }
        }
        println!(
            "InteriorFuzz solid glass TIR (film_ior={film_ior}, 8192 spp, seed=17): tir_albedo={a_tir:?}, normal_albedo={a_norm:?}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}"
        );
        assert!(
            report.conserves_energy(0.01),
            "interior fuzz film_ior={film_ior}: {report:?}"
        );
        for ch in a_tir {
            assert!(
                (ch - 1.0).abs() < 1e-4,
                "interior fuzz film_ior={film_ior} TIR albedo={a_tir:?}"
            );
        }
        for ch in a_norm {
            assert!(
                (0.99..=1.01).contains(&ch),
                "interior fuzz film_ior={film_ior} normal albedo={a_norm:?}"
            );
        }
        assert!(max_recip < 1e-5, "interior fuzz recip={max_recip}");
        assert!(max_pdf_err < 1e-5, "interior fuzz pdf_err={max_pdf_err}");
    }

    // Flattened (region, group) 24-bit grid makes covered mirror reachable at thin_film_weight=1e-10.
    {
        let bsdf = material(OpenPbrParams {
            specular_ior: 1.0,
            specular_roughness: 0.0,
            thin_film_weight: 1e-10,
            ..OpenPbrParams::default()
        });
        let wo = Vec3::Z;
        let events = delta_events(&bsdf, 0.0);
        let mirror_event = events
            .iter()
            .find(|e| e.lobe == LobeKind::SpecularReflection)
            .expect("covered mirror delta event must exist");
        assert!(mirror_event.weight.luminance() > 0.0);

        let bin = (1.0_f64 / f64::from(1_u32 << 24)) as f32;
        let mut hit_mirror = None;
        let mut hit_diffuse = false;
        let mut max_pdf_err = 0.0_f32;
        for k in 0_u32..64 {
            let u_lobe = k as f32 * bin;
            let sample = bsdf.sample(wo, u_lobe, [0.5, 0.5]).unwrap();
            if sample.is_delta && sample.lobe == LobeKind::SpecularReflection {
                assert_eq!(sample.wi, wo);
                assert_eq!(sample.value, mirror_event.weight);
                assert!(sample.pdf > 0.0);
                hit_mirror = Some((k, sample.pdf, sample.value.to_array()));
            } else if !sample.is_delta {
                hit_diffuse = true;
                let queried = bsdf.pdf(wo, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - queried).abs() / sample.pdf.max(queried));
                assert_eq!(sample.value, bsdf.eval(wo, sample.wi));
            }
        }
        let (k, mirror_pdf, mirror_val) = hit_mirror.expect("covered mirror must be reachable");
        println!(
            "Flat (region, group) 24-bit grid (thin_film_weight=1e-10): hit covered mirror at bin={k}, pdf={mirror_pdf:.8e}, value={mirror_val:?}, hit_diffuse={hit_diffuse}, max_pdf_err={max_pdf_err:.8}"
        );
        assert!(hit_diffuse);
        assert!(max_pdf_err < 1e-6);
    }
}

#[test]
fn thin_film_bare_glass_flat_events_and_cone_edge_reachability() {
    // Bare solid glass and partial-film solid glass share precise_abs_z at specular_ior=0.01.
    {
        let wo = Vec3::new(0.0099995, 0.0, 0.99995).normalize();
        let theta = wo.x.atan2(wo.z);
        let bare = material(OpenPbrParams {
            specular_ior: 0.01,
            transmission_weight: 1.0,
            specular_roughness: 0.0,
            ..OpenPbrParams::default()
        });
        let events = delta_events(&bare, theta);
        let trans_event = events
            .iter()
            .find(|e| e.lobe == LobeKind::DielectricTransmission)
            .expect("bare smooth glass must have transmission impulse");
        assert!(
            trans_event.weight.to_array()[0] > 0.45,
            "unexpected bare transmission weight: {:?}",
            trans_event.weight
        );
        let mut refl_draws = 0_u32;
        let mut trans_draws = 0_u32;
        let mut total = [0.0_f64; 3];
        let trials = 4096_u32;
        for i in 0..trials {
            let mut rng = SobolSampler::new([81, 82], i, 17);
            let sample = bare
                .sample_with_mode(wo, rng.next_1d(), rng.next_2d(), TransportMode::Importance)
                .unwrap();
            assert!(sample.is_delta && sample.pdf > 0.0);
            if sample.wi.z > 0.0 {
                refl_draws += 1;
            } else {
                trans_draws += 1;
            }
            for (c, v) in sample.value.to_array().into_iter().enumerate() {
                total[c] += f64::from(v) / f64::from(sample.pdf);
            }
        }
        let est = total.map(|v| v / f64::from(trials));
        let half_film = material(OpenPbrParams {
            specular_ior: 0.01,
            transmission_weight: 1.0,
            specular_roughness: 0.0,
            thin_film_weight: 0.5,
            ..OpenPbrParams::default()
        });
        let report = white_furnace(&half_film, &[theta], 65_536, 17).unwrap();
        let a_half = report.samples[0].directional_albedo.to_array();
        println!(
            "Bare/half-film glass critical boundary (ior=0.01, wo={wo:?}): bare refl/trans={refl_draws}/{trans_draws}, bare_est={est:?}, half_film_65536={a_half:?}"
        );
        assert!(refl_draws > 0 && trans_draws > 0);
        for c in 0..3 {
            assert!((est[c] - 1.0).abs() < 1e-4, "bare_est={est:?}");
            assert!((a_half[c] - 1.0).abs() < 0.005, "half_film={a_half:?}");
        }
        assert!(report.conserves_energy(0.01), "{report:?}");
    }

    // Flat (region, group, event) 24-bit grid: rare bare transmission impulse at 1.0_f32.next_down().
    {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            transmission_weight: 1.0,
            specular_roughness: 0.0,
            specular_ior: 1.5,
            thin_film_ior: 0.4,
            thin_film_weight: 1.0_f32.next_down(),
            ..OpenPbrParams::default()
        });
        let wo = Vec3::new((1.0 - 0.01_f32 * 0.01).sqrt(), 0.0, 0.01);
        let theta = wo.x.atan2(wo.z);
        let events = delta_events(&bsdf, theta);
        let trans_event = events
            .iter()
            .find(|e| e.lobe == LobeKind::DielectricTransmission)
            .expect("bare transmission impulse must exist");
        assert!(trans_event.weight.luminance() > 0.0);

        let bin = (1.0_f64 / f64::from(1_u32 << 24)) as f32;
        let mut hit_refl = false;
        let mut hit_trans = None;
        for k in 0_u32..32 {
            for u_lobe in [k as f32 * bin, 1.0 - (k + 1) as f32 * bin] {
                if !(0.0..1.0).contains(&u_lobe) {
                    continue;
                }
                let sample = bsdf.sample(wo, u_lobe, [0.5, 0.5]).unwrap();
                assert!(sample.is_delta && sample.pdf > 0.0);
                if sample.lobe == LobeKind::SpecularReflection {
                    hit_refl = true;
                } else if sample.lobe == LobeKind::DielectricTransmission {
                    assert_eq!(sample.wi, -wo);
                    for (a, b) in sample
                        .value
                        .to_array()
                        .into_iter()
                        .zip(trans_event.weight.to_array())
                    {
                        assert!(
                            (a - b).abs() / b.max(1e-30) < 1e-5,
                            "sample={a:e}, delta_event={b:e}"
                        );
                    }
                    hit_trans = Some((u_lobe, sample.pdf, sample.value.to_array()));
                }
            }
        }
        let (u_hit, trans_pdf, trans_val) =
            hit_trans.expect("rare bare transmission impulse must be reachable on 24-bit grid");
        println!(
            "Rare bare sheet transmission impulse (w=1-2^-24, wo.z=0.01): hit at u={u_hit:.8}, pdf={trans_pdf:.8e}, value={trans_val:?}, hit_refl={hit_refl}"
        );
        assert!(hit_refl);
    }

    // Flat (region, group, event) 24-bit grid: matched sheet continuous reflection at tiny coverage.
    for transmission_weight in [0.0_f32, 1.0_f32] {
        for coverage in [1e-10_f32, f32::from_bits(1)] {
            let bsdf = material(OpenPbrParams {
                geometry_thin_walled: true,
                transmission_weight,
                specular_ior: 1.0,
                specular_roughness: 0.001,
                thin_film_weight: coverage,
                ..OpenPbrParams::default()
            });
            let wo = Vec3::Z;
            let pdf_normal = bsdf.pdf(wo, wo);
            assert!(pdf_normal > 0.0);

            let bin = (1.0_f64 / f64::from(1_u32 << 24)) as f32;
            let mut hit_cont_refl = None;
            let mut max_pdf_err = 0.0_f32;
            for k in 0_u32..64 {
                let u_lobe = k as f32 * bin;
                let sample = bsdf.sample(wo, u_lobe, [0.5, 0.5]).unwrap();
                if !sample.is_delta {
                    let queried = bsdf.pdf(wo, sample.wi);
                    max_pdf_err =
                        max_pdf_err.max((sample.pdf - queried).abs() / sample.pdf.max(queried));
                    assert_eq!(sample.value, bsdf.eval(wo, sample.wi));
                    if sample.lobe == LobeKind::SpecularReflection {
                        hit_cont_refl = Some((k, sample.pdf, queried));
                    }
                }
            }
            let (k_hit, s_pdf, q_pdf) = hit_cont_refl.unwrap_or_else(|| {
                panic!(
                    "matched sheet continuous reflection unreachable for trans={transmission_weight}, coverage={coverage:e}"
                )
            });
            println!(
                "Matched sheet continuous reflection (trans={transmission_weight}, coverage={coverage:e}): pdf(Z,Z)={pdf_normal:.8}, hit at bin={k_hit}, sample.pdf={s_pdf:.8}, queried={q_pdf:.8}, max_pdf_err={max_pdf_err:.8}"
            );
            assert!(max_pdf_err < 1e-6);
        }
    }

    // Transmitted subsurface sole bin at g=(-1.0_f32).next_up() and thin_film_ior=0.02 stays inside cone.
    {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: true,
            specular_roughness: 0.0,
            thin_film_weight: 1.0,
            thin_film_ior: 0.02,
            subsurface_weight: 0.1,
            subsurface_color: [1.0; 3],
            subsurface_scatter_anisotropy: (-1.0_f32).next_up(),
            ..OpenPbrParams::default()
        });
        let wo = Vec3::Z;
        let pdf_neg = bsdf.pdf(wo, -wo);
        assert!(pdf_neg > 0.0, "expected positive pdf(Z, -Z), got {pdf_neg}");
        let mut max_pdf_err = 0.0_f32;
        let mut min_sample_pdf = f32::INFINITY;
        for i in 0..1024_u32 {
            let v = match i {
                0 => 0.0,
                1 => 0.25,
                2 => 0.5,
                3 => 0.75,
                4 => 1.0_f32.next_down(),
                _ => SobolSampler::new([83, 84], i, 0).next_1d(),
            };
            let sample = bsdf
                .sample(wo, 0.0, [1.0_f32.next_down(), v])
                .unwrap_or_else(|| panic!("cone-edge sample returned None at v={v}"));
            assert_eq!(sample.lobe, LobeKind::Subsurface);
            assert!(!sample.is_delta);
            assert!(
                sample.wi.z < 0.0,
                "expected transmitted hemisphere, got {:?}",
                sample.wi
            );
            assert!(sample.pdf.is_finite() && sample.pdf > 0.0);
            let queried = bsdf.pdf(wo, sample.wi);
            max_pdf_err = max_pdf_err.max((sample.pdf - queried).abs() / sample.pdf.max(queried));
            min_sample_pdf = min_sample_pdf.min(sample.pdf);
            assert_eq!(sample.value, bsdf.eval(wo, sample.wi));
        }
        println!(
            "Sole transmitted subsurface cone-edge (film_ior=0.02, sub=0.1, g=-0.99999994): 1024/1024 Some, pdf(Z,-Z)={pdf_neg:.6e}, min_sample_pdf={min_sample_pdf:.6e}, max_pdf_err={max_pdf_err:.8}"
        );
        assert!(max_pdf_err < 1e-6);
    }
}

#[test]
fn thin_walled_near_critical_low_roughness_film_conserves_energy() {
    let bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        transmission_weight: 1.0,
        thin_film_weight: 1.0,
        specular_roughness: 0.001,
        thin_film_ior: 0.99,
        thin_film_thickness: 0.01,
        ..OpenPbrParams::default()
    });
    let angle = 0.99_f32.asin();
    let report = white_furnace(&bsdf, &[angle], 131_072, 1451).unwrap();
    let albedo = report.samples[0].directional_albedo.to_array();
    let se = report.samples[0].standard_error.to_array();
    let bracket_angles = [0.99_f32.next_down().asin(), 0.99_f32.next_up().asin()];
    let bracket_report = white_furnace(&bsdf, &bracket_angles, 65_536, 1451).unwrap();
    assert!(bracket_report.conserves_energy(0.01), "{bracket_report:?}");
    let mut max_recip = 0.0_f32;
    let mut max_pdf_err = 0.0_f32;
    let wo = Vec3::new(angle.sin(), 0.0, angle.cos()).normalize();
    for i in 0..2048_u32 {
        let mut rng = SobolSampler::new([85, 86], i, 0);
        let wi = sphere(rng.next_2d());
        let fwd = bsdf.eval(wo, wi).to_array();
        let rev = bsdf.eval(wi, wo).to_array();
        for c in 0..3 {
            max_recip = max_recip.max((fwd[c] - rev[c]).abs() / fwd[c].max(rev[c]).max(1.0));
        }
        if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
            && !sample.is_delta
        {
            let pdf = bsdf.pdf(wo, sample.wi);
            max_pdf_err = max_pdf_err.max((sample.pdf - pdf).abs() / sample.pdf.max(pdf).max(1.0));
        }
    }
    println!(
        "Near-critical low-roughness thin-walled film (ior=0.99, r=0.001, theta=asin(0.99), spp=131072, seed=1451): albedo={albedo:?}, se={se:?}, excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
        report.max_excess
    );
    assert!(report.conserves_energy(0.01), "{report:?}");
    for ch in albedo {
        assert!((0.99..=1.01).contains(&ch), "albedo={albedo:?}");
    }
    assert!(max_recip < 1e-5, "recip={max_recip}");
    assert!(max_pdf_err < 1e-5, "pdf_err={max_pdf_err}");
}

#[test]
fn smooth_film_non_normal_critical_angle_respects_tir() {
    let wo = Vec3::new(0.600_000_1, 0.0, 0.8);
    for thin_walled in [false, true] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: thin_walled,
            transmission_weight: 1.0,
            thin_film_weight: 1.0,
            specular_roughness: 0.0,
            thin_film_ior: 0.6,
            thin_film_thickness: 0.01,
            ..OpenPbrParams::default()
        });
        let sample = bsdf.sample(wo, 0.5, [0.5, 0.5]).unwrap();
        println!(
            "Non-normal critical angle TIR (thin_walled={thin_walled}, film_ior=0.6, wo={wo:?}): lobe={:?}, is_delta={}, pdf={:.6}, value={:?}",
            sample.lobe,
            sample.is_delta,
            sample.pdf,
            sample.value.to_array()
        );
        assert!(!bsdf.has_continuous_lobe(wo));
        for u in [0.0_f32, 0.5, 1.0_f32.next_down()] {
            let s = bsdf.sample(wo, u, [0.5, 0.5]).unwrap();
            assert_eq!(s.lobe, LobeKind::SpecularReflection);
            assert!(s.is_delta);
            assert!((s.pdf - 1.0).abs() < 1e-6);
            assert_eq!(s.value, Rgb::ONE);
        }
    }
}

#[test]
fn smooth_metal_with_fuzz_has_consistent_support_and_pdf() {
    let wo_zero = Vec3::new(0.91_f32.sqrt(), 0.0, 0.3);
    let wi_probe = Vec3::new(0.99, 0.0, 0.1).normalize();
    let wo_grazing = Vec3::new(0.99_f32.sqrt(), 0.0, 0.1);
    for thin_film_weight in [0.0_f32, 1.0] {
        let bsdf = material(OpenPbrParams {
            base_metalness: 1.0,
            specular_roughness: 0.0,
            fuzz_weight: 1.0,
            fuzz_roughness: 0.1,
            thin_film_weight,
            ..OpenPbrParams::default()
        });
        let has_zero = bsdf.has_continuous_lobe(wo_zero);
        let eval_zero = bsdf.eval(wo_zero, wi_probe);
        let pdf_zero = bsdf.pdf(wo_zero, wi_probe);
        let eval_rev = bsdf.eval(wi_probe, wo_zero);
        assert!(!has_zero, "thin_film_weight={thin_film_weight}");
        assert_eq!(eval_zero, Rgb::ZERO, "thin_film_weight={thin_film_weight}");
        assert_eq!(eval_rev, Rgb::ZERO, "thin_film_weight={thin_film_weight}");
        assert_eq!(pdf_zero, 0.0, "thin_film_weight={thin_film_weight}");

        let has_grazing = bsdf.has_continuous_lobe(wo_grazing);
        let eval_grazing = bsdf.eval(wo_grazing, wi_probe);
        let pdf_grazing = bsdf.pdf(wo_grazing, wi_probe);
        assert!(has_grazing, "thin_film_weight={thin_film_weight}");
        assert!(
            eval_grazing.to_array().into_iter().all(|c| c > 0.0),
            "thin_film_weight={thin_film_weight}: eval={eval_grazing:?}"
        );
        assert!(pdf_grazing > 0.0, "thin_film_weight={thin_film_weight}");

        let mut max_pdf_err = 0.0_f32;
        let mut max_recip = 0.0_f32;
        for i in 0..1024_u32 {
            let mut rng = SobolSampler::new([87, 88], i, 0);
            let wo = sphere(rng.next_2d());
            let wo = Vec3::new(wo.x, wo.y, wo.z.abs().max(1e-4)).normalize();
            let wi = sphere(rng.next_2d());
            let wi = Vec3::new(wi.x, wi.y, wi.z.abs().max(1e-4)).normalize();
            let fwd = bsdf.eval(wo, wi);
            let rev = bsdf.eval(wi, wo);
            for (a, b) in fwd.to_array().into_iter().zip(rev.to_array()) {
                max_recip = max_recip.max((a - b).abs() / a.max(b).max(1.0));
            }
            if fwd != Rgb::ZERO {
                assert!(
                    bsdf.has_continuous_lobe(wo),
                    "eval>0 with has_continuous_lobe==false at wo={wo:?}"
                );
                assert!(
                    bsdf.pdf(wo, wi) > 0.0,
                    "eval>0 with pdf==0 at wo={wo:?}, wi={wi:?}"
                );
            }
            if !bsdf.has_continuous_lobe(wo) {
                assert_eq!(fwd, Rgb::ZERO, "has_continuous_lobe==false but eval>0");
                assert_eq!(
                    bsdf.pdf(wo, wi),
                    0.0,
                    "has_continuous_lobe==false but pdf>0"
                );
            }
            if let Some(sample) = bsdf.sample(wo, rng.next_1d(), rng.next_2d())
                && !sample.is_delta
            {
                let queried = bsdf.pdf(wo, sample.wi);
                max_pdf_err =
                    max_pdf_err.max((sample.pdf - queried).abs() / sample.pdf.max(queried));
            }
        }
        let angles = [0.0_f32, 0.3_f32.acos(), 0.25_f32.acos(), 0.1_f32.acos()];
        let report = white_furnace(&bsdf, &angles, 65_536, 0).unwrap();
        println!(
            "Smooth metal + fuzz (w_film={thin_film_weight}, r_fuzz=0.1): wo(z=0.3) has={has_zero} eval={:?} pdf={pdf_zero:.6}, wo(z=0.1) has={has_grazing} eval={:?} pdf={pdf_grazing:.6}, excess={:.6}, recip={max_recip:.8}, pdf_err={max_pdf_err:.8}",
            eval_zero.to_array(),
            eval_grazing.to_array(),
            report.max_excess
        );
        assert!(report.conserves_energy(0.01), "{report:?}");
        assert!(max_recip < 1e-5, "recip={max_recip}");
        assert!(max_pdf_err < 1e-5, "pdf_err={max_pdf_err}");
    }

    // Thin-walled smooth metal + fuzz also matches across front and back faces.
    let sheet_bsdf = material(OpenPbrParams {
        geometry_thin_walled: true,
        base_metalness: 1.0,
        specular_roughness: 0.0,
        fuzz_weight: 1.0,
        fuzz_roughness: 0.1,
        thin_film_weight: 1.0,
        ..OpenPbrParams::default()
    });
    for sign in [1.0_f32, -1.0] {
        let wo_z = Vec3::new(wo_zero.x, 0.0, sign * wo_zero.z);
        let wi_p = Vec3::new(wi_probe.x, 0.0, sign * wi_probe.z);
        assert!(!sheet_bsdf.has_continuous_lobe(wo_z));
        assert_eq!(sheet_bsdf.eval(wo_z, wi_p), Rgb::ZERO);
        assert_eq!(sheet_bsdf.pdf(wo_z, wi_p), 0.0);
        let wo_g = Vec3::new(wo_grazing.x, 0.0, sign * wo_grazing.z);
        assert!(sheet_bsdf.has_continuous_lobe(wo_g));
        assert!(sheet_bsdf.eval(wo_g, wi_p) != Rgb::ZERO);
        assert!(sheet_bsdf.pdf(wo_g, wi_p) > 0.0);
    }
}

#[test]
fn smooth_matched_glass_near_unit_film_ior_agrees_between_solid_and_sheet() {
    let wo = Vec3::new(1.0, 0.0, 0.0002).normalize();
    let mut results = Vec::new();
    for thin_walled in [false, true] {
        let bsdf = material(OpenPbrParams {
            geometry_thin_walled: thin_walled,
            specular_ior: 1.0,
            transmission_weight: 1.0,
            specular_roughness: 0.0,
            thin_film_weight: 1.0,
            thin_film_ior: 1.0_f32.next_down(),
            thin_film_thickness: 0.01,
            ..OpenPbrParams::default()
        });
        let sample = bsdf.sample(wo, 0.5, [0.5, 0.5]).unwrap();
        println!(
            "Smooth matched glass near unit film IOR (thin_walled={thin_walled}, film_ior={:.9}): lobe={:?}, is_delta={}, pdf={:.6}, value={:?}",
            1.0_f32.next_down(),
            sample.lobe,
            sample.is_delta,
            sample.pdf,
            sample.value.to_array()
        );
        assert!(!bsdf.has_continuous_lobe(wo));
        for u in [0.0_f32, 0.5, 1.0_f32.next_down()] {
            let s = bsdf.sample(wo, u, [0.5, 0.5]).unwrap();
            assert_eq!(s.lobe, LobeKind::SpecularReflection);
            assert!(s.is_delta);
            assert!((s.pdf - 1.0).abs() < 1e-6);
            assert_eq!(s.value, Rgb::ONE);
        }
        results.push((sample.lobe, sample.value, sample.pdf));
    }
    assert_eq!(results[0], results[1]);
}

#[test]
fn emission_uses_nits_and_one_outgoing_layer_leg() {
    let base = OpenPbrParams {
        emission_luminance: 2.0 * 683.0,
        emission_color: [1.0, 0.5, 0.125],
        geometry_opacity: 0.5,
        ..diffuse(0.0)
    };
    let bare = material(base.clone());
    assert_eq!(bare.emission(), Rgb::new(2.0, 1.0, 0.25));
    assert_eq!(bare.opacity(), 0.5);
    assert_eq!(bare.coated_emission(Vec3::Z), bare.emission());
    assert_eq!(material(diffuse(0.0)).emission(), Rgb::ZERO);
    for invalid in [-1.0, f32::INFINITY, f32::NAN] {
        assert!(
            OpenPbrBsdf::new(&OpenPbrParams {
                emission_luminance: invalid,
                ..base.clone()
            })
            .is_err()
        );
        assert!(
            OpenPbrBsdf::new(&OpenPbrParams {
                emission_color: [1.0, invalid, 0.0],
                ..base.clone()
            })
            .is_err()
        );
    }
    let coat = OpenPbrParams {
        coat_weight: 1.0,
        coat_color: [0.25, 1.0, 1.0],
        coat_ior: 1.5,
        coat_roughness: 0.0,
        ..base
    };
    let coated = material(coat.clone());
    for (actual, expected) in coated
        .coated_emission(Vec3::Z)
        .to_array()
        .into_iter()
        .zip([0.96, 0.96, 0.24])
    {
        assert!((actual - expected).abs() < 1e-5);
    }
    let layered = material(OpenPbrParams {
        fuzz_weight: 0.75,
        fuzz_color: [1.0; 3],
        ..coat
    });
    let grazing = Vec3::new(1.0, 0.0, 0.025).normalize();
    let coated_grazing = coated.coated_emission(grazing);
    let layered_grazing = layered.coated_emission(grazing);
    assert_eq!(layered_grazing, layered.coated_emission(-grazing));
    assert!(layered_grazing.to_array()[0] < coated_grazing.to_array()[0]);
    assert!(coated_grazing.to_array()[0] < coated.coated_emission(Vec3::Z).to_array()[0]);
    assert!(layered.coated_emission(Vec3::X).is_finite());
}

#[test]
fn straight_sheet_visibility_uses_the_sampled_delta_value() {
    let params = OpenPbrParams {
        geometry_thin_walled: true,
        coat_weight: 0.6,
        coat_color: [0.4, 0.75, 1.0],
        coat_roughness: 0.0,
        fuzz_weight: 0.4,
        fuzz_color: [1.0; 3],
        thin_film_weight: 0.5,
        ..glass(0.0)
    };
    let sheet = material(params.clone());
    for sign in [-1.0, 1.0] {
        let wo = Vec3::new(0.6, 0.0, sign * 0.8);
        let sampled = (0..512)
            .filter_map(|i| sheet.sample(wo, (i as f32 + 0.5) / 512.0, [0.4, 0.6]))
            .find(|s| s.is_delta && s.wi.dot(-wo) > 0.9999)
            .expect("straight transmission lobe");
        for (sample, visibility) in sampled
            .value
            .to_array()
            .into_iter()
            .zip(sheet.straight_transmission(wo).to_array())
        {
            assert!(
                (sample - visibility).abs() < 1e-6,
                "{sample} != {visibility}"
            );
        }
    }
    for params in [
        OpenPbrParams {
            specular_roughness: 0.35,
            ..params.clone()
        },
        OpenPbrParams {
            geometry_thin_walled: false,
            ..params
        },
    ] {
        assert_eq!(material(params).straight_transmission(Vec3::Z), Rgb::ZERO);
    }
}

#[test]
fn emission_preserves_small_luminance_times_large_color() {
    let emission_luminance = 1e-43;
    let emission_color = [1e38, 0.5e38, 0.0];
    let bsdf = material(OpenPbrParams {
        emission_luminance,
        emission_color,
        ..diffuse(0.0)
    });
    let actual = bsdf.emission().to_array();
    assert_eq!(
        actual,
        emission_color
            .map(|channel| { (f64::from(channel) * f64::from(emission_luminance) / 683.0) as f32 })
    );
    assert!((actual[0] - 1.46e-8).abs() < 1e-10);
}
