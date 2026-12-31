//! Physical and API regression tests for the OpenPBR core.

use std::f32::consts::{PI, TAU};

use physalis_bsdf::diagnostics::{FurnaceReport, lobe_cross_section, white_furnace};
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
