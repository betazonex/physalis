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
                    let mirror = bsdf.sample(wo, 0.999, [0.5; 2]).unwrap();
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
            specular_ior_level: 1.0,
            ..OpenPbrParams::default()
        });
        let mirror = bsdf.sample(wo, 0.999, [0.5; 2]).unwrap();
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
        specular_ior_level: 1.0,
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
            specular_ior_level: 1.0,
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
        let reflection = smooth.sample(Vec3::Z, 0.9999, [0.5; 2]).unwrap();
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
    let exterior = black.sample(Vec3::Z, 0.999, [0.5; 2]).unwrap();
    assert_eq!(exterior.lobe, LobeKind::DielectricTransmission);
    assert_eq!(exterior.pdf, 1.0);
    close(exterior.value, Rgb::ONE * (0.96 / 2.25), 1e-6);

    let tint = [0.0, 0.25, 0.5];
    let tinted_smooth = material(OpenPbrParams {
        specular_color: tint,
        ..glass(0.0)
    });
    let reflection = tinted_smooth.sample(Vec3::Z, 0.999, [0.5; 2]).unwrap();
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
        specular_ior_level: 1.0,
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
    let reflected = bsdf.sample(Vec3::Z, 0.99, [0.3, 0.7]).unwrap();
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
        specular_ior_level: 0.25,
        ..glass(0.0)
    });
    let bounce = adjusted.sample(Vec3::Z, 0.999, [0.5; 2]).unwrap();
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
    let reflection = bsdf.sample(Vec3::Z, 0.99, [0.4; 2]).unwrap();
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
                &mut bad.specular_ior_level,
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
        ("specular_weight", serde_json::json!(1.1)),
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
