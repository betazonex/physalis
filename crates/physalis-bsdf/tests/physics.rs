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
    OpenPbrBsdf::new(&params).expect("finite material")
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
fn white_furnace_layered_diffuse_and_dielectric() {
    for roughness in [0.0, 0.02, 0.25, 0.5, 0.8, 1.0] {
        let bsdf = material(OpenPbrParams {
            base_color: [1.0; 3],
            base_diffuse_roughness: 0.65,
            specular_roughness: roughness,
            ..OpenPbrParams::default()
        });
        let report = furnace(&bsdf, &ANGLES);
        println!("Layered {roughness}: {:?}", albedos(&report));
        assert!(report.conserves_energy(0.009), "{report:?}");
    }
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
