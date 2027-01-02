use physalis_bsdf::diagnostics::{FurnaceReport, FurnaceSample, FurnaceSweep, delta_events};
use physalis_bsdf::{BsdfEval, LobeValues, OpenPbrBsdf, OpenPbrParams};
use physalis_math::Rgb;

use super::*;
use crate::diagnostics_worker::Stage;

fn near(actual: f32, expected: f32) {
    assert!((actual - expected).abs() < 1e-4, "{actual} != {expected}");
}

#[test]
fn labels_preserve_small_fresnel_weights_and_distinguish_linear_rings() {
    let glass = OpenPbrBsdf::new(&OpenPbrParams {
        base_weight: 0.0,
        transmission_weight: 1.0,
        specular_roughness: 0.0,
        specular_ior: 1.01,
        ..OpenPbrParams::default()
    })
    .unwrap();
    let reflection = delta_events(&glass, 0.0)
        .into_iter()
        .find(|event| event.lobe == LobeKind::SpecularReflection)
        .unwrap();
    let weight = tick_text(f64::from(reflection.weight.to_array()[0]));
    assert_eq!(weight, "2.475e-5");
    let linear = RadialScale::new(0.022, false);
    let labels = [0.25, 0.5, 0.75, 1.0].map(|fraction| tick_text(linear.tick(fraction)));
    assert_eq!(labels, ["0.0055", "0.011", "0.0165", "0.022"]);
}

#[test]
fn polar_cardinal_angles_map_both_hemispheres_with_logical_coordinates() {
    let map = PolarTransform::new(Size::new(360.0, 240.0)).unwrap();
    for (angle, x, y) in [
        (0.0, 0.0, -1.0),
        (45.0, 0.5_f32.sqrt(), -0.5_f32.sqrt()),
        (90.0, 1.0, 0.0),
        (135.0, 0.5_f32.sqrt(), 0.5_f32.sqrt()),
        (180.0, 0.0, 1.0),
        (-90.0, -1.0, 0.0),
    ] {
        let point = map.at(angle, 1.0).unwrap();
        near(point.x, map.center.x + x * map.radius);
        near(point.y, map.center.y + y * map.radius);
    }
    assert_eq!(map.at(60.0, 0.0), Some(map.center));
    assert!(map.at(f32::INFINITY, 1.0).is_none());
    assert!(map.at(60.0, f32::NAN).is_none());
}

#[test]
fn both_plots_reject_degenerate_nonfinite_and_tiny_bounds() {
    for size in [
        Size::ZERO,
        Size::new(-10.0, 400.0),
        Size::new(400.0, 1.0),
        Size::new(10.0, 20.0),
        Size::new(400.0, f32::INFINITY),
        Size::new(f32::NAN, 200.0),
    ] {
        assert!(PolarTransform::new(size).is_none(), "{size:?}");
        assert!(FurnaceTransform::new(size, 1.0).is_none(), "{size:?}");
    }
}

#[test]
fn radial_scales_are_finite_monotonic_and_label_their_floor() {
    let linear = RadialScale::new(40.0, false);
    near(linear.fraction(10.0), 0.25);
    assert_eq!(linear.tick(0.5), 20.0);
    near(linear.fraction(f32::MAX), 1.0);
    let log = RadialScale::new(100.0, true);
    near(log.fraction(0.01), 0.0);
    near(log.fraction(0.1), 0.25);
    near(log.fraction(1.0), 0.5);
    near(log.fraction(10.0), 0.75);
    near(log.fraction(100.0), 1.0);
    assert_eq!(log.tick(0.0), 0.01);
    assert_eq!(log.tick(0.5), 1.0);
    for invalid in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert_eq!(linear.fraction(invalid), 0.0);
        assert_eq!(log.fraction(invalid), 0.0);
        assert!(RadialScale::new(invalid, true).tick(0.0).is_finite());
    }
    assert_eq!(log.fraction(f32::MIN_POSITIVE), 0.0);
}

#[test]
fn polar_weights_each_sample_by_absolute_outgoing_cosine_and_filters_its_scale() {
    let lobes = LobeValues {
        diffuse: Rgb::ONE,
        metallic: Rgb::ONE * 8.0,
        ..LobeValues::default()
    };
    let sample = LobeSample {
        angle: 120_f32.to_radians(),
        outgoing: Vec3::new(0.75_f32.sqrt(), 0.0, -0.5),
        value: lobes.total(),
        breakdown: BsdfEval {
            total: lobes.total(),
            lobes: Some(lobes),
        },
        cosine_weighted: BsdfEval {
            total: lobes.total(),
            lobes: Some(lobes),
        },
    };
    let diffuse = Curve::Lobe(LobeKind::Diffuse);
    near(diffuse.value(&sample, false), 1.0);
    near(diffuse.value(&sample, true), 0.5);
    near(Curve::Total.value(&sample, true), 4.5);
    let mut options = PolarOptions::default();
    let slice = LobeSlice {
        incident: Vec3::Z,
        samples: vec![sample],
    };
    near(radial_scale(Some(&slice), options).peak as f32, 9.0);
    options.set_visible(Curve::Total, false);
    options.set_visible(Curve::Lobe(LobeKind::Metallic), false);
    near(radial_scale(Some(&slice), options).peak as f32, 1.0);
    options.weighted = true;
    near(radial_scale(Some(&slice), options).peak as f32, 0.5);
}

#[test]
fn smooth_metal_and_glass_impulses_keep_directions_weights_and_lobe_filters() {
    let theta_degrees = 30.0_f32;
    let theta = theta_degrees.to_radians();
    let options = PolarOptions::default();
    let map = PolarTransform::new(Size::new(320.0, 240.0)).unwrap();
    let material = OpenPbrParams {
        base_color: [1.0; 3],
        base_metalness: 1.0,
        specular_roughness: 1e-4,
        ..OpenPbrParams::default()
    };
    let mirror = OpenPbrBsdf::new(&material).unwrap();
    let data = PolarData {
        theta_degrees,
        slice: None,
        events: delta_events(&mirror, theta),
    };
    let [reflection] = data.events.as_slice() else {
        panic!("expected one mirror impulse")
    };
    assert_eq!(reflection.lobe, LobeKind::Metallic);
    near(reflection.weight.luminance(), 1.0);
    let point = map.direction(reflection.direction, 1.0).unwrap();
    assert!(point.x < map.center.x && point.y < map.center.y);

    let glass = OpenPbrBsdf::new(&OpenPbrParams {
        base_metalness: 0.0,
        transmission_weight: 1.0,
        specular_roughness: 0.0,
        ..material
    })
    .unwrap();
    let events = delta_events(&glass, theta);
    let transmitted = events
        .iter()
        .find(|event| event.lobe == LobeKind::DielectricTransmission)
        .unwrap();
    let reflected = events
        .iter()
        .find(|event| event.lobe == LobeKind::SpecularReflection)
        .unwrap();
    let transmitted_point = map.direction(transmitted.direction, 1.0).unwrap();
    assert!(transmitted_point.x < map.center.x && transmitted_point.y > map.center.y);
    assert!(reflected.weight.luminance() > 0.0);
    assert!(transmitted.weight.luminance() > 0.0);
    near((transmitted.weight + reflected.weight).luminance(), 1.0);
    let data = PolarData {
        theta_degrees,
        slice: None,
        events,
    };
    assert_eq!(visible_events(&data, options).count(), 2);
    let mut options = options;
    options.set_visible(Curve::Lobe(LobeKind::DielectricTransmission), false);
    assert_eq!(
        visible_events(&data, options).next().unwrap().lobe,
        LobeKind::SpecularReflection
    );
    assert!(delta_events(&glass, 90_f32.to_radians()).is_empty());
}

#[test]
fn cartesian_reference_and_symmetric_standard_error_have_expected_geometry() {
    let map = FurnaceTransform::new(Size::new(300.0, 157.0), 2.0).unwrap();
    let unit = map.at(0.0, 1.0).unwrap();
    near(unit.x, map.left);
    near(unit.y, map.top + map.height * 0.5);
    let right = map.at(90.0, 1.0).unwrap();
    near(right.x, map.left + map.width);
    near(right.y, unit.y);
    let (lower, upper) = map
        .error_bar(
            60.0,
            Estimate {
                mean: 1.0,
                error: 0.25,
            },
        )
        .unwrap();
    near(lower.x, upper.x);
    near(lower.y - unit.y, map.height / 8.0);
    near(unit.y - upper.y, map.height / 8.0);
    assert!(
        map.error_bar(
            60.0,
            Estimate {
                mean: 1.0,
                error: f32::NAN
            }
        )
        .is_none()
    );
    assert!(map.at(f32::NAN, 1.0).is_none());
    let extreme = Estimate {
        mean: f32::MAX,
        error: f32::MAX,
    };
    let map = FurnaceTransform::new(Size::new(300.0, 157.0), extreme.upper()).unwrap();
    let (low, high) = map.error_bar(90.0, extreme).unwrap();
    assert!(low.y.is_finite() && high.y.is_finite());
}

#[test]
fn chart_uses_exterior_samples_but_badge_uses_full_report_and_cli_tolerance() {
    let sample = FurnaceSample {
        outgoing: Vec3::Z,
        radiance: Rgb::ONE,
        directional_albedo: Rgb::new(0.9, 0.8, 0.7),
        standard_error: Rgb::new(0.01, 0.02, 0.03),
        sample_count: 8192,
        directional_albedo_lobes: LobeValues::default(),
    };
    let mut data = FurnaceData {
        stage: Stage::Refined,
        sweep: FurnaceSweep {
            report: FurnaceReport {
                samples: vec![sample; 8],
                max_excess: TOLERANCE,
            },
            luminance_standard_error: vec![0.016; 8],
        },
    };
    let points: Vec<_> = exterior(&data).collect();
    assert_eq!(
        points.iter().map(|(angle, _)| *angle).collect::<Vec<_>>(),
        [0.0, 30.0, 60.0, 80.0]
    );
    assert_eq!(
        points[0].1.map(|channel| channel.error),
        [0.01, 0.02, 0.03, 0.016]
    );
    assert!(furnace_verdict(&data));
    data.sweep.report.max_excess = f32::from_bits(TOLERANCE.to_bits() + 1);
    assert!(!furnace_verdict(&data));
}

#[test]
fn coat_and_fuzz_filters_control_curves_scale_and_coincident_impulses() {
    let coat = Curve::Lobe(LobeKind::Coat);
    let fuzz = Curve::Lobe(LobeKind::Fuzz);
    let metal = Curve::Lobe(LobeKind::Metallic);
    let mut options = PolarOptions::default();
    assert_eq!(visible_curves(options).last(), Some(Curve::Total));

    let lobes = LobeValues {
        coat: Rgb::ONE * 4.0,
        fuzz: Rgb::ONE * 2.0,
        ..LobeValues::default()
    };
    let eval = BsdfEval {
        total: lobes.total(),
        lobes: Some(lobes),
    };
    let sample = LobeSample {
        angle: 0.0,
        outgoing: Vec3::Z,
        value: eval.total,
        breakdown: eval,
        cosine_weighted: eval,
    };
    let slice = LobeSlice {
        incident: Vec3::Z,
        samples: vec![sample],
    };
    options.set_visible(Curve::Total, false);
    let curves: Vec<_> = visible_curves(options)
        .map(|curve| curve.value(&sample, false))
        .filter(|&value| value > 0.0)
        .collect();
    assert_eq!(curves.len(), 2);
    near(curves[0], 4.0);
    near(curves[1], 2.0);
    near(radial_scale(Some(&slice), options).peak as f32, 4.0);
    options.set_visible(coat, false);
    near(radial_scale(Some(&slice), options).peak as f32, 2.0);
    options.set_visible(fuzz, false);
    assert!(!visible_curves(options).any(|curve| curve == coat || curve == fuzz));

    let bsdf = OpenPbrBsdf::new(&OpenPbrParams {
        base_metalness: 1.0,
        specular_roughness: 0.0,
        coat_weight: 0.5,
        coat_roughness: 0.0,
        ..OpenPbrParams::default()
    })
    .unwrap();
    let data = PolarData {
        theta_degrees: 30.0,
        slice: Some(slice),
        events: delta_events(&bsdf, 30.0_f32.to_radians()),
    };
    assert_eq!(data.events.len(), 2);
    assert_eq!(data.events[0].direction, data.events[1].direction);
    assert_eq!(
        visible_events(&data, options).next().unwrap().lobe,
        LobeKind::Metallic
    );
    options.set_visible(coat, true);
    assert_eq!(visible_events(&data, options).count(), 2);
    options.set_visible(metal, false);
    assert_eq!(
        visible_events(&data, options).next().unwrap().lobe,
        LobeKind::Coat
    );
}

#[test]
fn polar_subsurface_curve_captures_thin_walled_transmission_and_visibility() {
    let leaf = OpenPbrBsdf::new(&OpenPbrParams {
        base_color: [0.2, 0.5, 0.15],
        specular_weight: 0.2,
        subsurface_weight: 0.8,
        subsurface_color: [0.45, 0.8, 0.2],
        geometry_thin_walled: true,
        ..OpenPbrParams::default()
    })
    .unwrap();
    let slice =
        physalis_bsdf::diagnostics::adaptive_lobe_cross_section(&leaf, 30.0_f32.to_radians(), 180)
            .unwrap();
    let subsurface = Curve::Lobe(LobeKind::Subsurface);
    assert!(
        slice
            .samples
            .iter()
            .any(|sample| sample.outgoing.z < 0.0 && subsurface.value(sample, false) > 0.0)
    );
    let mut options = PolarOptions::default();
    for curve in Curve::ALL {
        options.set_visible(curve, curve == subsurface);
    }
    let scale = radial_scale(Some(&slice), options);
    assert!(scale.peak > 0.01);
    options.set_visible(subsurface, false);
    assert!(radial_scale(Some(&slice), options).peak <= 1e-11);
}

#[test]
fn furnace_lobe_curves_expose_coat_fuzz_and_subsurface_albedo_and_toggles() {
    let mut options = FurnaceOptions::default();
    for lobe in FURNACE_LOBE_CURVES {
        assert!(options.visible(lobe));
        options.set_visible(lobe, false);
        assert!(!options.visible(lobe));
        options.set_visible(lobe, true);
    }
    assert!(!options.visible(LobeKind::Diffuse));

    let angles = FURNACE_ANGLES_DEGREES.map(f32::to_radians);
    let cases = [
        (
            LobeKind::Coat,
            OpenPbrParams {
                base_color: [0.2; 3],
                coat_weight: 1.0,
                coat_roughness: 0.15,
                coat_ior: 1.6,
                ..OpenPbrParams::default()
            },
        ),
        (
            LobeKind::Fuzz,
            OpenPbrParams {
                base_color: [0.15; 3],
                fuzz_weight: 1.0,
                fuzz_color: [0.85, 0.4, 0.5],
                fuzz_roughness: 0.5,
                ..OpenPbrParams::default()
            },
        ),
        (
            LobeKind::Subsurface,
            OpenPbrParams {
                base_color: [0.2, 0.5, 0.2],
                subsurface_weight: 0.85,
                subsurface_color: [0.4, 0.8, 0.3],
                geometry_thin_walled: true,
                ..OpenPbrParams::default()
            },
        ),
    ];
    for (lobe, params) in cases {
        let bsdf = OpenPbrBsdf::new(&params).unwrap();
        let sweep = physalis_bsdf::diagnostics::white_furnace_with_cancel_check(
            &bsdf,
            &angles,
            256,
            0,
            || false,
        )
        .unwrap();
        let data = FurnaceData {
            stage: Stage::Preview,
            sweep,
        };
        let series = furnace_lobe_series(&data, lobe);
        assert_eq!(series.len(), 4);
        assert_eq!(
            series.iter().map(|&(a, _)| a).collect::<Vec<_>>(),
            [0.0, 30.0, 60.0, 80.0]
        );
        assert!(
            series.iter().any(|&(_, albedo)| albedo > 0.01),
            "expected nonzero furnace lobe series for {lobe:?}: {series:?}"
        );
        for (&(angle, value), sample) in series.iter().zip(&data.sweep.report.samples) {
            assert!(angle <= 90.0);
            near(value, sample.directional_albedo_lobes.get(lobe).luminance());
        }
    }
}
