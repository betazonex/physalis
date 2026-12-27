//! End-to-end tests for the CPU integrator and its recorded paths.

use physalis_bsdf::{LobeKind, OpenPbrParams};
use physalis_math::{Rgb, Vec3};
use physalis_render::{
    CompiledScene, PixelTrace, RenderConfig, SamplerKind, TerminateReason, render,
    render_pixel_trace,
};
use physalis_scene::{
    Camera, DirectionalLight, EnvironmentMap, Light, PointLight, Scene, TriangleAreaLight,
    TriangleMesh,
};

fn diffuse() -> OpenPbrParams {
    OpenPbrParams {
        base_color: [1.0; 3],
        specular_weight: 0.0,
        ..OpenPbrParams::default()
    }
}

fn conductor() -> OpenPbrParams {
    OpenPbrParams {
        base_color: [1.0; 3],
        base_metalness: 1.0,
        specular_roughness: 0.45,
        ..OpenPbrParams::default()
    }
}

fn glass() -> OpenPbrParams {
    OpenPbrParams {
        base_color: [1.0; 3],
        specular_roughness: 0.0,
        transmission_weight: 1.0,
        ..OpenPbrParams::default()
    }
}

fn sphere(center: Vec3, material_index: usize) -> TriangleMesh {
    TriangleMesh::uv_sphere(center, 1.0, 40, 20, material_index).unwrap()
}

fn area_light() -> Light {
    Light::TriangleArea(TriangleAreaLight {
        vertices: [
            Vec3::new(-0.45, -0.35, 1.6),
            Vec3::new(0.0, 0.45, 1.6),
            Vec3::new(0.45, -0.35, 1.6),
        ],
        radiance: Rgb::ONE * 40.0,
        two_sided: false,
    })
}

fn bits(color: Rgb) -> [u32; 3] {
    color.to_array().map(f32::to_bits)
}

fn assert_valid_trace(trace: &PixelTrace) {
    let weight = |w: f32| assert!((0.0..=1.0).contains(&w));
    for (i, path) in trace.samples.iter().enumerate() {
        assert_eq!(path.sample_index, i);
        assert!(path.primary_ray.ray.is_valid());
        assert!(path.radiance.is_finite());
        for bounce in &path.hits {
            assert!(bounce.hit.position.is_finite());
            assert!(bounce.hit.geometric_normal.is_normalized());
            assert!(bounce.hit.shading_normal.is_normalized());
            if let Some(event) = bounce.nee {
                assert!(event.direction.is_normalized());
                assert!(event.distance.is_none_or(|d| d.is_finite() && d > 0.0));
                assert!(event.bsdf.is_finite() && event.radiance.is_finite());
                assert!(event.pdf.is_finite() && event.pdf > 0.0);
                assert!(event.bsdf_pdf.is_finite() && event.bsdf_pdf >= 0.0);
                assert!(event.contribution.is_finite());
                weight(event.mis_weight);
            }
            if let Some(event) = bounce.scatter {
                assert!(event.wi.is_normalized() && event.wo.is_normalized());
                assert!(event.bsdf.is_finite() && event.throughput.is_finite());
                assert!(event.pdf.is_finite() && event.pdf > 0.0);
                weight(event.mis_weight);
            }
        }
        if let Some(event) = path.miss {
            assert_eq!(path.terminate_reason, TerminateReason::Escaped);
            assert!(event.ray.is_valid());
            assert!(event.radiance.is_finite() && event.contribution.is_finite());
            weight(event.mis_weight);
        }
        if let Some(event) = path.emission {
            assert_eq!(path.terminate_reason, TerminateReason::Emitter);
            assert!(event.position.is_finite());
            assert!(event.radiance.is_finite() && event.contribution.is_finite());
            weight(event.mis_weight);
        }
    }
}

#[test]
fn pixel_trace_matches_parallel_frames_bitwise() {
    let scene = CompiledScene::new(Scene {
        camera: Camera {
            position: Vec3::new(0.0, 0.0, 5.0),
            vertical_fov: 42.0,
            aspect_ratio: 2.0,
            ..Camera::default()
        },
        environment: EnvironmentMap::from_pixels(
            2,
            2,
            vec![Rgb::ONE, Rgb::ONE * 0.5, Rgb::new(0.2, 0.4, 1.2), Rgb::ZERO],
        )
        .unwrap(),
        materials: vec![diffuse(), conductor(), glass()],
        meshes: vec![
            sphere(-2.25 * Vec3::X, 0),
            sphere(Vec3::ZERO, 1),
            sphere(2.25 * Vec3::X, 2),
        ],
        lights: vec![Light::TriangleArea(TriangleAreaLight {
            vertices: [
                Vec3::new(-2.0, 2.0, 1.5),
                Vec3::new(2.0, 2.0, 1.5),
                Vec3::new(0.0, 3.5, 2.5),
            ],
            radiance: Rgb::ONE * 5.0,
            two_sided: true,
        })],
        ..Scene::default()
    })
    .unwrap();
    let mut config = RenderConfig {
        width: 18,
        height: 9,
        spp: 64,
        seed: 347,
        ..RenderConfig::default()
    };
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let parallel = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for sampler in [SamplerKind::Sobol, SamplerKind::Independent] {
        config.sampler_kind = sampler;
        let first = single.install(|| render(&scene, &config)).unwrap();
        let second = parallel.install(|| render(&scene, &config)).unwrap();
        assert!(
            first
                .pixels
                .iter()
                .zip(second.pixels)
                .all(|(&a, b)| bits(a) == bits(b))
        );
        for (x, lobe) in [
            (4, LobeKind::Diffuse),
            (9, LobeKind::Metallic),
            (14, LobeKind::DielectricTransmission),
        ] {
            let trace = render_pixel_trace(&scene, x, 4, &config).unwrap();
            assert_eq!(bits(trace.radiance), bits(first.pixel(x, 4).unwrap()));
            assert_valid_trace(&trace);
            assert!(
                trace
                    .samples
                    .iter()
                    .flat_map(|sample| &sample.hits)
                    .any(|bounce| { bounce.scatter.is_some_and(|scatter| scatter.lobe == lobe) })
            );
            let json = serde_json::to_value(&trace).unwrap();
            assert_eq!(
                json["samples"].as_array().unwrap().len(),
                config.spp as usize
            );
        }
    }
    println!("Pixel re-trace and 1-thread versus 3-thread maximum error = 0");
}

#[test]
fn white_furnace_conserves_radiance_through_the_integrator() {
    let config = RenderConfig {
        width: 5,
        height: 5,
        spp: 2048,
        rr_start_bounce: 0,
        max_bounces: 24,
        seed: 92,
        ..RenderConfig::default()
    };
    for (name, material) in [
        ("diffuse", diffuse()),
        ("conductor", conductor()),
        ("glass", glass()),
    ] {
        let scene = CompiledScene::new(Scene {
            materials: vec![material],
            camera: Camera {
                position: 3.2 * Vec3::Z,
                vertical_fov: 33.0,
                ..Camera::default()
            },
            environment: EnvironmentMap::Uniform(Rgb::ONE),
            meshes: vec![sphere(Vec3::ZERO, 0)],
            ..Scene::default()
        })
        .unwrap();
        let frame = render(&scene, &config).unwrap();
        let center = frame.pixel(2, 2).unwrap();
        let peak_error = (1..4)
            .flat_map(|y| (1..4).map(move |x| (x, y)))
            .flat_map(|(x, y)| frame.pixel(x, y).unwrap().to_array())
            .map(|value| (value - 1.0).abs())
            .fold(0.0, f32::max);
        println!(
            "{name} white furnace center {:?}, interior max error {peak_error:.6}",
            center.to_array()
        );
        assert!(peak_error < 0.05, "{name} furnace max error {peak_error}");
    }
}

fn statistics(trace: &PixelTrace) -> (f64, f64) {
    let mean = f64::from(trace.radiance.to_array()[0]);
    let variance = trace
        .samples
        .iter()
        .map(|sample| (f64::from(sample.radiance.to_array()[0]) - mean).powi(2))
        .sum::<f64>()
        / (trace.samples.len() - 1) as f64;
    (mean, variance)
}

#[test]
fn power_mis_agrees_with_bsdf_only_and_reduces_variance() {
    let scene = CompiledScene::new(Scene {
        materials: vec![diffuse()],
        camera: Camera {
            position: Vec3::Z * 0.65,
            vertical_fov: 2.0,
            ..Camera::default()
        },
        meshes: vec![TriangleMesh::quad(
            Vec3::new(-1.0, -1.0, 0.0),
            2.0 * Vec3::X,
            2.0 * Vec3::Y,
            0,
        )],
        lights: vec![area_light()],
        ..Scene::default()
    })
    .unwrap();
    let mut config = RenderConfig {
        width: 1,
        height: 1,
        spp: 32_768,
        max_bounces: 1,
        seed: 155,
        sampler_kind: SamplerKind::Independent,
        ..RenderConfig::default()
    };
    let mis = render_pixel_trace(&scene, 0, 0, &config).unwrap();
    config.enable_nee = false;
    let bsdf = render_pixel_trace(&scene, 0, 0, &config).unwrap();
    config.enable_nee = true;
    config.enable_mis = false;
    let light_only = render_pixel_trace(&scene, 0, 0, &config).unwrap();

    let (mis_mean, mis_variance) = statistics(&mis);
    let (bsdf_mean, bsdf_variance) = statistics(&bsdf);
    let (light_mean, _) = statistics(&light_only);
    let standard_error = ((mis_variance + bsdf_variance) / f64::from(config.spp)).sqrt();
    println!(
        "MIS mean {mis_mean:.6}, variance {mis_variance:.6}; BSDF mean {bsdf_mean:.6}, variance {bsdf_variance:.6}; NEE-only mean {light_mean:.6}"
    );
    assert!(mis_mean > 1.0);
    assert!((mis_mean - bsdf_mean).abs() < 4.0 * standard_error);
    assert!(mis_variance < bsdf_variance * 0.1);
    assert!((mis_mean - light_mean).abs() < 0.01);

    assert!(mis.samples.iter().any(|path| {
        path.emission
            .is_some_and(|event| event.mis_weight > 0.0 && event.mis_weight < 1.0)
    }));
    assert!(
        bsdf.samples
            .iter()
            .any(|path| path.emission.is_some_and(|event| event.mis_weight == 1.0))
    );
    assert!(
        light_only
            .samples
            .iter()
            .any(|path| path.emission.is_some_and(|event| event.mis_weight == 0.0))
    );
}

#[test]
fn smooth_transmission_uses_the_exterior_frame_and_unit_mis_weight() {
    let scene = CompiledScene::new(Scene {
        materials: vec![glass()],
        camera: Camera {
            position: Vec3::Z * 3.0,
            vertical_fov: 3.0,
            ..Camera::default()
        },
        environment: EnvironmentMap::Uniform(Rgb::ONE),
        meshes: vec![sphere(Vec3::ZERO, 0)],
        ..Scene::default()
    })
    .unwrap();
    let config = RenderConfig {
        width: 1,
        height: 1,
        spp: 32,
        ..RenderConfig::default()
    };
    let trace = render_pixel_trace(&scene, 0, 0, &config).unwrap();
    assert!(trace.samples.iter().any(|sample| {
        sample.hits.len() == 2
            && sample.hits[0].hit.front_face
            && !sample.hits[1].hit.front_face
            && sample.hits.iter().all(|bounce| {
                bounce.scatter.is_some_and(|scatter| {
                    scatter.lobe == LobeKind::DielectricTransmission && scatter.is_delta
                })
            })
            && sample.miss.is_some_and(|miss| miss.mis_weight == 1.0)
            && sample
                .radiance
                .to_array()
                .iter()
                .all(|channel| (*channel - 1.0).abs() < 1e-6)
    }));
}

#[test]
fn area_light_is_visible_when_it_shares_its_triangle_with_a_mesh() {
    let vertices = [
        Vec3::new(-2.0, -2.0, 0.0),
        Vec3::new(2.0, -2.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
    ];
    let radiance = Rgb::new(4.0, 2.0, 1.0);
    let scene = CompiledScene::new(Scene {
        camera: Camera {
            position: Vec3::Z * 1.3,
            vertical_fov: 25.0,
            ..Camera::default()
        },
        materials: vec![diffuse()],
        meshes: vec![TriangleMesh {
            positions: vertices.to_vec(),
            indices: vec![[0, 1, 2]],
            ..TriangleMesh::default()
        }],
        lights: vec![Light::TriangleArea(TriangleAreaLight {
            vertices,
            radiance,
            two_sided: false,
        })],
        ..Scene::default()
    })
    .unwrap();
    let config = RenderConfig {
        width: 1,
        height: 1,
        spp: 16,
        max_bounces: 0,
        ..RenderConfig::default()
    };
    let trace = render_pixel_trace(&scene, 0, 0, &config).unwrap();
    for sample in trace.samples {
        assert!(sample.hits.is_empty());
        assert_eq!(sample.terminate_reason, TerminateReason::Emitter);
        assert_eq!(sample.radiance, radiance);
        assert_eq!(sample.emission.unwrap().mis_weight, 1.0);
    }
}

#[test]
fn shadow_rays_stop_at_point_lights_and_extend_to_directional_lights() {
    let position = Vec3::new(1.0, 0.0, 1.0);
    let point = Light::Point(PointLight {
        position,
        intensity: Rgb::ONE,
    });
    let directional = Light::Directional(DirectionalLight {
        direction: -position,
        radiance: Rgb::ONE,
    });
    let config = RenderConfig {
        width: 1,
        height: 1,
        spp: 4,
        max_bounces: 1,
        ..RenderConfig::default()
    };
    for (light, obstacle_z, visible) in [
        (point, 0.5, false),
        (point, 1.5, true),
        (directional, 1.5, false),
    ] {
        let scene = CompiledScene::new(Scene {
            camera: Camera {
                position: Vec3::Z * 0.65,
                vertical_fov: 1.0,
                ..Camera::default()
            },
            materials: vec![diffuse()],
            meshes: vec![
                TriangleMesh::quad(Vec3::new(-1.0, -1.0, 0.0), 2.0 * Vec3::X, 2.0 * Vec3::Y, 0),
                TriangleMesh::quad(
                    Vec3::new(obstacle_z - 0.1, -0.1, obstacle_z),
                    0.2 * Vec3::X,
                    0.2 * Vec3::Y,
                    0,
                ),
            ],
            lights: vec![light],
            ..Scene::default()
        })
        .unwrap();
        let trace = render_pixel_trace(&scene, 0, 0, &config).unwrap();
        for sample in trace.samples {
            let nee = sample.hits[0].nee.unwrap();
            assert!(nee.is_delta);
            assert_eq!(nee.mis_weight, 1.0);
            assert_eq!(nee.visible, visible);
            assert_eq!(nee.contribution != Vec3::ZERO, visible);
        }
    }
}
