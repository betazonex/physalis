//! End-to-end tests for the CPU integrator and its recorded paths.

use physalis_bsdf::{LobeKind, OpenPbrParams};
use physalis_math::{Rgb, Vec3};
use physalis_render::{
    CompiledScene, LightSource, PixelTrace, ProgressiveFramebuffer, RenderConfig, SamplerKind,
    TerminateReason, accumulate_samples, render, render_pixel_trace, render_tile_samples,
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

fn triangle(vertices: [Vec3; 3]) -> TriangleMesh {
    TriangleMesh {
        positions: vertices.to_vec(),
        indices: vec![[0, 1, 2]],
        ..TriangleMesh::default()
    }
}

fn horizontal_triangle(z: f32) -> [Vec3; 3] {
    [
        Vec3::new(-2.0, -2.0, z),
        Vec3::new(2.0, -2.0, z),
        Vec3::new(0.0, 2.0, z),
    ]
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

    config.spp = 8;
    for sampler in [SamplerKind::Sobol, SamplerKind::Independent] {
        config.sampler_kind = sampler;
        let expected = parallel.install(|| render(&scene, &config)).unwrap();
        for (first, second) in [(&single, &parallel), (&parallel, &single)] {
            let mut accum = ProgressiveFramebuffer::new(config.width, config.height).unwrap();
            first
                .install(|| accumulate_samples(&scene, &config, 0..4, &mut accum))
                .unwrap();
            assert_eq!(accum.sample_count(4, 4), Some(4));
            second
                .install(|| accumulate_samples(&scene, &config, 4..8, &mut accum))
                .unwrap();
            let resolved = accum.resolve();
            for y in 0..config.height {
                for x in 0..config.width {
                    let trace = render_pixel_trace(&scene, x, y, &config).unwrap();
                    let pixel = bits(resolved.pixel(x, y).unwrap());
                    assert_eq!(accum.sample_count(x, y), Some(8));
                    assert_eq!(pixel, bits(expected.pixel(x, y).unwrap()));
                    assert_eq!(pixel, bits(trace.radiance));
                }
            }
        }
    }
}

#[test]
fn tiled_passes_update_only_the_requested_pixels() {
    let scene = CompiledScene::new(Scene {
        environment: EnvironmentMap::from_pixels(2, 1, vec![Rgb::ONE, Rgb::ZERO]).unwrap(),
        ..Scene::default()
    })
    .unwrap();
    let config = RenderConfig {
        width: 21,
        height: 19,
        spp: 8,
        ..RenderConfig::default()
    };
    let expected = render(&scene, &config).unwrap();
    let mut accum = ProgressiveFramebuffer::new(config.width, config.height).unwrap();
    render_tile_samples(&scene, &config, 2..20, 1..18, 0..4, &mut accum).unwrap();
    let first = accum.resolve();
    // This overlaps both sampled and unsampled pixels. A failed pass must
    // leave every pixel intact, including tiles with valid sample ranges.
    assert!(render_tile_samples(&scene, &config, 2..21, 0..18, 0..4, &mut accum).is_err());
    assert_eq!(accum.resolve(), first);
    render_tile_samples(&scene, &config, 2..20, 1..18, 4..8, &mut accum).unwrap();
    let resolved = accum.resolve();
    for y in 0..config.height {
        for x in 0..config.width {
            let inside = (2..20).contains(&x) && (1..18).contains(&y);
            let expected = if inside {
                expected.pixel(x, y).unwrap()
            } else {
                Rgb::ZERO
            };
            assert_eq!(bits(resolved.pixel(x, y).unwrap()), bits(expected));
            assert_eq!(accum.sample_count(x, y), Some(if inside { 8 } else { 0 }));
        }
    }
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
    assert!(
        trace
            .samples
            .iter()
            .flat_map(|sample| &sample.hits)
            .all(|bounce| bounce.nee.is_none())
    );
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
fn mixed_diffuse_and_smooth_specular_still_samples_direct_light() {
    let scene = CompiledScene::new(Scene {
        materials: vec![OpenPbrParams {
            base_color: [1.0; 3],
            base_weight: 0.1,
            specular_roughness: 0.0,
            ..OpenPbrParams::default()
        }],
        environment: EnvironmentMap::Uniform(Rgb::ONE),
        meshes: vec![sphere(Vec3::ZERO, 0)],
        camera: Camera {
            position: 3.2 * Vec3::Z,
            ..Camera::default()
        },
        ..Scene::default()
    })
    .unwrap();
    let config = RenderConfig {
        width: 5,
        height: 5,
        spp: 32,
        max_bounces: 1,
        ..RenderConfig::default()
    };
    let trace = render_pixel_trace(&scene, 2, 2, &config).unwrap();
    let mut saw_delta = false;
    let mut saw_diffuse = false;
    for sample in trace.samples {
        let bounce = &sample.hits[0];
        assert_eq!(bounce.nee.unwrap().source, LightSource::Environment);
        let scatter = bounce.scatter.unwrap();
        saw_delta |= scatter.is_delta;
        saw_diffuse |= scatter.lobe == LobeKind::Diffuse;
    }
    assert!(saw_delta && saw_diffuse);
}

#[test]
fn opaque_triangle_blocks_a_separate_emitter_and_allows_coincident_emission() {
    let vertices = horizontal_triangle(0.0);
    let radiance = Rgb::new(4.0, 2.0, 1.0);
    let config = RenderConfig {
        width: 1,
        height: 1,
        spp: 32,
        max_bounces: 0,
        ..RenderConfig::default()
    };
    for z in [-1e-8, -1e-7, 0.0] {
        let [a, b, c] = vertices.map(|v| v + z * Vec3::Z);
        let scene = CompiledScene::new(Scene {
            camera: Camera {
                position: Vec3::Z * 1.3,
                vertical_fov: 25.0,
                ..Camera::default()
            },
            materials: vec![diffuse()],
            meshes: vec![triangle(vertices)],
            lights: vec![Light::TriangleArea(TriangleAreaLight {
                vertices: [b, c, a],
                radiance,
                two_sided: false,
            })],
            ..Scene::default()
        })
        .unwrap();
        let trace = render_pixel_trace(&scene, 0, 0, &config).unwrap();
        for sample in trace.samples {
            if z == 0.0 {
                assert!(sample.hits.is_empty());
                assert_eq!(sample.terminate_reason, TerminateReason::Emitter);
                assert_eq!(sample.radiance, radiance);
                assert_eq!(sample.emission.unwrap().mis_weight, 1.0);
            } else {
                assert_eq!(sample.hits.len(), 1);
                assert_eq!(sample.terminate_reason, TerminateReason::DepthLimit);
                assert_eq!(sample.radiance, Rgb::ZERO);
                assert!(sample.emission.is_none());
            }
        }
    }
}

#[test]
fn coincident_emitter_is_visible_at_oblique_angles_for_every_cyclic_vertex_order() {
    let config = RenderConfig {
        width: 1,
        height: 1,
        spp: 32,
        max_bounces: 0,
        ..RenderConfig::default()
    };
    let radiance = Rgb::ONE;
    let tilted = [
        Vec3::new(-2.0, -2.0, -0.25),
        Vec3::new(2.0, -2.0, 0.25),
        Vec3::new(0.0, 2.0, 0.0),
    ];
    for (vertices, position, vertical_fov) in [
        (tilted, 1.3 * Vec3::Z, 25.0),
        (horizontal_triangle(0.0), Vec3::new(2.0, 0.0, 1.0), 10.0),
    ] {
        let [a, b, c] = vertices;
        for emitter_vertices in [[a, b, c], [b, c, a], [c, a, b]] {
            let scene = CompiledScene::new(Scene {
                camera: Camera {
                    position,
                    vertical_fov,
                    ..Camera::default()
                },
                materials: vec![diffuse()],
                meshes: vec![triangle(vertices)],
                lights: vec![Light::TriangleArea(TriangleAreaLight {
                    vertices: emitter_vertices,
                    radiance,
                    two_sided: false,
                })],
                ..Scene::default()
            })
            .unwrap();
            let trace = render_pixel_trace(&scene, 0, 0, &config).unwrap();
            assert_eq!(
                trace
                    .samples
                    .iter()
                    .filter(|sample| sample.terminate_reason == TerminateReason::Emitter)
                    .count(),
                config.spp as usize,
                "camera at {position:?}, emitter vertices {emitter_vertices:?}"
            );
            assert!(
                trace
                    .samples
                    .iter()
                    .all(|sample| sample.radiance == radiance)
            );
        }
    }
}

#[test]
fn analytic_lighting_survives_every_nee_and_mis_setting() {
    let directional = Light::Directional(DirectionalLight {
        direction: Vec3::NEG_Z,
        radiance: Rgb::ONE,
    });
    let point = Light::Point(PointLight {
        position: Vec3::Z,
        intensity: Rgb::ONE,
    });
    let surface = Scene {
        materials: vec![diffuse()],
        meshes: vec![triangle(horizontal_triangle(0.0))],
        ..Scene::default()
    };
    let mut config = RenderConfig {
        width: 1,
        height: 1,
        spp: 32,
        max_bounces: 1,
        ..RenderConfig::default()
    };
    let modes = [(true, true), (true, false), (false, true), (false, false)];
    for light in [directional, point] {
        let scene = CompiledScene::new(Scene {
            lights: vec![light],
            ..surface.clone()
        })
        .unwrap();
        let mut reference = None;
        for (nee, mis) in modes {
            config.enable_nee = nee;
            config.enable_mis = mis;
            let trace = render_pixel_trace(&scene, 0, 0, &config).unwrap();
            assert_eq!(
                bits(trace.radiance),
                *reference.get_or_insert(bits(trace.radiance))
            );
            for path in trace.samples {
                let bounce = &path.hits[0];
                let event = bounce.nee.unwrap();
                let expected = match light {
                    Light::Point(_) => {
                        let distance = (Vec3::Z - bounce.hit.position).as_dvec3().length();
                        (std::f64::consts::PI * distance.powi(3)).recip() as f32
                    }
                    _ => std::f32::consts::FRAC_1_PI,
                };
                assert_eq!(event.source, LightSource::Light(0));
                assert!(event.is_delta && event.visible);
                assert_eq!(event.pdf, 1.0);
                assert_eq!(event.mis_weight, 1.0);
                for channel in path.radiance.to_array() {
                    assert!((channel - expected).abs() < 1e-7);
                }
            }
        }
    }

    let scene = CompiledScene::new(Scene {
        // Interleave analytic and continuous emitters to exercise original indices.
        lights: vec![point, area_light(), directional],
        environment: EnvironmentMap::Uniform(Rgb::ONE),
        ..surface
    })
    .unwrap();
    config.spp = 4096;
    let mut reference = None;
    for (nee, mis) in modes {
        config.enable_nee = nee;
        config.enable_mis = mis;
        let trace = render_pixel_trace(&scene, 0, 0, &config).unwrap();
        let mean = trace.radiance.to_array()[0];
        assert!((mean - *reference.get_or_insert(mean)).abs() < 0.08);
        let mut counts = [0; 4];
        for path in trace.samples {
            let event = path.hits[0].nee.unwrap();
            let index = match event.source {
                LightSource::Light(index) => index,
                LightSource::Environment => 3,
                LightSource::Mesh(_) => panic!("scene has no emissive meshes"),
            };
            counts[index] += 1;
            assert_eq!(event.is_delta, index == 0 || index == 2);
            if event.is_delta {
                assert_eq!(event.pdf, if nee { 0.25 } else { 0.5 });
                assert_eq!(event.mis_weight, 1.0);
            }
            if !nee {
                assert!(path.miss.is_none_or(|event| event.mis_weight == 1.0));
                assert!(path.emission.is_none_or(|event| event.mis_weight == 1.0));
            }
        }
        assert_eq!(counts, if nee { [1024; 4] } else { [2048, 0, 2048, 0] });
    }
}

#[test]
fn ray_offset_clears_large_triangles_and_preserves_nearby_surfaces() {
    let scene = CompiledScene::new(Scene {
        materials: vec![diffuse()],
        environment: EnvironmentMap::Uniform(Rgb::ONE),
        meshes: vec![triangle([
            Vec3::new(-2e8, -2e8, -2e8),
            Vec3::new(2e8, -2e8, 2e8),
            Vec3::new(0.0, 2e8, 0.0),
        ])],
        ..Scene::default()
    })
    .unwrap();
    let config = RenderConfig {
        width: 1,
        height: 1,
        spp: 512,
        enable_nee: false,
        max_bounces: 1,
        ..RenderConfig::default()
    };
    let trace = render_pixel_trace(&scene, 0, 0, &config).unwrap();
    assert!(
        trace
            .radiance
            .to_array()
            .iter()
            .all(|&channel| (channel - 1.0).abs() <= f32::EPSILON)
    );
    for path in trace.samples {
        assert_eq!(path.hits.len(), 1);
        assert_eq!(path.terminate_reason, TerminateReason::Escaped);
    }

    let [a, b, c] = horizontal_triangle(1e-4);
    let scene = CompiledScene::new(Scene {
        camera: Camera {
            position: 5e-5 * Vec3::Z,
            ..Camera::default()
        },
        materials: vec![diffuse()],
        meshes: vec![triangle(horizontal_triangle(0.0)), triangle([a, c, b])],
        ..Scene::default()
    })
    .unwrap();
    let trace = render_pixel_trace(&scene, 0, 0, &config).unwrap();
    for path in trace.samples {
        assert_eq!(path.hits.len(), 2);
        assert_eq!(path.hits[0].hit.mesh_index, 0);
        assert_eq!(path.hits[1].hit.mesh_index, 1, "{path:?}");
        assert_eq!(path.hits[1].hit.position.z, 1e-4);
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

fn emissive() -> OpenPbrParams {
    OpenPbrParams {
        emission_luminance: 40.0 * 683.0,
        emission_color: [1.0; 3],
        ..diffuse()
    }
}

fn mesh_lighting_scene(emitter: OpenPbrParams, sheets: &[OpenPbrParams]) -> Scene {
    let Light::TriangleArea(area) = area_light() else {
        unreachable!()
    };
    let mut scene = Scene {
        materials: vec![diffuse(), emitter],
        camera: Camera {
            position: Vec3::Z * 0.45,
            vertical_fov: 2.0,
            ..Camera::default()
        },
        meshes: vec![
            TriangleMesh::quad(Vec3::new(-1.0, -1.0, 0.0), 2.0 * Vec3::X, 2.0 * Vec3::Y, 0),
            TriangleMesh {
                material_index: 1,
                ..triangle(area.vertices)
            },
        ],
        ..Scene::default()
    };
    for (i, sheet) in sheets.iter().enumerate() {
        scene.meshes.push(TriangleMesh {
            material_index: scene.materials.len(),
            ..triangle(horizontal_triangle(0.7 + 0.3 * i as f32))
        });
        scene.materials.push(sheet.clone());
    }
    scene
}

#[test]
fn emissive_mesh_mis_matches_bsdf_only_with_fractional_presence() {
    use physalis_render::{EmissionSource, NoOpRecorder, PathTracer};

    let scene = CompiledScene::new(mesh_lighting_scene(
        OpenPbrParams {
            geometry_opacity: 0.5,
            ..emissive()
        },
        &[],
    ))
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
    let nee = render_pixel_trace(&scene, 0, 0, &config).unwrap();
    let (mis_mean, mis_variance) = statistics(&mis);
    let (bsdf_mean, bsdf_variance) = statistics(&bsdf);
    let (nee_mean, _) = statistics(&nee);
    let standard_error = ((mis_variance + bsdf_variance) / f64::from(config.spp)).sqrt();
    println!(
        "Mesh MIS mean {mis_mean:.6}, variance {mis_variance:.6}; BSDF mean {bsdf_mean:.6}, variance {bsdf_variance:.6}; NEE-only mean {nee_mean:.6}"
    );
    assert!(mis_mean > 0.5);
    assert!((mis_mean - bsdf_mean).abs() < 4.0 * standard_error);
    assert!(mis_variance < 0.1 * bsdf_variance);
    assert!((mis_mean - nee_mean).abs() < 0.01);
    assert!(mis.samples.iter().any(|path| {
        path.hits.iter().any(|hit| {
            hit.emission.is_some_and(|event| {
                matches!(event.source, EmissionSource::Mesh(_))
                    && event.radiance == Rgb::ONE * 40.0
                    && (0.0..1.0).contains(&event.mis_weight)
                    && event.mis_weight > 0.0
            })
        })
    }));
    assert!(mis.samples.iter().all(|path| {
        path.hits[0].nee.is_some_and(|event| {
            matches!(event.source, LightSource::Mesh(_)) && event.radiance == Rgb::ONE * 20.0
        })
    }));

    config.enable_mis = true;
    config.spp = 128;
    assert_eq!(
        bits(
            PathTracer::new(NoOpRecorder)
                .render_pixel(&scene, 0, 0, &config)
                .unwrap()
        ),
        bits(
            PathTracer::new(NoOpRecorder)
                .render_pixel_uninstrumented(&scene, 0, 0, &config)
                .unwrap()
        )
    );
}

#[test]
fn opacity_pass_through_preserves_primary_bounce_and_transmittance() {
    let config = RenderConfig {
        width: 1,
        height: 1,
        spp: 8192,
        max_bounces: 0,
        ..RenderConfig::default()
    };
    for (opacity, layers, expected) in [(0.0, 2, 1.0), (0.5, 1, 0.5), (0.5, 2, 0.25), (1.0, 2, 0.0)]
    {
        let scene = CompiledScene::new(Scene {
            materials: vec![
                emissive(),
                OpenPbrParams {
                    geometry_opacity: opacity,
                    ..diffuse()
                },
            ],
            camera: Camera {
                vertical_fov: 2.0,
                ..Camera::default()
            },
            meshes: std::iter::once(triangle(horizontal_triangle(0.0)))
                .chain((1..=layers).map(|layer| TriangleMesh {
                    material_index: 1,
                    ..triangle(horizontal_triangle(0.2 * layer as f32))
                }))
                .collect(),
            ..Scene::default()
        })
        .unwrap();
        let trace = render_pixel_trace(&scene, 0, 0, &config).unwrap();
        let actual = trace.radiance.to_array()[0] / 40.0;
        println!("Primary opacity {opacity}, layers {layers}: mean transmittance {actual:.6}");
        assert!((actual - expected).abs() < 0.02);
        for path in &trace.samples {
            assert_eq!(path.terminate_reason, TerminateReason::DepthLimit);
            assert_eq!(path.hits.len(), 1);
            assert!(path.hits[0].scatter.is_none());
            assert!(path.opacity_pass_through.iter().all(|event| {
                event.bounce == 0 && event.opacity == opacity && event.material_index == 1
            }));
            if path.hits[0].emission.is_some() {
                assert_eq!(path.opacity_pass_through.len(), layers);
            }
        }
    }
}

#[test]
fn shadow_holes_and_thin_sheet_paths_agree_at_each_depth() {
    let scene = CompiledScene::new(mesh_lighting_scene(
        emissive(),
        &[
            OpenPbrParams {
                geometry_opacity: 0.5,
                geometry_thin_walled: true,
                ..glass()
            },
            OpenPbrParams {
                geometry_opacity: 0.5,
                geometry_thin_walled: true,
                ..glass()
            },
        ],
    ))
    .unwrap();
    let mut config = RenderConfig {
        width: 1,
        height: 1,
        spp: 32_768,
        seed: 181,
        sampler_kind: SamplerKind::Independent,
        ..RenderConfig::default()
    };
    let mut last = 0.0;
    for depth in 1..=3 {
        config.max_bounces = depth;
        config.enable_nee = true;
        let mis = render_pixel_trace(&scene, 0, 0, &config).unwrap();
        for event in mis.samples.iter().filter_map(|path| path.hits[0].nee) {
            assert_eq!(event.opacity_transmittance, Rgb::ONE * 0.25);
            if depth == 1 {
                assert_eq!(event.sheet_transmittance, Rgb::ZERO);
            } else {
                assert!(event.sheet_transmittance.to_array()[0] > 0.0);
            }
        }
        config.enable_nee = false;
        let bsdf = render_pixel_trace(&scene, 0, 0, &config).unwrap();
        let (mis_mean, mis_variance) = statistics(&mis);
        let (bsdf_mean, bsdf_variance) = statistics(&bsdf);
        let standard_error = ((mis_variance + bsdf_variance) / f64::from(config.spp)).sqrt();
        println!(
            "Sheet depth {depth}: MIS mean {mis_mean:.6}, BSDF mean {bsdf_mean:.6}, pooled SE {standard_error:.6}"
        );
        assert!((mis_mean - bsdf_mean).abs() < 5.0 * standard_error);
        assert!(mis_mean > last);
        last = mis_mean;
    }
}

#[test]
fn opaque_fast_path_matches_general_visibility_with_unused_opacity_material() {
    let scene = mesh_lighting_scene(emissive(), &[]);
    let opaque = CompiledScene::new(scene.clone()).unwrap();
    let mut general_scene = scene;
    general_scene.materials.push(OpenPbrParams {
        geometry_opacity: 0.5,
        ..diffuse()
    });
    let general = CompiledScene::new(general_scene).unwrap();
    let config = RenderConfig {
        width: 1,
        height: 1,
        spp: 128,
        max_bounces: 2,
        ..RenderConfig::default()
    };
    let opaque = render_pixel_trace(&opaque, 0, 0, &config).unwrap();
    let general = render_pixel_trace(&general, 0, 0, &config).unwrap();
    assert_eq!(
        serde_json::to_vec(&opaque).unwrap(),
        serde_json::to_vec(&general).unwrap()
    );
}

#[test]
fn layered_mesh_emission_matches_nee_at_normal_and_grazing_angles() {
    let mut measured = Vec::new();
    for (x, z) in [(0.0, 1.6), (1.8, 1.6), (2.8, 0.1)] {
        let mut source = mesh_lighting_scene(
            OpenPbrParams {
                coat_weight: 0.9,
                coat_color: [0.3, 0.65, 0.9],
                coat_roughness: 0.1,
                coat_roughness_anisotropy: 0.7,
                fuzz_weight: 0.75,
                fuzz_color: [0.75, 0.5, 0.25],
                ..emissive()
            },
            &[],
        );
        source.camera.position.z = 0.05;
        for point in &mut source.meshes[1].positions {
            *point = Vec3::new(point.x * 0.2 + x, point.y * 0.2, z);
        }
        let mut scene = CompiledScene::new(source).unwrap();
        let mut config = RenderConfig {
            width: 1,
            height: 1,
            spp: 1,
            max_bounces: 1,
            ..RenderConfig::default()
        };
        let path = render_pixel_trace(&scene, 0, 0, &config).unwrap();
        let hit = &path.samples[0].hits[0];
        let sample = hit.nee.unwrap();
        assert!(sample.visible);
        measured.push(sample.radiance.to_array()[0]);
        let target = hit.hit.position + sample.direction * sample.distance.unwrap();
        for direction in [sample.direction, -sample.direction] {
            scene
                .set_camera(Camera {
                    position: target - direction * 0.05,
                    target,
                    vertical_fov: 0.00001,
                    ..Camera::default()
                })
                .unwrap();
            config.max_bounces = 0;
            let direct = render_pixel_trace(&scene, 0, 0, &config).unwrap();
            let emission = direct.samples[0].hits[0].emission.unwrap();
            for (a, b) in sample
                .radiance
                .to_array()
                .into_iter()
                .zip(emission.radiance.to_array())
            {
                assert!((a - b).abs() < 5e-4, "x {x}, z {z}, NEE {a}, hit {b}");
            }
        }
    }
    println!("Layered red emission at normal, oblique and grazing angles: {measured:?}");
    assert!(measured[0] > measured[2]);
}

#[test]
fn extracted_mesh_and_explicit_light_share_selection_and_resolve_coincident_hits() {
    use physalis_render::EmissionSource;

    let mut source = mesh_lighting_scene(emissive(), &[]);
    let mut config = RenderConfig {
        width: 1,
        height: 1,
        spp: 32_768,
        max_bounces: 1,
        seed: 253,
        sampler_kind: SamplerKind::Independent,
        ..RenderConfig::default()
    };
    for coincident in [false, true] {
        let Light::TriangleArea(mut area) = area_light() else {
            unreachable!()
        };
        if !coincident {
            area.vertices = area.vertices.map(|point| point + Vec3::X * 0.95);
        }
        source.lights = vec![Light::TriangleArea(area)];
        let scene = CompiledScene::from_scene(&source).unwrap();
        config.enable_nee = true;
        let mis = render_pixel_trace(&scene, 0, 0, &config).unwrap();
        config.enable_nee = false;
        let bsdf = render_pixel_trace(&scene, 0, 0, &config).unwrap();
        let (mean, variance) = statistics(&mis);
        let (reference, reference_variance) = statistics(&bsdf);
        let error = ((variance + reference_variance) / f64::from(config.spp)).sqrt();
        println!(
            "Mixed emitters, coincident {coincident}: MIS mean {mean:.6}, BSDF mean {reference:.6}"
        );
        assert!((mean - reference).abs() < 5.0 * error);
        assert!(mis.samples.iter().any(|s| {
            s.emission
                .is_some_and(|e| e.source == EmissionSource::Light(0))
        }));
        assert_eq!(
            mis.samples.iter().any(|s| {
                s.hits[0].nee.is_some_and(|event| {
                    matches!(event.source, LightSource::Mesh(_)) && event.visible
                })
            }),
            !coincident
        );
        for hit in mis.samples.iter().map(|s| &s.hits[0]) {
            let Some(event) = hit.nee else {
                continue;
            };
            if matches!(event.source, LightSource::Light(0)) {
                assert_eq!(event.pdf, 0.5 * area.pdf(hit.hit.position, event.direction));
            }
        }
    }
}

#[test]
fn opacity_continues_to_distinct_hits_with_the_same_rounded_distance() {
    let mut source = Scene {
        camera: Camera {
            vertical_fov: 0.001,
            ..Camera::default()
        },
        materials: vec![
            OpenPbrParams {
                geometry_opacity: 0.0,
                ..diffuse()
            },
            OpenPbrParams {
                emission_luminance: 683.0,
                ..emissive()
            },
        ],
        meshes: vec![
            triangle(horizontal_triangle(0.0)),
            TriangleMesh {
                material_index: 1,
                ..triangle(horizontal_triangle(-1e-8))
            },
        ],
        ..Scene::default()
    };
    let mut config = RenderConfig {
        width: 1,
        height: 1,
        spp: 16,
        max_bounces: 0,
        ..RenderConfig::default()
    };
    let scene = CompiledScene::from_scene(&source).unwrap();
    let camera = render_pixel_trace(&scene, 0, 0, &config).unwrap();
    assert_eq!(camera.radiance, Rgb::ONE);
    assert!(camera.samples.iter().all(|path| {
        path.opacity_pass_through.len() == 1
            && path.opacity_pass_through[0].bounce == 0
            && path.hits[0].hit.position.z == -1e-8
    }));

    // The same separation on a shadow ray, including a blocker immediately
    // before the sampled endpoint, must still contribute its opacity.
    source.camera.position.z = -0.5;
    source.camera.target.z = -1.0;
    source.meshes[1] = TriangleMesh {
        material_index: 1,
        ..triangle(horizontal_triangle(1e-8))
    };
    source.materials.push(diffuse());
    source.materials.push(OpenPbrParams {
        geometry_opacity: 0.5,
        ..diffuse()
    });
    source.meshes.extend([
        TriangleMesh {
            material_index: 2,
            ..triangle(horizontal_triangle(-1.0))
        },
        TriangleMesh {
            material_index: 3,
            ..triangle(horizontal_triangle(5e-9))
        },
    ]);
    config.max_bounces = 1;
    let scene = CompiledScene::from_scene(&source).unwrap();
    let shadows = render_pixel_trace(&scene, 0, 0, &config).unwrap();
    assert!(shadows.samples.iter().all(|path| {
        path.hits[0]
            .nee
            .is_some_and(|nee| nee.opacity_transmittance == 0.5 * Rgb::ONE)
    }));
}

#[test]
fn mesh_light_sampling_supports_extreme_power_ratios_through_a_sheet() {
    let emitter = OpenPbrParams {
        emission_luminance: 683.0,
        ..emissive()
    };
    let mut source = mesh_lighting_scene(emitter.clone(), &[]);
    let dim = [
        Vec3::new(-1.5, -1.5, 2.0),
        Vec3::new(0.0, 1.5, 2.0),
        Vec3::new(1.5, -1.5, 2.0),
    ];
    source.meshes[1].positions = dim.to_vec();
    source.meshes.push(TriangleMesh {
        material_index: 2,
        ..triangle(dim.map(|p| p.with_z(-2.0)))
    });
    source.meshes.push(TriangleMesh {
        material_index: 3,
        ..triangle(horizontal_triangle(1.5))
    });
    source.materials.extend([
        OpenPbrParams {
            emission_luminance: 683.0 * 1e8,
            ..emitter
        },
        OpenPbrParams {
            geometry_thin_walled: true,
            specular_ior: 1.0,
            ..glass()
        },
    ]);
    for sheet in [true, false] {
        if !sheet {
            source.meshes.pop();
        }
        let scene = CompiledScene::from_scene(&source).unwrap();
        let mut config = RenderConfig {
            width: 1,
            height: 1,
            spp: 32_768,
            max_bounces: if sheet { 2 } else { 1 },
            seed: 91,
            enable_nee: false,
            ..RenderConfig::default()
        };
        let bsdf = render_pixel_trace(&scene, 0, 0, &config).unwrap();
        let (reference, reference_variance) = statistics(&bsdf);
        assert!(reference > 0.1);
        config.enable_nee = true;
        for enable_mis in [false, true] {
            config.enable_mis = enable_mis;
            let estimate = render_pixel_trace(&scene, 0, 0, &config).unwrap();
            let (mean, variance) = statistics(&estimate);
            let error = ((variance + reference_variance) / f64::from(config.spp)).sqrt();
            println!(
                "Extreme power ratio, sheet {sheet}, MIS {enable_mis}: mean {mean:.6}, BSDF {reference:.6}"
            );
            assert!((mean - reference).abs() < 5.0 * error);
            assert!(estimate.samples.iter().any(|path| {
                path.hits[0].nee.is_some_and(|nee| {
                    nee.contribution.x > 0.0
                        && if sheet {
                            nee.sheet_transmittance == Rgb::ONE
                        } else {
                            nee.opacity_transmittance == Rgb::ONE
                        }
                })
            }));
            assert!(estimate.samples.iter().any(|path| {
                path.hits.iter().any(|hit| {
                    hit.emission.is_some_and(|event| {
                        event.radiance == Rgb::ONE
                            && if sheet || !enable_mis {
                                event.mis_weight == 0.0
                            } else {
                                (0.0..1.0).contains(&event.mis_weight) && event.mis_weight > 0.0
                            }
                    })
                })
            }));
        }
    }
}

#[test]
fn off_axis_coplanar_explicit_light_owns_mesh_endpoint() {
    let mut source = mesh_lighting_scene(emissive(), &[]);
    let mesh = [
        Vec3::new(3.0, -0.75, 0.0),
        Vec3::new(5.0, -0.75, 0.0),
        Vec3::new(4.0, 0.75, 0.0),
    ];
    source.meshes[1].positions = mesh.to_vec();
    for point in &mut source.meshes[0].positions {
        point.z = -2.0;
    }
    source.camera.position.z = -1.5;
    source.camera.target.z = -2.0;
    let mut config = RenderConfig {
        width: 1,
        height: 1,
        spp: 4096,
        max_bounces: 1,
        seed: 254,
        enable_mis: false,
        ..RenderConfig::default()
    };
    for (explicit_z, mesh_visible) in [(0.0, false), (-1e-8, false), (1e-8, true)] {
        source.lights = vec![Light::TriangleArea(TriangleAreaLight {
            vertices: [
                Vec3::new(1.0, -2.0, explicit_z),
                Vec3::new(7.0, -2.0, explicit_z),
                Vec3::new(4.0, 3.0, explicit_z),
            ],
            radiance: Rgb::ZERO,
            two_sided: true,
        })];
        let scene = CompiledScene::from_scene(&source).unwrap();
        for enable_nee in [false, true] {
            config.enable_nee = enable_nee;
            let paths = render_pixel_trace(&scene, 0, 0, &config).unwrap();
            assert_eq!(
                paths.radiance != Rgb::ZERO,
                mesh_visible,
                "z {explicit_z}, NEE {enable_nee}"
            );
            if enable_nee {
                let samples = paths
                    .samples
                    .iter()
                    .filter_map(|path| path.hits[0].nee)
                    .filter(|nee| matches!(nee.source, LightSource::Mesh(_)))
                    .collect::<Vec<_>>();
                assert!(!samples.is_empty());
                assert!(samples.iter().all(|nee| nee.visible == mesh_visible));
            }
        }
    }
}

#[test]
fn explicit_area_nee_orders_nearby_blockers_and_owns_coplanar_meshes() {
    let mut source = mesh_lighting_scene(diffuse(), &[]);
    source.meshes[1].positions = horizontal_triangle(0.0).to_vec();
    for point in &mut source.meshes[0].positions {
        point.z = -2.0;
    }
    source.camera.position.z = -1.5;
    source.camera.target.z = -2.0;
    let config = RenderConfig {
        width: 1,
        height: 1,
        spp: 128,
        max_bounces: 1,
        seed: 254,
        enable_mis: false,
        ..RenderConfig::default()
    };
    // The shadow origin is offset from -2 by two f32 ULPs. With this
    // separation the rounded connection places both planes in the t=1 bin.
    for (light_z, opacity, expected) in [
        (1e-8, 1.0, Rgb::ZERO),
        (1e-8, 0.5, Rgb::ONE * 0.5),
        (0.0, 1.0, Rgb::ONE),
        (-1e-8, 1.0, Rgb::ONE),
    ] {
        source.materials[1].geometry_opacity = opacity;
        source.lights = vec![Light::TriangleArea(TriangleAreaLight {
            vertices: [
                Vec3::new(-0.45, -0.35, light_z),
                Vec3::new(0.0, 0.45, light_z),
                Vec3::new(0.45, -0.35, light_z),
            ],
            radiance: Rgb::ONE,
            two_sided: true,
        })];
        let scene = CompiledScene::from_scene(&source).unwrap();
        let paths = render_pixel_trace(&scene, 0, 0, &config).unwrap();
        for path in &paths.samples {
            let nee = path.hits[0].nee.unwrap();
            assert!(matches!(nee.source, LightSource::Light(0)));
            assert_eq!(
                nee.opacity_transmittance, expected,
                "light z {light_z}, blocker opacity {opacity}"
            );
            assert_eq!(nee.contribution.x > 0.0, expected != Rgb::ZERO);
        }
        assert_eq!(paths.radiance != Rgb::ZERO, expected != Rgb::ZERO);
    }
}

#[test]
fn bright_mesh_nee_divides_before_narrowing_weighted_radiance() {
    let mut source = mesh_lighting_scene(
        OpenPbrParams {
            emission_luminance: 683.0,
            emission_color: [1e36; 3],
            ..emissive()
        },
        &[],
    );
    source.materials[0] = OpenPbrParams {
        specular_roughness: 0.03,
        ..conductor()
    };
    source.camera.vertical_fov = 0.0001;
    for point in &mut source.meshes[1].positions {
        *point = Vec3::new(point.x * 0.0002, point.y * 0.0002, 1.6);
    }
    let scene = CompiledScene::new(source).unwrap();
    let config = RenderConfig {
        width: 1,
        height: 1,
        spp: 16,
        max_bounces: 1,
        enable_mis: false,
        ..RenderConfig::default()
    };
    let trace = render_pixel_trace(&scene, 0, 0, &config).unwrap();
    for sample in &trace.samples {
        let nee = sample.hits[0].nee.unwrap();
        let bsdf = nee.bsdf.to_array()[0];
        let radiance = nee.radiance.to_array()[0];
        assert!((bsdf * radiance).is_infinite());
        let expected =
            f64::from(bsdf) * f64::from(radiance) * f64::from(nee.direction.z) / f64::from(nee.pdf);
        assert!(expected > 1e30);
        assert!((f64::from(nee.contribution.x) / expected - 1.0).abs() < 1e-6);
    }
    println!(
        "Bright mesh NEE mean radiance {:.6e}",
        trace.radiance.to_array()[0]
    );
}
