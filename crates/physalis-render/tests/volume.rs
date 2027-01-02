//! End-to-end transport checks for solid homogeneous media.

use physalis_bsdf::{OpenPbrParams, OpticalCoefficients};
use physalis_math::{Rgb, Vec3};
use physalis_render::{CompiledScene, RenderConfig, SamplerKind, render_pixel_trace};
use physalis_scene::{
    Camera, EnvironmentMap, Light, PointLight, Scene, TriangleAreaLight, TriangleMesh,
};

fn sphere(params: OpenPbrParams) -> Scene {
    let mut mesh = TriangleMesh::uv_sphere(Vec3::ZERO, 1.0, 48, 24, 0).unwrap();
    // Use the actual facet normal for ideal refraction at the mesh boundary.
    mesh.normals = None;
    Scene {
        materials: vec![params],
        meshes: vec![mesh],
        camera: Camera {
            position: Vec3::new(0.0, 0.0, 3.4),
            vertical_fov: 4.0,
            ..Camera::default()
        },
        environment: EnvironmentMap::Uniform(Rgb::ONE),
        ..Scene::default()
    }
}

fn config(spp: u32) -> RenderConfig {
    RenderConfig {
        width: 1,
        height: 1,
        spp,
        max_bounces: 64,
        rr_start_bounce: 64,
        sampler_kind: SamplerKind::Independent,
        ..RenderConfig::default()
    }
}

fn sss(color: [f32; 3]) -> OpenPbrParams {
    OpenPbrParams {
        subsurface_weight: 1.0,
        subsurface_color: color,
        subsurface_radius: 0.24,
        subsurface_radius_scale: [1.0; 3],
        specular_roughness: 0.0,
        ..OpenPbrParams::default()
    }
}

#[test]
fn white_subsurface_sphere_conserves_energy() {
    verify_white_subsurface_sphere(2, 2048);
}

#[test]
#[ignore = "high-sample release verification"]
fn white_subsurface_sphere_high_spp() {
    verify_white_subsurface_sphere(32, 8192);
}

fn verify_white_subsurface_sphere(batches: u64, spp: u32) {
    let params = sss([1.0; 3]);
    let medium = OpticalCoefficients::subsurface(&params);
    assert_eq!(medium.absorption, Rgb::ZERO);
    let scene = CompiledScene::new(sphere(params)).unwrap();
    let n = batches as f64 * f64::from(spp);
    for guiding in [false, true] {
        let mut sum = [0.0; 3];
        let mut squares = [0.0; 3];
        let mut scattered_and_exited = false;
        for seed in 0..batches {
            let settings = RenderConfig {
                seed,
                enable_sss_guiding: guiding,
                // Use only continuation paths to isolate volume transport.
                enable_nee: false,
                ..config(spp)
            };
            let trace = render_pixel_trace(&scene, 0, 0, &settings).unwrap();
            for path in trace.samples {
                for (i, value) in path
                    .radiance
                    .to_array()
                    .map(f64::from)
                    .into_iter()
                    .enumerate()
                {
                    sum[i] += value;
                    squares[i] += value * value;
                }
                scattered_and_exited |= path.volume.iter().any(|vertex| vertex.scatter.subsurface)
                    && !path.subsurface_exits.is_empty();
            }
        }
        assert!(scattered_and_exited);
        for i in 0..3 {
            let mean = sum[i] / n;
            let se = ((squares[i] - sum[i] * mean).max(0.0) / (n * (n - 1.0))).sqrt();
            println!(
                "White SSS furnace, guiding {guiding}, channel {i}: n {n}, mean {mean:.9}, SE {se:.9}"
            );
            assert!((mean - 1.0).abs() < 5.0 * se + 0.002);
            assert!((mean - 1.0).abs() < 0.01);
        }
    }
}

fn statistics(trace: &physalis_render::PixelTrace) -> (f64, f64) {
    let samples = trace.samples.len() as f64;
    let mean = f64::from(trace.radiance.luminance());
    let variance = trace
        .samples
        .iter()
        .map(|path| (f64::from(path.radiance.luminance()) - mean).powi(2))
        .sum::<f64>()
        / (samples - 1.0);
    (mean, variance)
}

#[test]
fn dwivedi_agrees_and_reduces_variance_on_absorbing_sphere() {
    let mut scene = sphere(sss([0.15; 3]));
    scene.materials[0].specular_ior = 1.0;
    scene.materials[0].subsurface_radius = 0.08;
    let scene = CompiledScene::new(scene).unwrap();
    let mut settings = config(32768);
    let off = statistics(&render_pixel_trace(&scene, 0, 0, &settings).unwrap());
    settings.enable_sss_guiding = true;
    settings.seed = 1;
    let on = statistics(&render_pixel_trace(&scene, 0, 0, &settings).unwrap());
    let n = f64::from(settings.spp);
    let off_se = (off.1 / n).sqrt();
    let on_se = (on.1 / n).sqrt();
    println!(
        "Dwivedi OFF: mean {:.9}, variance {:.9}, SE {off_se:.9}; ON: mean {:.9}, variance {:.9}, SE {on_se:.9}",
        off.0, off.1, on.0, on.1,
    );
    assert!((off.0 - on.0).abs() < 5.0 * off_se.hypot(on_se));
    assert!(on.1 < off.1 * 0.95);
}

#[test]
fn transmission_color_is_applied_over_distance() {
    let params = OpenPbrParams {
        specular_ior: 1.0,
        specular_roughness: 0.0,
        transmission_weight: 1.0,
        transmission_color: [0.25, 0.5, 0.75],
        transmission_depth: 2.0,
        ..OpenPbrParams::default()
    };
    let scene = CompiledScene::new(sphere(params)).unwrap();
    let trace = render_pixel_trace(&scene, 0, 0, &config(64)).unwrap();
    for path in &trace.samples {
        let [entry, exit] = path.hits.as_slice() else {
            panic!("expected an entry and exit")
        };
        let distance = entry.hit.position.distance(exit.hit.position);
        for (actual, color) in path
            .radiance
            .to_array()
            .into_iter()
            .zip([0.25_f32, 0.5, 0.75])
        {
            let expected = color.powf(distance / 2.0);
            assert!((actual - expected).abs() < 2e-6, "{actual} vs {expected}");
        }
        assert!(path.volume.is_empty());
    }
}

#[test]
fn volume_nee_lights_the_medium_without_crossing_a_solid_boundary() {
    let mut scene = sphere(OpenPbrParams {
        specular_ior: 1.0,
        specular_roughness: 0.0,
        transmission_weight: 1.0,
        transmission_depth: 0.4,
        transmission_scatter: [1.0; 3],
        ..OpenPbrParams::default()
    });
    scene.environment = EnvironmentMap::Uniform(Rgb::ZERO);
    let trace = |x| {
        let mut scene = scene.clone();
        scene.lights.push(Light::Point(PointLight {
            position: Vec3::new(x, 0.0, 0.0),
            intensity: Rgb::ONE,
        }));
        render_pixel_trace(&CompiledScene::new(scene).unwrap(), 0, 0, &config(256)).unwrap()
    };
    let inside = trace(0.3);
    assert!(inside.radiance.luminance() > 0.0);
    assert!(inside.samples.iter().any(|path| {
        path.volume
            .iter()
            .any(|vertex| vertex.nee.is_some_and(|nee| nee.visible))
    }));
    let outside = trace(2.0);
    assert_eq!(outside.radiance, Rgb::ZERO);
    assert!(outside.samples.iter().all(|path| {
        path.volume
            .iter()
            .all(|vertex| vertex.nee.is_none_or(|nee| !nee.visible))
    }));
}

fn absorbing_box(color: f32, opacity: f32) -> OpenPbrParams {
    OpenPbrParams {
        specular_ior: 1.0,
        specular_roughness: 0.0,
        transmission_weight: 1.0,
        transmission_color: [color; 3],
        transmission_depth: 1.0,
        geometry_opacity: opacity,
        ..OpenPbrParams::default()
    }
}

fn cube(center: Vec3, side: f32, material_index: usize) -> TriangleMesh {
    TriangleMesh {
        positions: [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ]
        .map(|point| center + Vec3::from_array(point) * (side * 0.5))
        .into(),
        indices: vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        material_index,
        ..TriangleMesh::default()
    }
}

fn axial_scene(z: f32) -> Scene {
    Scene {
        camera: Camera {
            position: Vec3::Z * z,
            target: Vec3::new(0.0, 0.0, -1.0),
            vertical_fov: 0.001,
            ..Camera::default()
        },
        environment: EnvironmentMap::Uniform(Rgb::ONE),
        ..Scene::default()
    }
}

fn trace(scene: Scene, settings: &RenderConfig) -> physalis_render::PixelTrace {
    render_pixel_trace(&CompiledScene::new(scene).unwrap(), 0, 0, settings).unwrap()
}

#[test]
fn touching_boxes_cross_both_boundaries_in_either_mesh_order() {
    let mut scene = axial_scene(4.0);
    scene.materials = vec![absorbing_box(0.5, 1.0), absorbing_box(0.25, 1.0)];
    scene.meshes = vec![cube(Vec3::Z * 0.5, 1.0, 0), cube(Vec3::NEG_Z * 0.5, 1.0, 1)];
    let front_first = trace(scene.clone(), &config(32));
    scene.meshes.reverse();
    let back_first = trace(scene, &config(32));
    for (a, b) in front_first.samples.iter().zip(&back_first.samples) {
        assert_eq!(a.radiance, b.radiance);
        assert!((a.radiance.luminance() - 0.125).abs() < 2e-6);
        assert_eq!(a.hits.len(), 3);
        assert_eq!(b.hits.len(), 3);
    }
    println!(
        "Touching boxes, forward and reversed mesh order: {:.9}, {:.9}",
        front_first.radiance.luminance(),
        back_first.radiance.luminance()
    );
}

#[test]
fn initial_containment_applies_before_an_internal_emitter() {
    let mut scene = axial_scene(0.0);
    scene.materials = vec![absorbing_box(0.5, 1.0)];
    scene.meshes = vec![cube(Vec3::ZERO, 4.0, 0)];
    scene.lights.push(Light::TriangleArea(TriangleAreaLight {
        vertices: [
            Vec3::new(-0.5, -0.5, -1.0),
            Vec3::new(0.5, -0.5, -1.0),
            Vec3::new(0.0, 0.5, -1.0),
        ],
        radiance: Rgb::ONE,
        two_sided: false,
    }));
    let result = trace(scene.clone(), &config(32));
    for sample in &result.samples {
        assert!(sample.hits.is_empty());
        assert!((sample.radiance.luminance() - 0.5).abs() < 2e-6);
    }
    scene.materials.push(absorbing_box(0.25, 1.0));
    scene.meshes.insert(0, cube(Vec3::ZERO, 3.0, 1));
    let nested = trace(scene, &config(32));
    for sample in &nested.samples {
        assert!((sample.radiance.luminance() - 0.25).abs() < 2e-6);
    }
    println!(
        "Internal emitter, single and nested box: {:.9}, {:.9}",
        result.radiance.luminance(),
        nested.radiance.luminance()
    );
}

#[test]
fn initial_containment_orders_nested_boxes_with_a_shared_face() {
    let mut scene = axial_scene(0.0);
    scene.materials = vec![absorbing_box(0.25, 1.0), absorbing_box(0.5, 1.0)];
    scene.meshes = vec![cube(-Vec3::Z, 4.0, 1), cube(Vec3::ZERO, 2.0, 0)];
    scene.lights.push(Light::TriangleArea(TriangleAreaLight {
        vertices: [
            Vec3::new(-0.5, -0.5, -0.5),
            Vec3::new(0.5, -0.5, -0.5),
            Vec3::new(0.0, 0.5, -0.5),
        ],
        radiance: Rgb::ONE,
        two_sided: false,
    }));
    let settings = config(32);
    let outer_first = trace(scene.clone(), &settings);
    scene.meshes.reverse();
    let inner_first = trace(scene.clone(), &settings);
    println!(
        "Shared-face nested boxes, outer and inner mesh first: {:.9}, {:.9}",
        outer_first.radiance.luminance(),
        inner_first.radiance.luminance()
    );
    for (outer, inner) in outer_first.samples.iter().zip(&inner_first.samples) {
        assert_eq!(outer.radiance, inner.radiance);
        assert!((inner.radiance.luminance() - 0.25_f32.sqrt()).abs() < 2e-6);
        assert!(outer.hits.is_empty() && inner.hits.is_empty());
    }

    scene.camera.position.z = 2.0;
    let from_outside = trace(scene, &settings);
    for sample in &from_outside.samples {
        assert_eq!(sample.hits.len(), 1);
        assert!((sample.radiance.luminance() - 0.25_f32.powf(1.5)).abs() < 2e-6);
    }
    println!(
        "Shared-face nested boxes from outside: {:.9}",
        from_outside.radiance.luminance()
    );
}

#[test]
fn fractional_solid_coverage_is_independent_of_camera_distance() {
    let mut scene = axial_scene(4.0);
    scene.materials = vec![absorbing_box(0.25, 0.5)];
    scene.meshes = vec![cube(Vec3::ZERO, 1.0, 0)];
    let settings = RenderConfig {
        seed: 23,
        ..config(64)
    };
    let near = trace(scene.clone(), &settings);
    scene.camera.position.z = 6.0;
    let far = trace(scene, &settings);
    let mut covered = 0;
    for (a, b) in near.samples.iter().zip(&far.samples) {
        let a = a.radiance.luminance();
        let b = b.radiance.luminance();
        assert!((a - b).abs() < 2e-6, "{a} vs {b}");
        assert!((a - 0.25).abs() < 2e-6 || (a - 1.0).abs() < 2e-6);
        covered += usize::from(a < 0.5);
    }
    assert!(covered > 0 && covered < near.samples.len());
    println!(
        "50% opacity box, seed 23 sample 8, camera z=4 and z=6: {:.9}, {:.9}; {} covered of {}",
        near.samples[8].radiance.luminance(),
        far.samples[8].radiance.luminance(),
        covered,
        near.samples.len()
    );
}

#[test]
fn fractional_solid_casts_one_coverage_shadow() {
    let mut scene = axial_scene(4.0);
    scene.environment = EnvironmentMap::Uniform(Rgb::ZERO);
    scene.materials = vec![OpenPbrParams::default(), absorbing_box(0.25, 0.5)];
    scene.meshes = vec![TriangleMesh::quad(
        Vec3::new(-1.0, -1.0, 0.0),
        Vec3::X * 2.0,
        Vec3::Y * 2.0,
        0,
    )];
    scene.lights.push(Light::Point(PointLight {
        position: Vec3::new(2.0, 0.0, 2.0),
        intensity: Rgb::ONE,
    }));
    let settings = config(64);
    let clear = trace(scene.clone(), &settings).radiance.luminance();
    scene.meshes.push(cube(Vec3::new(1.0, 0.0, 1.0), 1.0, 1));
    let shadowed = trace(scene, &settings).radiance.luminance();
    assert!(clear > 0.0);
    assert!((shadowed / clear - 0.5).abs() < 2e-6);
    println!(
        "50% opacity box, shadow radiance ratio: {:.9}",
        shadowed / clear
    );
}

#[test]
fn dwivedi_agrees_for_chromatic_anisotropic_subsurface() {
    let mut scene = sphere(sss([0.10, 0.20, 0.45]));
    scene.materials[0].specular_ior = 1.0;
    scene.materials[0].subsurface_radius = 0.08;
    scene.materials[0].subsurface_radius_scale = [0.50, 0.75, 1.0];
    scene.materials[0].subsurface_scatter_anisotropy = 0.55;
    let scene = CompiledScene::new(scene).unwrap();
    let mut settings = RenderConfig {
        seed: 17,
        ..config(32768)
    };
    let off = render_pixel_trace(&scene, 0, 0, &settings).unwrap();
    settings.enable_sss_guiding = true;
    settings.seed = 23;
    let on = render_pixel_trace(&scene, 0, 0, &settings).unwrap();
    for (channel, name) in ["R", "G", "B"].into_iter().enumerate() {
        let moments = |trace: &physalis_render::PixelTrace| {
            let n = trace.samples.len() as f64;
            let mean = f64::from(trace.radiance.to_array()[channel]);
            let variance = trace
                .samples
                .iter()
                .map(|path| (f64::from(path.radiance.to_array()[channel]) - mean).powi(2))
                .sum::<f64>()
                / (n - 1.0);
            (mean, variance, (variance / n).sqrt())
        };
        let (off_mean, off_var, off_se) = moments(&off);
        let (on_mean, on_var, on_se) = moments(&on);
        println!(
            "Chromatic anisotropic {name} OFF: mean {off_mean:.9}, variance {off_var:.9}, SE {off_se:.9}; ON: mean {on_mean:.9}, variance {on_var:.9}, SE {on_se:.9}"
        );
        assert!((off_mean - on_mean).abs() < 5.0 * off_se.hypot(on_se));
    }
}

#[test]
fn trace_records_dwivedi_guided_subsurface_steps() {
    let mut scene = sphere(sss([0.20, 0.35, 0.50]));
    scene.materials[0].specular_ior = 1.0;
    scene.materials[0].subsurface_radius = 0.12;
    let compiled = CompiledScene::new(scene).unwrap();

    let mut settings = config(64);
    let unguided = render_pixel_trace(&compiled, 0, 0, &settings).unwrap();
    let unguided_steps: Vec<_> = unguided
        .samples
        .iter()
        .flat_map(|sample| &sample.volume)
        .filter(|vertex| vertex.scatter.subsurface)
        .collect();
    assert!(!unguided_steps.is_empty());
    assert!(
        unguided_steps
            .iter()
            .all(|vertex| !vertex.scatter.dwivedi_guided)
    );

    settings.enable_sss_guiding = true;
    let guided = render_pixel_trace(&compiled, 0, 0, &settings).unwrap();
    let guided_steps: Vec<_> = guided
        .samples
        .iter()
        .flat_map(|sample| &sample.volume)
        .filter(|vertex| vertex.scatter.subsurface)
        .collect();
    assert!(!guided_steps.is_empty());
    assert!(
        guided_steps
            .iter()
            .any(|vertex| vertex.scatter.dwivedi_guided)
    );
    assert!(
        guided_steps
            .iter()
            .any(|vertex| !vertex.scatter.dwivedi_guided)
    );
}
