//! End-to-end transport checks for solid homogeneous media.

use physalis_bsdf::{OpenPbrParams, OpticalCoefficients};
use physalis_math::{Rgb, Vec3};
use physalis_render::{CompiledScene, RenderConfig, SamplerKind, render_pixel_trace};
use physalis_scene::{Camera, EnvironmentMap, Light, PointLight, Scene, TriangleMesh};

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
    let params = sss([1.0; 3]);
    assert_eq!(
        OpticalCoefficients::subsurface(&params).absorption,
        Rgb::ZERO
    );
    let scene = CompiledScene::new(sphere(params)).unwrap();
    let trace = render_pixel_trace(&scene, 0, 0, &config(8192)).unwrap();
    let (mean, variance) = statistics(&trace);
    let se = (variance / trace.samples.len() as f64).sqrt();
    println!("White SSS furnace: mean {mean:.9}, variance {variance:.9}, SE {se:.9}");
    assert!((mean - 1.0).abs() < 5.0 * se + 0.002);
    assert!(trace.samples.iter().any(|path| {
        path.volume.iter().any(|vertex| vertex.scatter.subsurface)
            && !path.subsurface_exits.is_empty()
    }));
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
