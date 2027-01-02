//! End-to-end tests for the installed render and diagnostics commands.

use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use physalis_math::Rgb;
use physalis_render::Framebuffer;
use serde_json::Value;

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("physalis-cli-{}-{stamp}-{id}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self, filename: &str) -> String {
        self.0
            .join(filename)
            .into_os_string()
            .into_string()
            .unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_physalis-cli"))
        .args(args)
        .output()
        .unwrap()
}

fn success(args: &[&str]) -> Vec<u8> {
    let result = cli(args);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    result.stdout
}

#[test]
fn furnace_accepts_presets_and_material_files() {
    let scratch = Scratch::new();
    let material = scratch.path("material.json");
    let params = physalis_bsdf::OpenPbrParams {
        base_color: [1.0; 3],
        specular_weight: 0.0,
        ..physalis_bsdf::OpenPbrParams::default()
    };
    fs::write(&material, serde_json::to_vec(&params).unwrap()).unwrap();
    let report = success(&[
        "furnace",
        "--preset",
        "furnace-diffuse",
        "--spp",
        "64",
        "--json",
        "--tolerance",
        "0.001",
    ]);
    let report: Value = serde_json::from_slice(&report).unwrap();
    assert_eq!(report["samples"][0]["sample_count"], 64);
    assert!(report["max_excess"].as_f64().unwrap() <= 0.001);

    let summary = success(&["furnace", "--material", &material, "--spp", "32"]);
    assert!(
        String::from_utf8(summary)
            .unwrap()
            .contains("Maximum excess")
    );
    assert!(
        !cli(&["furnace", "--preset", "glass", "--tolerance", "NaN"])
            .status
            .success()
    );
}

#[test]
fn default_furnace_json_matches_the_shared_sweep_and_tolerance_verdict() {
    use physalis_bsdf::{OpenPbrBsdf, diagnostics::white_furnace};
    use physalis_scene::presets::Preset;

    let bsdf = OpenPbrBsdf::new(&Preset::FurnaceGlass.material()).unwrap();
    let angles = [0.0_f32, 30.0, 60.0, 80.0, 100.0, 120.0, 150.0, 180.0];
    let expected = white_furnace(&bsdf, &angles.map(f32::to_radians), 8192, 0).unwrap();
    let result = cli(&[
        "furnace",
        "--preset",
        "glass",
        "--json",
        "--tolerance",
        "0.01",
    ]);
    assert_eq!(
        result.status.success(),
        f64::from(expected.max_excess) <= 0.01
    );
    let actual: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(
        (actual["max_excess"].as_f64().unwrap() as f32).to_bits(),
        expected.max_excess.to_bits()
    );
    let actual_samples = actual["samples"].as_array().unwrap();
    assert_eq!(actual_samples.len(), angles.len());
    for ((point, angle), sample) in actual_samples.iter().zip(angles).zip(expected.samples) {
        assert_eq!(point["angle_degrees"].as_f64(), Some(f64::from(angle)));
        assert_eq!(
            point["sample_count"].as_u64(),
            Some(u64::from(sample.sample_count))
        );
        for (field, rgb) in [
            ("directional_albedo", sample.directional_albedo),
            ("standard_error", sample.standard_error),
            ("radiance", sample.radiance),
        ] {
            let actual: [f32; 3] = serde_json::from_value(point[field].clone()).unwrap();
            assert_eq!(actual.map(f32::to_bits), rgb.to_array().map(f32::to_bits));
        }
    }
}

#[test]
fn render_and_inspect_share_settings_and_support_native_scenes() {
    let scratch = Scratch::new();
    let scene = scratch.path("white.physalis.json");
    let exr = scratch.path("frame.exr");
    let png = scratch.path("frame.png");
    let trace = scratch.path("trace.json");
    fs::write(
        &scene,
        r#"{"materials":[],"environment":{"type":"uniform","radiance":[0.25,0.5,0.75]}}"#,
    )
    .unwrap();
    success(&[
        "render",
        &scene,
        "--width",
        "5",
        "--height",
        "3",
        "--spp",
        "4",
        "--seed",
        "9",
        "--no-nee",
        "--no-mis",
        "--max-bounces",
        "3",
        "--output",
        &exr,
    ]);
    let frame = Framebuffer::read_exr(&exr).unwrap();
    assert_eq!((frame.width, frame.height), (5, 3));
    assert_eq!(frame.pixel(2, 1), Some(Rgb::new(0.25, 0.5, 0.75)));

    success(&[
        "render",
        "--builtin",
        "material-ball",
        "--width",
        "5",
        "--height",
        "3",
        "--spp",
        "2",
        "--max-bounces",
        "3",
        "--exposure",
        "-1",
        "--output",
        &png,
    ]);
    let encoded = fs::read(&png).unwrap();
    assert_eq!(&encoded[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&encoded[16..24], &[0, 0, 0, 5, 0, 0, 0, 3]);

    success(&[
        "inspect-pixel",
        &scene,
        "--width",
        "5",
        "--height",
        "3",
        "--spp",
        "4",
        "--seed",
        "9",
        "--no-nee",
        "--no-mis",
        "--max-bounces",
        "3",
        "--x",
        "2",
        "--y",
        "1",
        "--output",
        &trace,
    ]);
    let trace: Value = serde_json::from_slice(&fs::read(trace).unwrap()).unwrap();
    assert_eq!(
        trace["radiance"],
        serde_json::to_value(frame.pixel(2, 1).unwrap()).unwrap()
    );
    assert_eq!(trace["samples"].as_array().unwrap().len(), 4);
    assert_eq!(trace["samples"][0]["terminate_reason"], "escaped");

    let stdout = success(&[
        "inspect-pixel",
        "--builtin",
        "furnace-glass",
        "--width",
        "1",
        "--height",
        "1",
        "--spp",
        "4",
        "--x",
        "0",
        "--y",
        "0",
    ]);
    let trace: Value = serde_json::from_slice(&stdout).unwrap();
    assert_eq!(trace["samples"].as_array().unwrap().len(), 4);
    let outside = cli(&[
        "inspect-pixel",
        &scene,
        "--width",
        "5",
        "--height",
        "3",
        "--spp",
        "1",
        "--x",
        "5",
        "--y",
        "1",
    ]);
    assert!(!outside.status.success());
    assert!(String::from_utf8_lossy(&outside.stderr).contains("outside the image"));
}

#[test]
fn inspect_pixel_skips_nee_on_builtin_smooth_glass() {
    let stdout = success(&[
        "inspect-pixel",
        "--builtin",
        "glass",
        "--width",
        "5",
        "--height",
        "5",
        "--x",
        "2",
        "--y",
        "2",
        "--spp",
        "1",
    ]);
    let trace: Value = serde_json::from_slice(&stdout).unwrap();
    let hits = trace["samples"][0]["hits"].as_array().unwrap();
    assert!(hits.len() >= 2);
    for hit in hits {
        assert_eq!(hit["scatter"]["lobe"], "dielectric_transmission");
        assert_eq!(hit["scatter"]["is_delta"], true);
        assert!(hit["nee"].is_null());
    }
}

#[test]
fn diff_prints_metrics_and_fails_independent_thresholds() {
    let scratch = Scratch::new();
    let black = scratch.path("black.exr");
    let white = scratch.path("white.exr");
    Framebuffer::new(1, 1, vec![Rgb::ZERO])
        .unwrap()
        .write_exr(&black)
        .unwrap();
    Framebuffer::new(1, 1, vec![Rgb::ONE])
        .unwrap()
        .write_exr(&white)
        .unwrap();

    let stdout = success(&[
        "diff",
        &black,
        &black,
        "--max-rmse",
        "0",
        "--max-mae",
        "0",
        "--json",
    ]);
    let metrics: Value = serde_json::from_slice(&stdout).unwrap();
    assert_eq!(metrics["rmse"], 0.0);
    assert_eq!(metrics["mae"], 0.0);

    for threshold in ["--max-rmse", "--max-mae"] {
        let result = cli(&["diff", &black, &white, threshold, "0.9", "--json"]);
        assert!(!result.status.success(), "{threshold} should fail");
        let metrics: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(metrics["rmse"], 1.0);
        assert_eq!(metrics["per_channel"][1]["max_abs_error"], 1.0);
    }
}

#[test]
fn furnace_sweep_reports_the_canonical_matrix() {
    let result = cli(&[
        "furnace",
        "--sweep",
        "--samples",
        "16",
        "--seed",
        "7",
        "--tolerance",
        "0",
        "--json",
    ]);
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("albedo excess"));
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert!(report["max_excess"].as_f64().unwrap() > 0.0);
    assert_eq!(report["seed"], 7);
    assert_eq!(report["spp"], 16);
    let cases = report["cases"].as_array().unwrap();
    let matrix: &[(&str, &[f64], usize)] = &[
        ("diffuse", &[0.0, 0.5, 1.0], 4),
        ("conductor", &[0.01, 0.25, 0.5, 0.8, 1.0], 4),
        ("dielectric_glass", &[0.01, 0.25, 0.5, 0.8], 8),
        ("layered_diffuse_dielectric", &[0.01, 0.25, 0.5, 0.8], 4),
        ("half_metallic", &[0.01, 0.25, 0.5, 0.8], 4),
        ("coat_diffuse", &[0.0, 0.25, 0.6], 4),
        ("coat_metal", &[0.0, 0.25, 0.6], 4),
        ("coat_glass", &[0.0, 0.25, 0.6], 8),
        ("anisotropic_colored_coat", &[0.0, 0.25, 0.6], 4),
        ("fuzz_diffuse", &[0.0, 0.5, 1.0], 4),
        ("fuzz_metal", &[0.0, 0.5, 1.0], 4),
        ("coat_fuzz_mixed", &[0.0, 0.25, 0.6], 4),
        ("film_dielectric", &[0.0, 0.25, 0.5, 0.8], 8),
        ("film_conductor", &[0.0, 0.25, 0.5, 0.8], 4),
        ("film_coat_fuzz", &[0.0, 0.25, 0.5, 0.8], 4),
        ("film_glass", &[0.0, 0.25, 0.5, 0.8], 8),
        ("thin_sheet", &[0.0, 0.005, 0.25, 0.5, 0.8], 8),
        ("anisotropic_conductor", &[0.01, 0.25, 0.5, 0.8], 4),
        ("anisotropic_dielectric_glass", &[0.01, 0.25, 0.5, 0.8], 8),
        ("thin_subsurface_only", &[0.0, 0.005, 0.25, 0.5, 0.8], 8),
        ("thin_subsurface", &[0.0, 0.005, 0.25, 0.5, 0.8], 8),
    ];
    let mut cases = cases.iter();
    for &(name, roughnesses, angles) in matrix {
        let azimuths: &[f64] = match name {
            "anisotropic_colored_coat"
            | "coat_fuzz_mixed"
            | "film_coat_fuzz"
            | "anisotropic_conductor"
            | "anisotropic_dielectric_glass" => &[0.0, 45.0, 90.0],
            _ => &[0.0],
        };
        for &roughness in roughnesses {
            for &azimuth in azimuths {
                let case = cases.next().unwrap();
                assert_eq!(case["azimuth_degrees"], azimuth);
                assert_eq!(case["material"], name);
                assert!((case["roughness"].as_f64().unwrap() - roughness).abs() < 1e-7);
                let samples = case["report"]["samples"].as_array().unwrap();
                assert_eq!(samples.len(), angles);
                assert_eq!(samples[0]["sample_count"], 16);
                if name == "dielectric_glass" {
                    assert_eq!(samples[4]["angle_degrees"], 100.0);
                    assert!(samples[4]["outgoing"][2].as_f64().unwrap() < 0.0);
                }
            }
        }
    }
    assert!(cases.next().is_none());
    assert!(
        !cli(&["furnace", "--sweep", "--preset", "glass"])
            .status
            .success()
    );
}

#[test]
fn canonical_scenes_agree_with_physical_and_sampling_references() {
    use physalis_bsdf::OpenPbrParams;
    use physalis_math::Vec3;
    use physalis_scene::{Camera, EnvironmentMap, Light, Scene, TriangleAreaLight, TriangleMesh};

    let scratch = Scratch::new();
    let input = scratch.path("scene.physalis.json");
    let actual = scratch.path("actual.exr");
    let reference = scratch.path("reference.exr");
    let round_trip = scratch.path("round-trip.exr");
    let white = OpenPbrParams {
        base_color: [1.0; 3],
        ..OpenPbrParams::default()
    };
    let albedo = [0.25, 0.5, 0.75];
    let mut scene = Scene {
        camera: Camera {
            position: Vec3::Z * 3.0,
            ..Camera::default()
        },
        materials: vec![OpenPbrParams {
            base_color: albedo,
            specular_weight: 0.0,
            ..white.clone()
        }],
        meshes: vec![TriangleMesh::quad(
            Vec3::new(-4.0, -4.0, 0.0),
            Vec3::X * 8.0,
            Vec3::Y * 8.0,
            0,
        )],
        environment: EnvironmentMap::Uniform(Rgb::ONE),
        ..Scene::default()
    };

    let render_scene = |scene: &Scene, output: &str, spp: &str, bsdf_only: bool| {
        fs::write(&input, scene.to_json().unwrap()).unwrap();
        let mut args = vec![
            "render", &input, "--width", "9", "--height", "9", "--seed", "19", "--spp", spp, "-o",
            output,
        ];
        if bsdf_only {
            args.push("--no-nee");
        }
        success(&args);
        Framebuffer::read_exr(output).unwrap()
    };
    let inspect_center = |bsdf_only: bool| {
        let mut args = vec![
            "inspect-pixel",
            &input,
            "--width",
            "9",
            "--height",
            "9",
            "--seed",
            "19",
            "--spp",
            "16",
            "--x",
            "4",
            "--y",
            "4",
        ];
        if bsdf_only {
            args.push("--no-nee");
        }
        let trace: Value = serde_json::from_slice(&success(&args)).unwrap();
        let samples = trace["samples"].as_array().unwrap();
        for sample in samples {
            let hit = &sample["hits"][0]["hit"];
            assert_eq!(hit["front_face"], true);
            let position: [f32; 3] = serde_json::from_value(hit["position"].clone()).unwrap();
            let distance = Vec3::from_array(position).distance(Vec3::Z * 3.0);
            assert!(
                (2.0..2.03).contains(&distance),
                "unexpected first hit distance: {distance}"
            );
        }
        trace
    };
    let compare = |a: &str, b: &str, rmse: &str, mae: &str| {
        success(&["diff", a, b, "--max-rmse", rmse, "--max-mae", mae, "--json"]);
    };
    let constant = |color| {
        Framebuffer::new(9, 9, vec![color; 81])
            .unwrap()
            .write_exr(&reference)
            .unwrap();
    };

    let diffuse = render_scene(&scene, &actual, "32", true);
    constant(Rgb::from_array(albedo));
    compare(&actual, &reference, "0.000001", "0.000001");
    diffuse.write_exr(&round_trip).unwrap();
    compare(&actual, &round_trip, "0", "0");

    scene.meshes = vec![TriangleMesh::uv_sphere(Vec3::ZERO, 1.0, 32, 16, 0).unwrap()];
    scene.materials[0] = OpenPbrParams {
        base_metalness: 1.0,
        specular_roughness: 0.25,
        ..white.clone()
    };
    let conductor = render_scene(&scene, &actual, "256", true);
    assert!(conductor.pixel(4, 4).unwrap().to_array()[0] > 0.97);
    constant(Rgb::ONE);
    compare(&actual, &reference, "0.045", "0.02");

    let conductor_trace = inspect_center(true);
    assert!(
        conductor_trace["samples"]
            .as_array()
            .unwrap()
            .iter()
            .any(|sample| { sample["hits"][0]["scatter"]["lobe"] == "metallic" })
    );

    scene.materials[0] = OpenPbrParams {
        specular_roughness: 0.0,
        transmission_weight: 1.0,
        ..white
    };
    let glass = render_scene(&scene, &actual, "256", false);
    assert!((glass.pixel(4, 4).unwrap().to_array()[0] - 1.0).abs() < 0.005);
    compare(&actual, &reference, "0.025", "0.01");

    let glass_trace = inspect_center(false);
    assert!(
        glass_trace["samples"]
            .as_array()
            .unwrap()
            .iter()
            .any(|sample| {
                let entry = &sample["hits"][0];
                let exit = &sample["hits"][1];
                entry["scatter"]["lobe"] == "dielectric_transmission"
                    && exit["hit"]["front_face"] == false
                    && exit["scatter"]["lobe"] == "dielectric_transmission"
            })
    );

    let mut backlit = scene.clone();
    let stripe = Rgb::new(1.0, 0.25, 0.0);
    backlit.environment =
        EnvironmentMap::from_pixels(4, 2, [Rgb::ONE, Rgb::ONE, stripe, Rgb::ONE].repeat(2))
            .unwrap();
    let refracted = render_scene(&backlit, &actual, "256", false);
    backlit.meshes.clear();
    let background = render_scene(&backlit, &actual, "256", false);
    assert!(
        (2..=6).any(|x| {
            let glass = refracted.pixel(x, 4).unwrap().to_array()[2];
            let clear = background.pixel(x, 4).unwrap().to_array()[2];
            (glass - clear).abs() > 0.15
        }),
        "expected refraction to shift the colored background stripe"
    );

    let mut colored = scene.clone();
    colored.materials[0].base_metalness = 1.0;
    colored.materials[0].transmission_weight = 0.0;
    colored.materials[0].specular_roughness = 0.25;
    colored.materials[0].base_color = albedo;
    let colored_conductor = render_scene(&colored, &actual, "256", true);
    let [red, _, blue] = colored_conductor.pixel(4, 4).unwrap().to_array();
    assert!(
        blue - red > 0.3,
        "expected colored reflection over a white background"
    );

    scene.materials[0] = OpenPbrParams {
        base_color: [0.6; 3],
        specular_weight: 0.0,
        ..OpenPbrParams::default()
    };
    scene.environment = EnvironmentMap::from_pixels(
        2,
        2,
        vec![
            Rgb::ONE,
            Rgb::ONE,
            Rgb::new(0.25, 0.25, 0.25),
            Rgb::new(0.25, 0.25, 0.25),
        ],
    )
    .unwrap();
    let no_emitter = render_scene(&scene, &actual, "512", false);
    scene.lights = vec![Light::TriangleArea(TriangleAreaLight {
        vertices: [
            Vec3::new(-1.0, -0.3, 2.0),
            Vec3::new(-0.8, 0.9, 1.6),
            Vec3::new(-1.5, 0.2, 1.1),
        ],
        radiance: Rgb::new(4.0, 4.0, 4.0),
        two_sided: true,
    })];
    let with_mis = render_scene(&scene, &actual, "512", false);
    render_scene(&scene, &reference, "2048", true);
    let mean = |image: &Framebuffer| {
        image
            .pixels
            .iter()
            .map(|pixel| pixel.to_array()[0])
            .sum::<f32>()
            / image.pixels.len() as f32
    };
    assert!(mean(&with_mis) > mean(&no_emitter) + 0.02);
    compare(&actual, &reference, "0.045", "0.025");
}

#[test]
fn inspect_pixel_reports_mesh_and_explicit_emission_and_opacity() {
    use physalis_bsdf::OpenPbrParams;
    use physalis_math::Vec3;
    use physalis_scene::{Camera, Light, Scene, TriangleAreaLight, TriangleMesh};

    let vertices = [
        Vec3::new(-2.0, -2.0, 0.0),
        Vec3::new(2.0, -2.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
    ];
    let mut scene = Scene {
        materials: vec![
            OpenPbrParams {
                geometry_opacity: 0.0,
                ..OpenPbrParams::default()
            },
            OpenPbrParams {
                emission_luminance: 683.0,
                ..OpenPbrParams::default()
            },
        ],
        camera: Camera {
            vertical_fov: 2.0,
            ..Camera::default()
        },
        meshes: vec![
            TriangleMesh {
                positions: vertices.map(|v| v + 0.5 * Vec3::Z).to_vec(),
                indices: vec![[0, 1, 2]],
                ..TriangleMesh::default()
            },
            TriangleMesh {
                positions: vertices.to_vec(),
                indices: vec![[0, 1, 2]],
                material_index: 1,
                ..TriangleMesh::default()
            },
        ],
        ..Scene::default()
    };
    let scratch = Scratch::new();
    let path = scratch.path("emission.json");
    let inspect = |scene: &Scene| {
        fs::write(&path, scene.to_json().unwrap()).unwrap();
        serde_json::from_slice::<Value>(&success(&[
            "inspect-pixel",
            &path,
            "--width",
            "1",
            "--height",
            "1",
            "--spp",
            "1",
            "--max-bounces",
            "0",
            "--x",
            "0",
            "--y",
            "0",
        ]))
        .unwrap()
    };
    let mesh = inspect(&scene);
    let sample = &mesh["samples"][0];
    assert_eq!(sample["opacity_pass_through"][0]["opacity"], 0.0);
    assert_eq!(sample["opacity_pass_through"][0]["bounce"], 0);
    assert_eq!(
        sample["hits"][0]["emission"]["source"]["mesh"]["mesh_index"],
        1
    );
    assert_eq!(sample["hits"][0]["emission"]["mis_weight"], 1.0);

    scene.lights.push(Light::TriangleArea(TriangleAreaLight {
        vertices,
        radiance: Rgb::ONE,
        two_sided: false,
    }));
    let light = inspect(&scene);
    assert_eq!(light["samples"][0]["emission"]["source"]["light"], 0);
    assert_eq!(light["samples"][0]["hits"].as_array().unwrap().len(), 0);
    assert_eq!(light["radiance"], mesh["radiance"]);
}
