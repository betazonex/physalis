//! End-to-end CLI tests for `mtlx` subcommands and direct `.mtlx` loading in `render` and `furnace`.

use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use physalis_bsdf::OpenPbrParams;
use physalis_math::{Rgb, Vec3};
use physalis_mtlx::{export_openpbr, parse_openpbr};
use physalis_render::Framebuffer;
use physalis_scene::{Camera, EnvironmentMap, Scene, TriangleMesh};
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
        let path = std::env::temp_dir().join(format!(
            "physalis-cli-mtlx-{}-{stamp}-{id}",
            std::process::id()
        ));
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
        "command {:?} failed:\nstdout: {}\nstderr: {}",
        args,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    result.stdout
}

#[test]
fn material_selection_guidance_uses_the_subcommands_flag() {
    let scratch = Scratch::new();
    let json = scratch.path("material.json");
    let mtlx = scratch.path("multi.mtlx");
    let preview = scratch.path("preview.exr");
    fs::write(
        &json,
        serde_json::to_vec(&OpenPbrParams::default()).unwrap(),
    )
    .unwrap();
    fs::write(
        &mtlx,
        r#"<materialx version="1.39">
  <open_pbr_surface name="First" type="surfaceshader" />
  <open_pbr_surface name="Second" type="surfaceshader" />
</materialx>"#,
    )
    .unwrap();

    let invalid_convert = cli(&["mtlx", "convert", &json, "-o", &mtlx, "--material", "First"]);
    assert!(!invalid_convert.status.success());
    assert!(
        String::from_utf8_lossy(&invalid_convert.stderr)
            .contains("--material can only be used with .mtlx files")
    );

    let invalid_furnace = cli(&["furnace", "--material", &json, "--mtlx-material", "First"]);
    assert!(!invalid_furnace.status.success());
    assert!(
        String::from_utf8_lossy(&invalid_furnace.stderr)
            .contains("--mtlx-material can only be used with .mtlx files")
    );

    for (args, flag) in [
        (vec!["mtlx", "convert", &mtlx, "-o", &json], "--material"),
        (vec!["render", &mtlx, "-o", &preview], "--mtlx-material"),
        (vec!["furnace", "--material", &mtlx], "--mtlx-material"),
        (
            vec!["inspect-pixel", &mtlx, "--x", "0", "--y", "0"],
            "--mtlx-material",
        ),
    ] {
        let ambiguous = cli(&args);
        assert!(!ambiguous.status.success());
        let stderr = String::from_utf8_lossy(&ambiguous.stderr);
        assert!(
            stderr.contains(&format!("Use {flag} to select a material")),
            "command {args:?} reported {stderr}"
        );
    }
}

#[test]
fn mtlx_validate_and_inspect_report_metadata_warnings_and_errors() {
    let scratch = Scratch::new();
    let multi_path = scratch.path("multi.mtlx");
    let invalid_path = scratch.path("invalid.mtlx");
    let nodegraph_path = scratch.path("graph.mtlx");

    let multi_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<materialx version="1.39" colorspace="lin_rec709">
  <open_pbr_surface name="SR_Copper" type="surfaceshader">
    <input name="base_color" type="color3" value="0.95, 0.64, 0.54" />
    <input name="base_metalness" type="float" value="1.0" />
    <input name="specular_roughness" type="float" value="0.2" />
    <input name="thin_film_thickness" type="float" value="450.0" unittype="distance" unit="nm" />
  </open_pbr_surface>
  <surfacematerial name="M_Copper" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="SR_Copper" />
  </surfacematerial>
  <open_pbr_surface name="SR_Glass" type="surfaceshader">
    <input name="transmission_weight" type="float" value="1.0" />
    <input name="specular_roughness" type="float" value="0.0" />
    <input name="subsurface_radius" type="float" value="5.0" unittype="distance" unit="centimeter" />
  </open_pbr_surface>
  <surfacematerial name="M_Glass" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="SR_Glass" />
  </surfacematerial>
</materialx>
"#;
    fs::write(&multi_path, multi_xml).unwrap();

    // Validate full document (human & JSON).
    let text = String::from_utf8(success(&["mtlx", "validate", &multi_path])).unwrap();
    assert!(text.contains("Valid MaterialX 1.39"));
    assert!(text.contains("2 material(s)"));

    let json_out: Value =
        serde_json::from_slice(&success(&["mtlx", "validate", &multi_path, "--json"])).unwrap();
    assert_eq!(json_out["valid"], true);
    assert_eq!(json_out["version"], "1.39");
    assert_eq!(json_out["colorspace"], "lin_rec709");
    assert_eq!(
        json_out["materials"],
        serde_json::json!(["M_Copper", "M_Glass"])
    );

    // Validate with missing material name fails.
    let missing = cli(&["mtlx", "validate", &multi_path, "--material", "NoSuch"]);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("NoSuch"));

    // Inspect all materials as JSON & filtered material with custom scene scale.
    let inspect_all: Value =
        serde_json::from_slice(&success(&["mtlx", "inspect", &multi_path, "--json"])).unwrap();
    assert_eq!(inspect_all["materials"].as_array().unwrap().len(), 2);
    assert!(
        (inspect_all["materials"][0]["params"]["thin_film_thickness"]
            .as_f64()
            .unwrap()
            - 0.45)
            .abs()
            < 1e-6
    );

    let inspect_cm: Value = serde_json::from_slice(&success(&[
        "mtlx",
        "inspect",
        &multi_path,
        "--material",
        "M_Glass",
        "--meters-per-scene-unit",
        "0.01",
        "--json",
    ]))
    .unwrap();
    assert_eq!(inspect_cm["materials"].as_array().unwrap().len(), 1);
    assert_eq!(inspect_cm["materials"][0]["material_name"], "M_Glass");
    assert_eq!(
        inspect_cm["materials"][0]["params"]["subsurface_radius"].as_f64(),
        Some(5.0)
    );

    // Human-readable inspect works too.
    let human = String::from_utf8(success(&[
        "mtlx",
        "inspect",
        &multi_path,
        "--material",
        "M_Copper",
    ]))
    .unwrap();
    assert!(human.contains("Material: M_Copper"));
    assert!(human.contains("base_metalness: 1"));

    // Invalid document reports line & column and exits non-zero.
    fs::write(
        &invalid_path,
        "<materialx version=\"1.39\">\n  <open_pbr_surface name=\"S\" type=\"surfaceshader\">\n    <input name=\"base_weight\" type=\"float\" value=\"NaN\" />\n  </open_pbr_surface>\n</materialx>\n",
    )
    .unwrap();
    let bad = cli(&["mtlx", "validate", &invalid_path, "--json"]);
    assert!(!bad.status.success());
    let bad_json: Value = serde_json::from_slice(&bad.stdout).unwrap();
    assert_eq!(bad_json["valid"], false);
    assert_eq!(bad_json["position"]["line"], 3);
    assert_eq!(bad_json["position"]["column"], 5);

    // Unsupported nodegraph fails clearly.
    fs::write(
        &nodegraph_path,
        "<materialx version=\"1.39\">\n  <nodegraph name=\"NG\">\n    <image name=\"tex\" type=\"color3\" />\n  </nodegraph>\n</materialx>\n",
    )
    .unwrap();
    let ng = cli(&["mtlx", "validate", &nodegraph_path]);
    assert!(!ng.status.success());
    assert!(String::from_utf8_lossy(&ng.stderr).contains("nodegraph"));

    // Security rejection via CLI: DTD and XInclude exit non-zero.
    let xxe_path = scratch.path("xxe.mtlx");
    fs::write(
        &xxe_path,
        "<?xml version=\"1.0\"?>\n<!DOCTYPE materialx [ <!ENTITY a \"b\"> ]>\n<materialx version=\"1.39\"/>\n",
    )
    .unwrap();
    let xxe = cli(&["mtlx", "validate", &xxe_path]);
    assert!(!xxe.status.success());
    assert!(String::from_utf8_lossy(&xxe.stderr).contains("DTD"));
}

#[test]
fn mtlx_convert_round_trips_standalone_and_physalis_scene_json() {
    let scratch = Scratch::new();
    let mtlx_in = scratch.path("source.mtlx");
    let standalone_json = scratch.path("material.json");
    let scene_json = scratch.path("material.physalis.json");
    let mtlx_from_standalone = scratch.path("from-standalone.mtlx");
    let mtlx_from_scene = scratch.path("from-scene.mtlx");

    let params = OpenPbrParams {
        base_color: [0.2, 0.4, 0.6],
        base_metalness: 0.75,
        specular_roughness: 0.18,
        coat_weight: 0.5,
        coat_roughness: 0.08,
        thin_film_weight: 0.6,
        thin_film_thickness: 0.42,
        emission_luminance: 340.0,
        emission_color: [1.0, 0.8, 0.5],
        geometry_opacity: 0.85,
        geometry_thin_walled: true,
        ..OpenPbrParams::default()
    };
    fs::write(&mtlx_in, export_openpbr(&params).unwrap()).unwrap();

    // .mtlx -> standalone .json -> .mtlx
    success(&["mtlx", "convert", &mtlx_in, "-o", &standalone_json]);
    let parsed_standalone: OpenPbrParams =
        serde_json::from_str(&fs::read_to_string(&standalone_json).unwrap()).unwrap();
    assert_eq!(parsed_standalone, params);

    success(&[
        "mtlx",
        "convert",
        &standalone_json,
        "-o",
        &mtlx_from_standalone,
        "--material-name",
        "ConvertedMat",
        "--omit-defaults",
    ]);
    let back_standalone =
        parse_openpbr(&fs::read_to_string(&mtlx_from_standalone).unwrap()).unwrap();
    assert_eq!(back_standalone, params);

    // .mtlx -> .physalis.json -> .mtlx
    success(&["mtlx", "convert", &mtlx_in, "-o", &scene_json]);
    let parsed_scene = Scene::from_json(&fs::read_to_string(&scene_json).unwrap()).unwrap();
    assert_eq!(parsed_scene.materials.len(), 1);
    assert_eq!(parsed_scene.materials[0], params);

    success(&["mtlx", "convert", &scene_json, "-o", &mtlx_from_scene]);
    let back_scene = parse_openpbr(&fs::read_to_string(&mtlx_from_scene).unwrap()).unwrap();
    assert_eq!(back_scene, params);

    // Extract material slot 1 from a multi-material .physalis.json scene.
    let multi_scene_path = scratch.path("multi.physalis.json");
    let slot1_mtlx = scratch.path("slot1.mtlx");
    let multi_scene = Scene {
        materials: vec![
            OpenPbrParams::default(),
            OpenPbrParams {
                base_color: [0.3, 0.6, 0.9],
                ..OpenPbrParams::default()
            },
        ],
        ..Scene::default()
    };
    fs::write(&multi_scene_path, multi_scene.to_json().unwrap()).unwrap();
    success(&[
        "mtlx",
        "convert",
        &multi_scene_path,
        "--material-index",
        "1",
        "-o",
        &slot1_mtlx,
    ]);
    let slot1 = parse_openpbr(&fs::read_to_string(&slot1_mtlx).unwrap()).unwrap();
    assert_eq!(slot1.base_color, [0.3, 0.6, 0.9]);
}

#[test]
fn render_and_furnace_load_mtlx_materials_directly() {
    let scratch = Scratch::new();
    let diffuse_mtlx = scratch.path("diffuse.mtlx");
    let scene_path = scratch.path("quad.physalis.json");
    let exr_override = scratch.path("override.exr");
    let png_direct = scratch.path("direct.png");

    let albedo = [0.25_f32, 0.5, 0.75];
    let diffuse_params = OpenPbrParams {
        base_color: albedo,
        specular_weight: 0.0,
        ..OpenPbrParams::default()
    };
    fs::write(&diffuse_mtlx, export_openpbr(&diffuse_params).unwrap()).unwrap();

    // 1. Render a native scene with a `.mtlx` material override on slot 0.
    let scene = Scene {
        camera: Camera {
            position: Vec3::Z * 3.0,
            ..Camera::default()
        },
        materials: vec![OpenPbrParams {
            base_color: [1.0, 0.0, 0.0],
            specular_weight: 0.0,
            ..OpenPbrParams::default()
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
    fs::write(&scene_path, scene.to_json().unwrap()).unwrap();

    success(&[
        "render",
        &scene_path,
        "--material",
        &diffuse_mtlx,
        "--width",
        "5",
        "--height",
        "5",
        "--spp",
        "16",
        "--no-nee",
        "--output",
        &exr_override,
    ]);
    let frame = Framebuffer::read_exr(&exr_override).unwrap();
    let center = frame.pixel(2, 2).unwrap().to_array();
    for i in 0..3 {
        assert!(
            (center[i] - albedo[i]).abs() < 1e-4,
            "channel {i}: expected {}, got {}",
            albedo[i],
            center[i]
        );
    }

    // 2. Render a standalone `.mtlx` file directly onto the MaterialBall preview scene.
    success(&[
        "render",
        &diffuse_mtlx,
        "--width",
        "5",
        "--height",
        "3",
        "--spp",
        "2",
        "--max-bounces",
        "2",
        "--output",
        &png_direct,
    ]);
    let png_bytes = fs::read(&png_direct).unwrap();
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");

    // 3. White furnace directly from `.mtlx` (including multi-material selection).
    let report: Value = serde_json::from_slice(&success(&[
        "furnace",
        "--material",
        &diffuse_mtlx,
        "--spp",
        "64",
        "--json",
        "--tolerance",
        "0.01",
    ]))
    .unwrap();
    assert_eq!(report["samples"][0]["sample_count"], 64);
    assert!(report["max_excess"].as_f64().unwrap() <= 0.01);
    let measured_albedo: [f32; 3] =
        serde_json::from_value(report["samples"][0]["directional_albedo"].clone()).unwrap();
    for i in 0..3 {
        assert!(
            (measured_albedo[i] - albedo[i]).abs() < 0.02,
            "furnace channel {i}: expected {}, got {}",
            albedo[i],
            measured_albedo[i]
        );
    }

    // Multi-material `.mtlx` with `--mtlx-material` in both `furnace` and `render --builtin`.
    let multi_mtlx = scratch.path("multi.mtlx");
    fs::write(
        &multi_mtlx,
        r#"<?xml version="1.0"?>
<materialx version="1.39">
  <open_pbr_surface name="SR_White" type="surfaceshader">
    <input name="base_color" type="color3" value="1.0, 1.0, 1.0" />
    <input name="specular_weight" type="float" value="0.0" />
  </open_pbr_surface>
  <surfacematerial name="M_White" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="SR_White" />
  </surfacematerial>
  <open_pbr_surface name="SR_Metal" type="surfaceshader">
    <input name="base_color" type="color3" value="1.0, 1.0, 1.0" />
    <input name="base_metalness" type="float" value="1.0" />
    <input name="specular_roughness" type="float" value="0.3" />
  </open_pbr_surface>
  <surfacematerial name="M_Metal" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="SR_Metal" />
  </surfacematerial>
</materialx>
"#,
    )
    .unwrap();
    success(&[
        "furnace",
        "--material",
        &multi_mtlx,
        "--mtlx-material",
        "M_Metal",
        "--spp",
        "32",
        "--tolerance",
        "0.05",
    ]);
    let builtin_exr = scratch.path("builtin.exr");
    success(&[
        "render",
        "--builtin",
        "material-ball",
        "--material",
        &multi_mtlx,
        "--mtlx-material",
        "M_White",
        "--width",
        "4",
        "--height",
        "4",
        "--spp",
        "2",
        "--output",
        &builtin_exr,
    ]);
    assert_eq!(Framebuffer::read_exr(&builtin_exr).unwrap().width, 4);

    // Out-of-bounds --material-index fails cleanly.
    let oob = cli(&[
        "render",
        &scene_path,
        "--material",
        &diffuse_mtlx,
        "--material-index",
        "5",
        "--width",
        "2",
        "--height",
        "2",
        "--spp",
        "1",
        "--output",
        &exr_override,
    ]);
    assert!(!oob.status.success());
    assert!(String::from_utf8_lossy(&oob.stderr).contains("out of bounds"));
}

#[test]
fn m3_gallery_native_and_materialx_renders_match() {
    use physalis_scene::presets::{self, Preset};

    let scratch = Scratch::new();
    let scene_path = scratch.path("m3.physalis.json");
    let unlit_scene_path = scratch.path("m3-unlit.physalis.json");
    let mtlx = scratch.path("coated-emitter.mtlx");
    let primary = scratch.path("native.exr");
    let round_trip = scratch.path("materialx.exr");
    let control = scratch.path("unlit.exr");
    let mut scene = presets::scene(Preset::M3Verification, 1.5).unwrap();
    let emitter = scene
        .materials
        .iter()
        .position(|material| material.emission_luminance > 0.0)
        .unwrap();
    let slot = emitter.to_string();
    fs::write(&scene_path, scene.to_json().unwrap()).unwrap();

    success(&[
        "mtlx",
        "convert",
        &scene_path,
        "--material-index",
        &slot,
        "--material-name",
        "CoatedEmitter",
        "-o",
        &mtlx,
    ]);

    let render = |path: &str, output: &str, overrides: &[&str]| {
        let mut args = vec![
            "render",
            path,
            "--width",
            "18",
            "--height",
            "12",
            "--spp",
            "16",
            "--seed",
            "19",
            "--sss-guiding",
            "-o",
            output,
        ];
        args.extend(overrides);
        success(&args);
    };
    render(&scene_path, &primary, &[]);
    scene.materials[emitter].emission_luminance = 0.0;
    fs::write(&unlit_scene_path, scene.to_json().unwrap()).unwrap();
    render(
        &unlit_scene_path,
        &round_trip,
        &[
            "--material",
            &mtlx,
            "--mtlx-material",
            "CoatedEmitter",
            "--material-index",
            &slot,
        ],
    );

    let compare = |other: &str| {
        cli(&[
            "diff",
            &primary,
            other,
            "--max-rmse",
            "0",
            "--max-mae",
            "0",
            "--json",
        ])
    };
    let diff = compare(&round_trip);
    assert!(diff.status.success());
    let report: Value = serde_json::from_slice(&diff.stdout).unwrap();
    assert_eq!(report["rmse"].as_f64(), Some(0.0));
    assert_eq!(report["mae"].as_f64(), Some(0.0));

    render(&unlit_scene_path, &control, &[]);
    let diff = compare(&control);
    assert!(!diff.status.success());
    let report: Value = serde_json::from_slice(&diff.stdout).unwrap();
    assert!(report["rmse"].as_f64().unwrap() > 0.0);
    assert!(report["mae"].as_f64().unwrap() > 0.0);

    let furnace = |file, extra: &[&str]| {
        let mut args = vec![
            "furnace",
            "--material",
            file,
            "--spp",
            "128",
            "--seed",
            "19",
            "--json",
        ];
        args.extend(extra);
        let json: Value = serde_json::from_slice(&success(&args)).unwrap();
        json
    };
    assert_eq!(
        furnace(&scene_path, &["--material-index", &slot]),
        furnace(&mtlx, &[]),
    );
}
