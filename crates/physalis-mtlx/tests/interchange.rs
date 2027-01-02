//! Comprehensive tests for pure-Rust MaterialX 1.39 / OpenPBR 1.1.1 interchange.

use physalis_bsdf::OpenPbrParams;
use physalis_mtlx::{
    ColorSpace, ExportOptions, MAX_DOCUMENT_BYTES, MaterialSelection, MtlxError, MtlxWarningKind,
    ParseOptions, SourcePos, export_openpbr, export_openpbr_with_options, parse_document,
    parse_openpbr, parse_openpbr_with_options, to_lin_rec709,
};

fn full_non_default_params() -> OpenPbrParams {
    OpenPbrParams {
        base_weight: 0.85,
        base_color: [0.18, 0.42, 0.66],
        base_diffuse_roughness: 0.35,
        base_metalness: 0.45,
        specular_weight: 1.25,
        specular_color: [0.95, 0.88, 0.72],
        specular_roughness: 0.22,
        specular_roughness_anisotropy: 0.6,
        specular_ior: 1.72,
        transmission_weight: 0.4,
        transmission_color: [0.75, 0.92, 0.84],
        transmission_depth: 0.15,
        transmission_scatter: [0.1, 0.2, 0.3],
        transmission_scatter_anisotropy: -0.35,
        transmission_dispersion_scale: 0.5,
        transmission_dispersion_abbe_number: 34.5,
        subsurface_weight: 0.3,
        subsurface_color: [0.88, 0.52, 0.44],
        subsurface_radius: 0.025,
        subsurface_radius_scale: [0.9, 0.45, 0.2],
        subsurface_scatter_anisotropy: 0.55,
        coat_weight: 0.75,
        coat_color: [0.96, 0.94, 0.9],
        coat_roughness: 0.12,
        coat_roughness_anisotropy: 0.25,
        coat_ior: 1.54,
        coat_darkening: 0.8,
        fuzz_weight: 0.4,
        fuzz_color: [0.9, 0.85, 0.8],
        fuzz_roughness: 0.65,
        thin_film_weight: 0.7,
        thin_film_thickness: 0.42,
        thin_film_ior: 1.38,
        emission_luminance: 683.0,
        emission_color: [1.2, 0.8, 0.4],
        geometry_opacity: 0.9,
        geometry_thin_walled: true,
    }
}

#[test]
fn bidirectional_round_trip_covers_all_openpbr_fields() {
    for params in [OpenPbrParams::default(), full_non_default_params()] {
        let xml = export_openpbr(&params).expect("export should succeed");
        assert!(
            !xml.contains('\r'),
            "canonical XML must use LF line endings"
        );
        assert!(xml.contains("version=\"1.39\""));
        assert!(xml.contains("colorspace=\"lin_rec709\""));
        assert!(xml.contains("name=\"subsurface_radius_scale\" type=\"color3\""));
        assert!(xml.contains("colorspace=\"none\""));
        assert!(xml.contains("name=\"thin_film_thickness\""));
        assert!(xml.contains("unit=\"micrometer\""));
        assert!(xml.contains("name=\"emission_luminance\""));
        assert!(xml.contains("unit=\"nit\""));

        // Deterministic export produces byte-identical output.
        let xml_again = export_openpbr(&params).expect("second export should succeed");
        assert_eq!(xml, xml_again);

        let parsed = parse_openpbr(&xml).expect("round-trip parse should succeed");
        assert_eq!(parsed, params);
    }
}

#[test]
fn export_omit_defaults_and_xml_escaping_round_trip() {
    let params = OpenPbrParams {
        base_color: [0.1, 0.2, 0.3],
        geometry_thin_walled: true,
        ..OpenPbrParams::default()
    };
    let options = ExportOptions {
        material_name: "Gold & Silver <\"Coat\">".into(),
        shader_name: "SR_Gold & 'Silver'".into(),
        meters_per_scene_unit: 1.0,
        omit_defaults: true,
    };
    let xml = export_openpbr_with_options(&params, &options).expect("export should succeed");
    assert!(xml.contains("&amp;"));
    assert!(xml.contains("&lt;&quot;Coat&quot;&gt;"));
    assert!(xml.contains("&apos;Silver&apos;"));
    assert!(!xml.contains("coat_ior"));

    let mat = parse_openpbr_with_options(&xml, &ParseOptions::default())
        .expect("parse escaped XML should succeed");
    assert_eq!(
        mat.material_name.as_deref(),
        Some("Gold & Silver <\"Coat\">")
    );
    assert_eq!(mat.shader_name, "SR_Gold & 'Silver'");
    assert_eq!(mat.params, params);
    assert!(mat.warnings.is_empty());
}

#[test]
fn float_formatting_is_clean_and_exact_for_extremes() {
    let params = OpenPbrParams {
        base_weight: -0.0,
        specular_weight: 1.0e12,
        subsurface_radius: 1.0e-12,
        emission_luminance: 0.0,
        ..OpenPbrParams::default()
    };
    let xml = export_openpbr(&params).expect("export should succeed");
    assert!(xml.contains("name=\"base_weight\" type=\"float\" value=\"0.0\""));
    assert!(xml.contains("name=\"base_color\" type=\"color3\" value=\"0.8, 0.8, 0.8\""));
    assert!(!xml.contains("0.8000000"));
    let parsed = parse_openpbr(&xml).expect("parse should succeed");
    assert_eq!(parsed.base_weight.to_bits(), 0.0_f32.to_bits());
    assert_eq!(parsed.specular_weight, 1.0e12);
    assert_eq!(parsed.subsurface_radius, 1.0e-12);
}

#[test]
fn material_selection_and_standalone_shader_support() {
    let standalone = r#"<?xml version="1.0"?>
<materialx version="1.39">
  <open_pbr_surface name="SR_Standalone" type="surfaceshader">
    <input name="base_metalness" type="float" value="0.9" />
  </open_pbr_surface>
</materialx>"#;
    let mat = parse_openpbr_with_options(standalone, &ParseOptions::default())
        .expect("standalone open_pbr_surface should parse");
    assert_eq!(mat.material_name, None);
    assert_eq!(mat.shader_name, "SR_Standalone");
    assert_eq!(mat.display_name(), "SR_Standalone");
    assert_eq!(mat.params.base_metalness, 0.9);

    // Multi-material document with material declared BEFORE shader.
    let multi = r#"<?xml version="1.0"?>
<materialx version="1.39">
  <surfacematerial name="M_Copper" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="SR_Copper" />
  </surfacematerial>
  <open_pbr_surface name="SR_Copper" type="surfaceshader">
    <input name="base_metalness" type="float" value="1.0" />
    <input name="base_color" type="color3" value="0.95, 0.64, 0.54" />
  </open_pbr_surface>
  <open_pbr_surface name="SR_Glass" type="surfaceshader">
    <input name="transmission_weight" type="float" value="1.0" />
    <input name="specular_roughness" type="float" value="0.0" />
  </open_pbr_surface>
  <surfacematerial name="M_Glass" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="SR_Glass" />
  </surfacematerial>
</materialx>"#;

    let doc =
        parse_document(multi, &ParseOptions::default()).expect("parse_document should succeed");
    assert_eq!(doc.materials.len(), 2);
    assert_eq!(doc.material_names(), vec!["M_Copper", "M_Glass"]);

    // Default Single selection rejects ambiguous multi-material document.
    assert_eq!(
        parse_openpbr(multi),
        Err(MtlxError::AmbiguousMaterial {
            available: vec!["M_Copper".into(), "M_Glass".into()],
        })
    );

    // First selection picks M_Copper.
    let first = parse_openpbr_with_options(
        multi,
        &ParseOptions {
            selection: MaterialSelection::First,
            ..ParseOptions::default()
        },
    )
    .expect("First selection should succeed");
    assert_eq!(first.material_name.as_deref(), Some("M_Copper"));
    assert_eq!(first.params.base_metalness, 1.0);

    // Named selection matches material name or shader name.
    let by_mat = parse_openpbr_with_options(
        multi,
        &ParseOptions {
            selection: MaterialSelection::Named("M_Glass".into()),
            ..ParseOptions::default()
        },
    )
    .expect("select by material name");
    assert_eq!(by_mat.params.transmission_weight, 1.0);

    let by_shader = parse_openpbr_with_options(
        multi,
        &ParseOptions {
            selection: MaterialSelection::Named("SR_Copper".into()),
            ..ParseOptions::default()
        },
    )
    .expect("select by shader name");
    assert_eq!(by_shader.material_name.as_deref(), Some("M_Copper"));

    // Unknown name returns MaterialNotFound.
    assert_eq!(
        parse_openpbr_with_options(
            multi,
            &ParseOptions {
                selection: MaterialSelection::Named("M_Missing".into()),
                ..ParseOptions::default()
            },
        ),
        Err(MtlxError::MaterialNotFound {
            requested: "M_Missing".into(),
            available: vec!["M_Copper".into(), "M_Glass".into()],
        })
    );
}

#[test]
fn distance_and_luminance_unit_conversions() {
    let xml = r#"<?xml version="1.0"?>
<materialx version="1.39" colorspace="lin_rec709">
  <open_pbr_surface name="SR_Units" type="surfaceshader">
    <input name="thin_film_thickness" type="float" value="500.0" unittype="distance" unit="nm" />
    <input name="subsurface_radius" type="float" value="2.5" unittype="distance" unit="centimeter" />
    <input name="transmission_depth" type="float" value="250.0" unittype="distance" unit="mm" />
    <input name="emission_luminance" type="float" value="683.0" unittype="luminance" unit="nit" />
  </open_pbr_surface>
</materialx>"#;

    // Default 1 scene unit = 1 meter.
    let meter_scene = parse_openpbr(xml).expect("meter scene units");
    assert!((meter_scene.thin_film_thickness - 0.5).abs() < 1e-6);
    assert!((meter_scene.subsurface_radius - 0.025).abs() < 1e-6);
    assert!((meter_scene.transmission_depth - 0.25).abs() < 1e-6);
    assert_eq!(meter_scene.emission_luminance, 683.0);

    // 1 scene unit = 1 centimeter (0.01 m). Thin-film thickness stays in micrometers!
    let cm_scene = parse_openpbr_with_options(
        xml,
        &ParseOptions {
            meters_per_scene_unit: 0.01,
            ..ParseOptions::default()
        },
    )
    .expect("cm scene units");
    assert!((cm_scene.params.thin_film_thickness - 0.5).abs() < 1e-6);
    assert_eq!(cm_scene.params.subsurface_radius, 2.5);
    assert!((cm_scene.params.transmission_depth - 25.0).abs() < 1e-5);

    // Export in cm scene units and verify exact round-trip and meter-scene interpretation.
    let exported_cm = export_openpbr_with_options(
        &cm_scene.params,
        &ExportOptions {
            meters_per_scene_unit: 0.01,
            ..ExportOptions::default()
        },
    )
    .expect("export cm scene");
    assert!(exported_cm.contains("unit=\"centimeter\""));
    let reimported_cm = parse_openpbr_with_options(
        &exported_cm,
        &ParseOptions {
            meters_per_scene_unit: 0.01,
            ..ParseOptions::default()
        },
    )
    .expect("reimport cm scene");
    assert_eq!(reimported_cm.params, cm_scene.params);

    let reimported_m = parse_openpbr(&exported_cm).expect("reimport cm XML into meter scene");
    assert!((reimported_m.subsurface_radius - 0.025).abs() < 1e-6);

    // Verify all distance units for thin_film_thickness (mm, cm, m, micrometer) and stilb luminance.
    for (unit, value, expected_um) in [
        ("micrometer", "0.5", 0.5_f32),
        ("nanometer", "500", 0.5_f32),
        ("mm", "0.0005", 0.5_f32),
        ("cm", "0.00005", 0.5_f32),
        ("m", "0.0000005", 0.5_f32),
    ] {
        let doc = format!(
            r#"<materialx version="1.39"><open_pbr_surface name="S" type="surfaceshader"><input name="thin_film_thickness" type="float" value="{value}" unittype="distance" unit="{unit}" /></open_pbr_surface></materialx>"#
        );
        let parsed = parse_openpbr(&doc).expect(unit);
        assert!(
            (parsed.thin_film_thickness - expected_um).abs() < 1e-6,
            "unit {unit}: got {}",
            parsed.thin_film_thickness
        );
    }

    let stilb_doc = r#"<materialx version="1.39"><open_pbr_surface name="S" type="surfaceshader"><input name="emission_luminance" type="float" value="0.5" unittype="luminance" unit="stilb" /></open_pbr_surface></materialx>"#;
    let stilb = parse_openpbr(stilb_doc).expect("stilb luminance");
    assert_eq!(stilb.emission_luminance, 5000.0);

    // Incompatible unit or unittype is rejected.
    let bad_unit = r#"<materialx version="1.39"><open_pbr_surface name="S" type="surfaceshader"><input name="base_weight" type="float" value="1.0" unit="meter" /></open_pbr_surface></materialx>"#;
    assert!(matches!(
        parse_openpbr(bad_unit),
        Err(MtlxError::UnsupportedUnit { .. })
    ));
}

#[test]
fn colorspace_conversions_and_data_color_preservation() {
    // sRGB document with explicit colorspace="none" override and subsurface_radius_scale data color.
    let srgb_doc = r#"<?xml version="1.0"?>
<materialx version="1.39" colorspace="srgb_texture">
  <open_pbr_surface name="SR_Color" type="surfaceshader">
    <input name="base_color" type="color3" value="0.02, 0.5, 1.0" />
    <input name="specular_color" type="color3" value="0.5, 0.5, 0.5" colorspace="none" />
    <input name="coat_color" type="color3" value="0.5, 0.25, 0.75" colorspace="lin_rec709" />
    <input name="subsurface_radius_scale" type="color3" value="1.0, 0.5, 0.25" />
  </open_pbr_surface>
</materialx>"#;

    let mat = parse_openpbr_with_options(srgb_doc, &ParseOptions::default())
        .expect("sRGB document should parse");
    assert!(mat.warnings.is_empty());

    // IEC 61966-2-1 EOTF: 0.02 / 12.92 and ((0.5 + 0.055)/1.055)^2.4 and 1.0
    let expected_r = (0.02_f64 / 12.92) as f32;
    let expected_g = ((0.5_f64 + 0.055) / 1.055).powf(2.4) as f32;
    assert!((mat.params.base_color[0] - expected_r).abs() < 1e-6);
    assert!((mat.params.base_color[1] - expected_g).abs() < 1e-6);
    assert_eq!(mat.params.base_color[2], 1.0);

    // colorspace="none" and lin_rec709 are unchanged.
    assert_eq!(mat.params.specular_color, [0.5, 0.5, 0.5]);
    assert_eq!(mat.params.coat_color, [0.5, 0.25, 0.75]);

    // subsurface_radius_scale is data and MUST NOT be sRGB-decoded!
    assert_eq!(mat.params.subsurface_radius_scale, [1.0, 0.5, 0.25]);

    // ACEScg / lin_ap1 conversions: neutral grays remain invariant, out-of-gamut warns and clamps.
    let acescg_doc = r#"<?xml version="1.0"?>
<materialx version="1.39" colorspace="acescg">
  <open_pbr_surface name="SR_Aces" type="surfaceshader">
    <input name="base_color" type="color3" value="0.5, 0.5, 0.5" />
    <input name="fuzz_color" type="color3" value="0.6, 0.4, 0.3" colorspace="lin_ap1" />
    <input name="coat_color" type="color3" value="0.0, 0.8, 0.0" />
    <input name="subsurface_radius_scale" type="color3" value="0.8, 0.4, 0.2" colorspace="acescg" />
  </open_pbr_surface>
</materialx>"#;

    let aces = parse_openpbr_with_options(acescg_doc, &ParseOptions::default())
        .expect("ACEScg document should parse");
    for c in aces.params.base_color {
        assert!((c - 0.5).abs() < 1e-6, "neutral gray drifted: {c}");
    }
    let expected_fuzz = to_lin_rec709([0.6, 0.4, 0.3], ColorSpace::AcesCg);
    assert_eq!(aces.params.fuzz_color, expected_fuzz);
    // Out-of-gamut pure ACEScg green has negative R/B in Rec.709 -> clamped to 0 with warning.
    assert_eq!(aces.params.coat_color[0], 0.0);
    assert_eq!(aces.params.coat_color[2], 0.0);
    assert!(aces.params.coat_color[1] > 0.9);
    assert!(
        aces.warnings
            .iter()
            .any(|w| w.kind == MtlxWarningKind::GamutClamped)
    );
    // Non-color data input ignores explicit colorspace with warning and stays untransformed.
    assert_eq!(aces.params.subsurface_radius_scale, [0.8, 0.4, 0.2]);
    assert!(
        aces.warnings
            .iter()
            .any(|w| w.kind == MtlxWarningKind::IgnoredColorspace)
    );

    // Unsupported colorspace returns UnsupportedColorspace.
    let bad_cs = r#"<materialx version="1.39" colorspace="rec2020"><open_pbr_surface name="S" type="surfaceshader"/></materialx>"#;
    assert!(matches!(
        parse_openpbr(bad_cs),
        Err(MtlxError::UnsupportedColorspace { .. })
    ));

    // Shader-level colorspace overrides document-level colorspace.
    let shader_cs = r#"<materialx version="1.39" colorspace="lin_rec709">
  <open_pbr_surface name="S" type="surfaceshader" colorspace="srgb_texture">
    <input name="base_color" type="color3" value="0.5, 0.5, 0.5" />
  </open_pbr_surface>
</materialx>"#;
    let shader_mat = parse_openpbr(shader_cs).expect("shader-level colorspace");
    assert!((shader_mat.base_color[0] - expected_g).abs() < 1e-6);
}

#[test]
fn security_limits_reject_dtd_xinclude_and_oversized_documents() {
    // 1. Oversized document (> 16 MiB) rejected before parsing.
    let oversized = " ".repeat(MAX_DOCUMENT_BYTES + 1);
    assert_eq!(
        parse_openpbr(&oversized),
        Err(MtlxError::DocumentTooLarge {
            size: MAX_DOCUMENT_BYTES + 1,
            limit: MAX_DOCUMENT_BYTES,
        })
    );

    // 2. DTD / XXE rejected.
    let xxe = r#"<?xml version="1.0"?>
<!DOCTYPE materialx [
  <!ENTITY secret SYSTEM "file:///etc/passwd">
]>
<materialx version="1.39">
  <open_pbr_surface name="S" type="surfaceshader" />
</materialx>"#;
    assert!(matches!(
        parse_openpbr(xxe),
        Err(MtlxError::DtdNotAllowed { .. })
    ));

    // 3. XInclude (prefixed and default namespace URI) rejected with line/column.
    let xi_prefixed = "<materialx version=\"1.39\" xmlns:xi=\"http://www.w3.org/2001/XInclude\">\n  <xi:include href=\"other.mtlx\" />\n</materialx>";
    let err = parse_openpbr(xi_prefixed).expect_err("xi:include must fail");
    assert_eq!(
        err,
        MtlxError::XIncludeNotAllowed {
            position: SourcePos { line: 2, column: 3 }
        }
    );

    let xi_default = "<materialx version=\"1.39\">\n  <include xmlns=\"http://www.w3.org/2001/XInclude\" href=\"other.mtlx\" />\n</materialx>";
    assert!(matches!(
        parse_openpbr(xi_default),
        Err(MtlxError::XIncludeNotAllowed {
            position: SourcePos { line: 2, column: 3 }
        })
    ));
}

#[test]
fn malformed_xml_duplicates_unresolved_refs_and_line_column_accuracy() {
    // Malformed XML.
    let broken = "<materialx version=\"1.39\">\n  <open_pbr_surface name=\"S\" type=\"surfaceshader\">\n</materialx>";
    let err = parse_openpbr(broken).expect_err("malformed XML must fail");
    assert!(matches!(
        err,
        MtlxError::XmlSyntax {
            position: Some(_),
            ..
        }
    ));

    // Duplicate top-level node names.
    let dup_nodes = "<materialx version=\"1.39\">\n  <open_pbr_surface name=\"Dup\" type=\"surfaceshader\" />\n  <open_pbr_surface name=\"Dup\" type=\"surfaceshader\" />\n</materialx>";
    assert_eq!(
        parse_openpbr(dup_nodes),
        Err(MtlxError::DuplicateName {
            scope: "document".into(),
            name: "Dup".into(),
            position: SourcePos { line: 3, column: 3 },
            first_position: SourcePos { line: 2, column: 3 },
        })
    );

    // Duplicate inputs on the same shader.
    let dup_inputs = "<materialx version=\"1.39\">\n  <open_pbr_surface name=\"S\" type=\"surfaceshader\">\n    <input name=\"base_weight\" type=\"float\" value=\"0.5\" />\n    <input name=\"base_weight\" type=\"float\" value=\"0.8\" />\n  </open_pbr_surface>\n</materialx>";
    assert_eq!(
        parse_openpbr(dup_inputs),
        Err(MtlxError::DuplicateName {
            scope: "open_pbr_surface 'S'".into(),
            name: "base_weight".into(),
            position: SourcePos { line: 4, column: 5 },
            first_position: SourcePos { line: 3, column: 5 },
        })
    );

    // Unresolved material -> shader reference.
    let unresolved_mat = "<materialx version=\"1.39\">\n  <surfacematerial name=\"M\" type=\"material\">\n    <input name=\"surfaceshader\" type=\"surfaceshader\" nodename=\"MissingShader\" />\n  </surfacematerial>\n</materialx>";
    assert_eq!(
        parse_openpbr(unresolved_mat),
        Err(MtlxError::UnresolvedReference {
            target: "MissingShader".into(),
            position: SourcePos { line: 3, column: 5 },
        })
    );

    // Unresolved nodename/output on shader input.
    let unresolved_input = "<materialx version=\"1.39\">\n  <open_pbr_surface name=\"S\" type=\"surfaceshader\">\n    <input name=\"base_color\" type=\"color3\" nodename=\"NoSuchNode\" />\n  </open_pbr_surface>\n</materialx>";
    assert_eq!(
        parse_openpbr(unresolved_input),
        Err(MtlxError::UnresolvedReference {
            target: "NoSuchNode".into(),
            position: SourcePos { line: 3, column: 5 },
        })
    );
}

#[test]
fn rejects_non_finite_subnormal_and_invalid_domain_values() {
    for bad_float in [
        "NaN", "nan", "inf", "-inf", "Infinity", "1e39", "1e-40", "1.4e-45", "-1e-42",
    ] {
        let doc = format!(
            r#"<materialx version="1.39"><open_pbr_surface name="S" type="surfaceshader"><input name="specular_roughness" type="float" value="{bad_float}" /></open_pbr_surface></materialx>"#
        );
        assert!(
            matches!(parse_openpbr(&doc), Err(MtlxError::InvalidValue { .. })),
            "expected InvalidValue for '{bad_float}'"
        );
    }

    // Wrong color3 arity & invalid boolean.
    let bad_arity = r#"<materialx version="1.39"><open_pbr_surface name="S" type="surfaceshader"><input name="base_color" type="color3" value="0.5, 0.5" /></open_pbr_surface></materialx>"#;
    assert!(matches!(
        parse_openpbr(bad_arity),
        Err(MtlxError::InvalidValue { .. })
    ));

    let bad_bool = r#"<materialx version="1.39"><open_pbr_surface name="S" type="surfaceshader"><input name="geometry_thin_walled" type="boolean" value="1" /></open_pbr_surface></materialx>"#;
    assert!(matches!(
        parse_openpbr(bad_bool),
        Err(MtlxError::InvalidValue { .. })
    ));

    // Out-of-domain values.
    for (name, ty, value) in [
        ("base_weight", "float", "1.5"),
        ("base_metalness", "float", "-0.1"),
        ("specular_ior", "float", "0.0"),
        ("transmission_scatter_anisotropy", "float", "-1.2"),
        ("emission_luminance", "float", "-5.0"),
        ("base_color", "color3", "-0.1, 0.5, 0.5"),
        ("base_color", "color3", "1.2, 0.5, 0.5"),
    ] {
        let doc = format!(
            r#"<materialx version="1.39"><open_pbr_surface name="S" type="surfaceshader"><input name="{name}" type="{ty}" value="{value}" /></open_pbr_surface></materialx>"#
        );
        assert!(
            matches!(parse_openpbr(&doc), Err(MtlxError::OutOfRange { .. })),
            "expected OutOfRange for {name}={value}"
        );
    }

    // Type mismatch.
    let bad_type = r#"<materialx version="1.39"><open_pbr_surface name="S" type="surfaceshader"><input name="base_weight" type="color3" value="1, 1, 1" /></open_pbr_surface></materialx>"#;
    assert!(matches!(
        parse_openpbr(bad_type),
        Err(MtlxError::TypeMismatch {
            expected: "float",
            ..
        })
    ));

    // Export rejects invalid and subnormal OpenPbrParams.
    let subnormal_params = OpenPbrParams {
        specular_roughness: f32::from_bits(1),
        ..OpenPbrParams::default()
    };
    assert!(matches!(
        export_openpbr(&subnormal_params),
        Err(MtlxError::InvalidOptions { .. })
    ));
}

#[test]
fn unsupported_features_report_clear_diagnostics() {
    let cases = [
        (
            "nodegraph",
            r#"<materialx version="1.39"><nodegraph name="NG"><image name="img" type="color3" /></nodegraph></materialx>"#,
        ),
        (
            "image",
            r#"<materialx version="1.39"><image name="img" type="color3" /></materialx>"#,
        ),
        (
            "tiledimage",
            r#"<materialx version="1.39"><tiledimage name="img" type="color3" /></materialx>"#,
        ),
        (
            "normalmap",
            r#"<materialx version="1.39"><normalmap name="nm" type="vector3" /></materialx>"#,
        ),
        (
            "interfacename",
            r#"<materialx version="1.39"><open_pbr_surface name="S" type="surfaceshader"><input name="base_color" type="color3" interfacename="albedo" /></open_pbr_surface></materialx>"#,
        ),
        (
            "nodename",
            r#"<materialx version="1.39"><open_pbr_surface name="S1" type="surfaceshader" /><open_pbr_surface name="S2" type="surfaceshader"><input name="base_color" type="color3" nodename="S1" /></open_pbr_surface></materialx>"#,
        ),
        (
            "standard_surface",
            r#"<materialx version="1.39"><standard_surface name="SS" type="surfaceshader" /></materialx>"#,
        ),
    ];
    for (expected_feature, xml) in cases {
        let err = parse_openpbr(xml).expect_err(expected_feature);
        assert!(
            matches!(err, MtlxError::UnsupportedFeature { ref feature, .. } if feature == expected_feature),
            "expected UnsupportedFeature({expected_feature}), got {err:?}"
        );
    }
}

#[test]
fn collects_warnings_for_ignored_inputs_and_attributes() {
    let xml = r#"<materialx version="1.39" xpos="10">
  <open_pbr_surface name="S" type="surfaceshader" doc="note">
    <input name="geometry_normal" type="vector3" value="0.0, 0.0, 1.0" />
    <input name="custom_hint" type="float" value="42.0" />
  </open_pbr_surface>
</materialx>"#;
    let mat = parse_openpbr_with_options(xml, &ParseOptions::default())
        .expect("non-fatal attributes/inputs should warn rather than fail");
    assert_eq!(mat.params, OpenPbrParams::default());
    assert!(
        mat.warnings
            .iter()
            .filter(|w| w.kind == MtlxWarningKind::IgnoredAttribute)
            .count()
            >= 2
    );
    assert_eq!(
        mat.warnings
            .iter()
            .filter(|w| w.kind == MtlxWarningKind::IgnoredInput)
            .count(),
        2
    );
}

#[test]
fn validates_versions_empty_documents_options_and_hdr_aces_emission() {
    // Unsupported versions & missing version.
    assert!(matches!(
        parse_openpbr(
            r#"<materialx version="1.38"><open_pbr_surface name="S" type="surfaceshader"/></materialx>"#
        ),
        Err(MtlxError::UnsupportedVersion { .. })
    ));
    assert!(matches!(
        parse_openpbr(
            r#"<materialx><open_pbr_surface name="S" type="surfaceshader"/></materialx>"#
        ),
        Err(MtlxError::MissingAttribute { .. })
    ));
    // Patch version 1.39.4 is accepted.
    assert!(
        parse_openpbr(r#"<materialx version="1.39.4"><open_pbr_surface name="S" type="surfaceshader"/></materialx>"#)
            .is_ok()
    );

    // Empty document & wrong root element.
    assert_eq!(
        parse_openpbr(r#"<materialx version="1.39" />"#),
        Err(MtlxError::NoMaterialFound)
    );
    assert!(matches!(
        parse_openpbr(r#"<other version="1.39" />"#),
        Err(MtlxError::InvalidStructure { .. })
    ));

    // Invalid parser/exporter options.
    assert!(matches!(
        parse_openpbr_with_options(
            r#"<materialx version="1.39"><open_pbr_surface name="S" type="surfaceshader"/></materialx>"#,
            &ParseOptions {
                meters_per_scene_unit: 0.0,
                ..ParseOptions::default()
            }
        ),
        Err(MtlxError::InvalidOptions { .. })
    ));
    assert!(matches!(
        export_openpbr_with_options(
            &OpenPbrParams::default(),
            &ExportOptions {
                material_name: "Same".into(),
                shader_name: "Same".into(),
                ..ExportOptions::default()
            }
        ),
        Err(MtlxError::InvalidOptions { .. })
    ));

    // Arbitrary meters_per_scene_unit (0.25 m/unit) exports as meters and reimports cleanly.
    let params = OpenPbrParams {
        subsurface_radius: 2.0,
        transmission_depth: 4.0,
        ..OpenPbrParams::default()
    };
    let xml = export_openpbr_with_options(
        &params,
        &ExportOptions {
            meters_per_scene_unit: 0.25,
            ..ExportOptions::default()
        },
    )
    .expect("arbitrary scale export");
    assert!(xml.contains("name=\"subsurface_radius\" type=\"float\" value=\"0.5\" unittype=\"distance\" unit=\"meter\""));
    let round_trip = parse_openpbr_with_options(
        &xml,
        &ParseOptions {
            meters_per_scene_unit: 0.25,
            ..ParseOptions::default()
        },
    )
    .expect("arbitrary scale import");
    assert_eq!(round_trip.params.subsurface_radius, 2.0);
    assert_eq!(round_trip.params.transmission_depth, 4.0);

    // HDR ACEScg emission keeps channels > 1.0 while clamping negative out-of-gamut channels.
    let hdr_aces = r#"<materialx version="1.39" colorspace="acescg">
  <open_pbr_surface name="S" type="surfaceshader">
    <input name="emission_luminance" type="float" value="100.0" unittype="luminance" unit="nit" />
    <input name="emission_color" type="color3" value="0.0, 4.0, 0.0" />
  </open_pbr_surface>
</materialx>"#;
    let hdr = parse_openpbr_with_options(hdr_aces, &ParseOptions::default()).expect("HDR ACES");
    assert_eq!(hdr.params.emission_color[0], 0.0);
    assert!(hdr.params.emission_color[1] > 4.5);
    assert_eq!(hdr.params.emission_color[2], 0.0);
    assert!(
        hdr.warnings
            .iter()
            .any(|w| w.kind == MtlxWarningKind::GamutClamped)
    );
}
