//! Pure-Rust MaterialX 1.39 reader backed by `roxmltree`.

use std::collections::HashMap;

use physalis_bsdf::OpenPbrParams;
use roxmltree::{Document, Node, ParsingOptions};

use crate::{
    MAX_DOCUMENT_BYTES, MtlxDocument, MtlxMaterial, ParseOptions,
    color::{ColorSpace, clamp_nonnegative, clamp_reflectance, to_lin_rec709},
    error::{MtlxError, MtlxWarning, MtlxWarningKind, SourcePos},
    schema::{ColorMode, GEOMETRY_VECTOR_INPUTS, ParamKind, find_param},
    units::{
        DistanceUnit, LuminanceUnit, UnitKind, distance_to_micrometers, distance_to_scene_units,
        is_valid_scene_unit_scale, luminance_to_nits,
    },
};

const XINCLUDE_NAMESPACE: &str = "http://www.w3.org/2001/XInclude";

const UNSUPPORTED_TOP_LEVEL_NODES: &[(&str, &str)] = &[
    (
        "nodegraph",
        "shader node graphs and texture networks are not supported in the uniform OpenPBR subset",
    ),
    (
        "image",
        "2D image/texture nodes are not supported in the uniform OpenPBR subset",
    ),
    (
        "tiledimage",
        "2D tiledimage/texture nodes are not supported in the uniform OpenPBR subset",
    ),
    (
        "normalmap",
        "normalmap nodes are not supported in the uniform OpenPBR subset",
    ),
    (
        "displacement",
        "displacement shaders are not supported in the uniform OpenPBR subset",
    ),
    (
        "volumematerial",
        "volume materials are not supported in the uniform OpenPBR subset",
    ),
    (
        "nodedef",
        "custom nodedef declarations are not supported in the uniform OpenPBR subset",
    ),
    (
        "implementation",
        "shader implementations are not supported in the uniform OpenPBR subset",
    ),
];

/// Parses a MaterialX 1.39 document into a validated [`MtlxDocument`].
pub(crate) fn parse_document(
    source: &str,
    options: &ParseOptions,
) -> Result<MtlxDocument, MtlxError> {
    if !is_valid_scene_unit_scale(options.meters_per_scene_unit) {
        return Err(MtlxError::InvalidOptions {
            message: "meters_per_scene_unit must be a finite, positive, non-subnormal number"
                .into(),
        });
    }
    if source.len() > MAX_DOCUMENT_BYTES {
        return Err(MtlxError::DocumentTooLarge {
            size: source.len(),
            limit: MAX_DOCUMENT_BYTES,
        });
    }

    let xml_options = ParsingOptions {
        allow_dtd: false,
        ..ParsingOptions::default()
    };
    let doc = Document::parse_with_options(source, xml_options).map_err(|err| match err {
        roxmltree::Error::DtdDetected => MtlxError::DtdNotAllowed {
            position: Some(err.pos().into()),
        },
        other => MtlxError::XmlSyntax {
            message: other.to_string(),
            position: Some(other.pos().into()),
        },
    })?;

    // Security scan: forbid XInclude anywhere in the XML tree.
    for node in doc.descendants() {
        if node.is_element() {
            let tag = node.tag_name();
            if tag.namespace() == Some(XINCLUDE_NAMESPACE)
                || (tag.name() == "include"
                    && tag
                        .namespace()
                        .and_then(|ns| node.lookup_prefix(ns))
                        .is_some_and(|prefix| prefix == "xi"))
            {
                return Err(MtlxError::XIncludeNotAllowed {
                    position: pos_of(&doc, node),
                });
            }
        }
    }

    let root = doc.root_element();
    let root_pos = pos_of(&doc, root);
    if root.tag_name().name() != "materialx" {
        return Err(MtlxError::InvalidStructure {
            message: format!(
                "expected root element '<materialx>', found '<{}>'",
                root.tag_name().name()
            ),
            position: Some(root_pos),
        });
    }
    if let Some(ns) = root.tag_name().namespace() {
        return Err(MtlxError::InvalidStructure {
            message: format!("unexpected XML namespace '{ns}' on '<materialx>'"),
            position: Some(root_pos),
        });
    }

    let version = require_attr(&doc, root, "version")?;
    if !is_supported_version(version) {
        return Err(MtlxError::UnsupportedVersion {
            version: version.to_owned(),
            position: root_pos,
        });
    }

    let mut doc_warnings = Vec::new();
    let mut doc_colorspace = options.default_colorspace;
    for attr in root.attributes() {
        match attr.name() {
            "version" => {}
            "colorspace" => {
                doc_colorspace = parse_colorspace(attr.value(), root_pos)?;
            }
            "file" => {
                return Err(MtlxError::UnsupportedFeature {
                    feature: "file".into(),
                    detail: "external MaterialX file references are not supported".into(),
                    position: root_pos,
                });
            }
            other => {
                doc_warnings.push(MtlxWarning::new(
                    MtlxWarningKind::IgnoredAttribute,
                    format!("ignoring unrecognized attribute '{other}' on '<materialx>'"),
                    Some(root_pos),
                ));
            }
        }
    }

    // Pass 1: validate top-level elements, check duplicate names, and collect shaders & materials.
    let mut top_level_names: HashMap<&str, (&str, SourcePos)> = HashMap::new();
    let mut surface_nodes: Vec<Node<'_, '_>> = Vec::new();
    let mut material_nodes: Vec<Node<'_, '_>> = Vec::new();

    for child in root.children().filter(Node::is_element) {
        let tag = child.tag_name().name();
        let child_pos = pos_of(&doc, child);

        if let Some(&(_, detail)) = UNSUPPORTED_TOP_LEVEL_NODES
            .iter()
            .find(|&&(name, _)| name == tag)
        {
            return Err(MtlxError::UnsupportedFeature {
                feature: tag.to_owned(),
                detail: detail.to_owned(),
                position: child_pos,
            });
        }

        match tag {
            "open_pbr_surface" => {
                let name = require_nonempty_attr(&doc, child, "name")?;
                let ty = require_attr(&doc, child, "type")?;
                if ty != "surfaceshader" {
                    return Err(MtlxError::TypeMismatch {
                        input: name.to_owned(),
                        expected: "surfaceshader",
                        found: ty.to_owned(),
                        position: child_pos,
                    });
                }
                register_unique_name(&mut top_level_names, "document", name, tag, child_pos)?;
                surface_nodes.push(child);
            }
            "surfacematerial" => {
                let name = require_nonempty_attr(&doc, child, "name")?;
                let ty = require_attr(&doc, child, "type")?;
                if ty != "material" {
                    return Err(MtlxError::TypeMismatch {
                        input: name.to_owned(),
                        expected: "material",
                        found: ty.to_owned(),
                        position: child_pos,
                    });
                }
                register_unique_name(&mut top_level_names, "document", name, tag, child_pos)?;
                material_nodes.push(child);
            }
            other => {
                return Err(MtlxError::UnsupportedFeature {
                    feature: other.to_owned(),
                    detail: format!(
                        "element '<{other}>' is not supported in the uniform open_pbr_surface subset"
                    ),
                    position: child_pos,
                });
            }
        }
    }

    // Parse every `<open_pbr_surface>` node in document order.
    let mut parsed_shaders: HashMap<&str, (OpenPbrParams, Vec<MtlxWarning>)> = HashMap::new();
    let mut shader_order: Vec<&str> = Vec::with_capacity(surface_nodes.len());

    for shader_node in surface_nodes {
        let shader_name = require_nonempty_attr(&doc, shader_node, "name")?;
        let (params, warnings) = parse_open_pbr_surface(
            &doc,
            shader_node,
            shader_name,
            doc_colorspace,
            options,
            &top_level_names,
        )?;
        parsed_shaders.insert(shader_name, (params, warnings));
        shader_order.push(shader_name);
    }

    // Pass 2: resolve `<surfacematerial>` nodes (or expose standalone `<open_pbr_surface>` nodes).
    let mut materials = Vec::new();
    if !material_nodes.is_empty() {
        for mat_node in material_nodes {
            let mat_name = require_nonempty_attr(&doc, mat_node, "name")?;
            let (shader_name, mut mat_warnings) =
                resolve_surfacematerial(&doc, mat_node, mat_name, &top_level_names)?;
            let (params, shader_warnings) =
                parsed_shaders
                    .get(shader_name)
                    .ok_or_else(|| MtlxError::UnresolvedReference {
                        target: shader_name.to_owned(),
                        position: pos_of(&doc, mat_node),
                    })?;
            mat_warnings.extend(shader_warnings.iter().cloned());
            materials.push(MtlxMaterial {
                material_name: Some(mat_name.to_owned()),
                shader_name: shader_name.to_owned(),
                params: params.clone(),
                warnings: mat_warnings,
            });
        }
    } else {
        for shader_name in shader_order {
            if let Some((params, warnings)) = parsed_shaders.remove(shader_name) {
                materials.push(MtlxMaterial {
                    material_name: None,
                    shader_name: shader_name.to_owned(),
                    params,
                    warnings,
                });
            }
        }
    }

    if materials.is_empty() {
        return Err(MtlxError::NoMaterialFound);
    }

    Ok(MtlxDocument {
        version: version.to_owned(),
        colorspace: doc_colorspace,
        materials,
        warnings: doc_warnings,
    })
}

fn parse_open_pbr_surface<'a>(
    doc: &Document<'a>,
    node: Node<'a, '_>,
    shader_name: &str,
    doc_colorspace: ColorSpace,
    options: &ParseOptions,
    top_level_names: &HashMap<&str, (&str, SourcePos)>,
) -> Result<(OpenPbrParams, Vec<MtlxWarning>), MtlxError> {
    let node_pos = pos_of(doc, node);
    let mut warnings = Vec::new();
    let mut shader_colorspace = doc_colorspace;

    for attr in node.attributes() {
        match attr.name() {
            "name" | "type" | "nodedef" => {}
            "colorspace" => {
                shader_colorspace = parse_colorspace(attr.value(), node_pos)?;
            }
            other => {
                warnings.push(MtlxWarning::new(
                    MtlxWarningKind::IgnoredAttribute,
                    format!(
                        "ignoring unrecognized attribute '{other}' on open_pbr_surface '{shader_name}'"
                    ),
                    Some(node_pos),
                ));
            }
        }
    }

    let mut params = OpenPbrParams::default();
    let mut seen_inputs: HashMap<&str, SourcePos> = HashMap::new();

    for child in node.children().filter(Node::is_element) {
        let child_pos = pos_of(doc, child);
        let child_tag = child.tag_name().name();
        if child_tag != "input" {
            return Err(MtlxError::UnsupportedFeature {
                feature: child_tag.to_owned(),
                detail: format!(
                    "unexpected child element '<{child_tag}>' inside open_pbr_surface '{shader_name}'"
                ),
                position: child_pos,
            });
        }

        let input_name = require_nonempty_attr(doc, child, "name")?;
        if let Some(&first_position) = seen_inputs.get(input_name) {
            return Err(MtlxError::DuplicateName {
                scope: format!("open_pbr_surface '{shader_name}'"),
                name: input_name.to_owned(),
                position: child_pos,
                first_position,
            });
        }
        seen_inputs.insert(input_name, child_pos);

        let input_type = require_attr(doc, child, "type")?;

        // Check for nodegraph / texture / interface connections before reading uniform values.
        check_input_connections(doc, child, input_name, top_level_names)?;

        if child.has_attribute("file") {
            return Err(MtlxError::UnsupportedFeature {
                feature: "file".into(),
                detail: format!("external file reference on input '{input_name}' is not supported"),
                position: child_pos,
            });
        }

        let mut input_colorspace_attr: Option<&str> = None;
        let mut unit_attr: Option<&str> = None;
        let mut unittype_attr: Option<&str> = None;
        let mut value_attr: Option<&str> = None;

        for attr in child.attributes() {
            match attr.name() {
                "name" | "type" => {}
                "value" => value_attr = Some(attr.value()),
                "colorspace" => input_colorspace_attr = Some(attr.value()),
                "unit" => unit_attr = Some(attr.value()),
                "unittype" => unittype_attr = Some(attr.value()),
                other => {
                    warnings.push(MtlxWarning::new(
                        MtlxWarningKind::IgnoredAttribute,
                        format!(
                            "ignoring unrecognized attribute '{other}' on input '{input_name}'"
                        ),
                        Some(child_pos),
                    ));
                }
            }
        }

        let raw_value = value_attr.ok_or_else(|| MtlxError::MissingAttribute {
            element: "input".into(),
            attribute: "value".into(),
            position: child_pos,
        })?;

        if let Some(spec) = find_param(input_name) {
            let expected_type = spec.mtlx_type();
            if input_type != expected_type {
                return Err(MtlxError::TypeMismatch {
                    input: input_name.to_owned(),
                    expected: expected_type,
                    found: input_type.to_owned(),
                    position: child_pos,
                });
            }

            if input_colorspace_attr.is_some() && !matches!(spec.kind, ParamKind::Color3 { .. }) {
                return Err(MtlxError::InvalidValue {
                    field: input_name.to_owned(),
                    value: input_colorspace_attr.unwrap_or_default().to_owned(),
                    reason: "colorspace attribute is only valid on color3 inputs".into(),
                    position: child_pos,
                });
            }

            validate_unit_attrs(
                input_name,
                spec.unit_kind(),
                unit_attr,
                unittype_attr,
                child_pos,
            )?;

            match spec.kind {
                ParamKind::Float {
                    range, unit, set, ..
                } => {
                    let parsed = parse_mtlx_f32(raw_value, input_name, child_pos)?;
                    let converted = convert_float_unit(
                        parsed,
                        input_name,
                        unit,
                        unit_attr,
                        options.meters_per_scene_unit,
                        child_pos,
                    )?;
                    if !range.contains(converted) {
                        return Err(MtlxError::OutOfRange {
                            field: input_name.to_owned(),
                            reason: range.description().to_owned(),
                            position: Some(child_pos),
                        });
                    }
                    set(&mut params, converted);
                }
                ParamKind::Color3 { mode, set, .. } => {
                    let raw_rgb = parse_mtlx_color3(raw_value, input_name, child_pos)?;
                    let final_rgb = match mode {
                        ColorMode::DataUnit => {
                            if let Some(cs_raw) = input_colorspace_attr {
                                let cs = parse_colorspace(cs_raw, child_pos)?;
                                if cs != ColorSpace::None {
                                    warnings.push(MtlxWarning::new(
                                        MtlxWarningKind::IgnoredColorspace,
                                        format!(
                                            "ignoring colorspace '{cs_raw}' on non-color data input '{input_name}'"
                                        ),
                                        Some(child_pos),
                                    ));
                                }
                            }
                            if raw_rgb.into_iter().any(|c| !(0.0..=1.0).contains(&c)) {
                                return Err(MtlxError::OutOfRange {
                                    field: input_name.to_owned(),
                                    reason: "components must be in [0, 1]".into(),
                                    position: Some(child_pos),
                                });
                            }
                            raw_rgb
                        }
                        ColorMode::Reflectance => {
                            let effective_cs = match input_colorspace_attr {
                                Some(cs_raw) => parse_colorspace(cs_raw, child_pos)?,
                                None => shader_colorspace,
                            };
                            if raw_rgb.into_iter().any(|c| !(0.0..=1.0).contains(&c)) {
                                return Err(MtlxError::OutOfRange {
                                    field: input_name.to_owned(),
                                    reason: "color components must be in [0, 1]".into(),
                                    position: Some(child_pos),
                                });
                            }
                            let converted =
                                convert_color(raw_rgb, effective_cs, input_name, child_pos)?;
                            let (clamped, did_clamp) = clamp_reflectance(converted);
                            if did_clamp {
                                warnings.push(MtlxWarning::new(
                                    MtlxWarningKind::GamutClamped,
                                    format!(
                                        "clamped out-of-gamut {effective_cs} color on '{input_name}' to linear Rec.709 [0, 1]"
                                    ),
                                    Some(child_pos),
                                ));
                            }
                            clamped
                        }
                        ColorMode::Emission => {
                            let effective_cs = match input_colorspace_attr {
                                Some(cs_raw) => parse_colorspace(cs_raw, child_pos)?,
                                None => shader_colorspace,
                            };
                            if raw_rgb.into_iter().any(|c| c < 0.0) {
                                return Err(MtlxError::OutOfRange {
                                    field: input_name.to_owned(),
                                    reason: "emission color components must be non-negative (>= 0)"
                                        .into(),
                                    position: Some(child_pos),
                                });
                            }
                            let converted =
                                convert_color(raw_rgb, effective_cs, input_name, child_pos)?;
                            let (clamped, did_clamp) = clamp_nonnegative(converted);
                            if did_clamp {
                                warnings.push(MtlxWarning::new(
                                    MtlxWarningKind::GamutClamped,
                                    format!(
                                        "clamped negative out-of-gamut {effective_cs} channel on '{input_name}' to 0.0"
                                    ),
                                    Some(child_pos),
                                ));
                            }
                            clamped
                        }
                    };
                    set(&mut params, final_rgb);
                }
                ParamKind::Boolean { set, .. } => {
                    let parsed = parse_mtlx_bool(raw_value, input_name, child_pos)?;
                    set(&mut params, parsed);
                }
            }
        } else if GEOMETRY_VECTOR_INPUTS.contains(&input_name) {
            if input_type != "vector3" {
                return Err(MtlxError::TypeMismatch {
                    input: input_name.to_owned(),
                    expected: "vector3",
                    found: input_type.to_owned(),
                    position: child_pos,
                });
            }
            let _ = parse_mtlx_color3(raw_value, input_name, child_pos)?;
            warnings.push(MtlxWarning::new(
                MtlxWarningKind::IgnoredInput,
                format!(
                    "ignoring uniform geometry vector input '{input_name}'; Physalis derives shading frames from mesh geometry"
                ),
                Some(child_pos),
            ));
        } else {
            warnings.push(MtlxWarning::new(
                MtlxWarningKind::IgnoredInput,
                format!(
                    "ignoring unrecognized input '{input_name}' on open_pbr_surface '{shader_name}'"
                ),
                Some(child_pos),
            ));
        }
    }

    params.validate().map_err(|err| MtlxError::OutOfRange {
        field: shader_name.to_owned(),
        reason: err.to_string(),
        position: Some(node_pos),
    })?;

    Ok((params, warnings))
}

fn resolve_surfacematerial<'a>(
    doc: &Document<'a>,
    node: Node<'a, '_>,
    mat_name: &str,
    top_level_names: &HashMap<&'a str, (&'a str, SourcePos)>,
) -> Result<(&'a str, Vec<MtlxWarning>), MtlxError> {
    let node_pos = pos_of(doc, node);
    let mut warnings = Vec::new();

    for attr in node.attributes() {
        match attr.name() {
            "name" | "type" | "nodedef" => {}
            other => {
                warnings.push(MtlxWarning::new(
                    MtlxWarningKind::IgnoredAttribute,
                    format!(
                        "ignoring unrecognized attribute '{other}' on surfacematerial '{mat_name}'"
                    ),
                    Some(node_pos),
                ));
            }
        }
    }

    let mut seen_inputs: HashMap<&str, SourcePos> = HashMap::new();
    let mut surface_shader: Option<&'a str> = None;

    for child in node.children().filter(Node::is_element) {
        let child_pos = pos_of(doc, child);
        let child_tag = child.tag_name().name();
        if child_tag != "input" {
            return Err(MtlxError::UnsupportedFeature {
                feature: child_tag.to_owned(),
                detail: format!(
                    "unexpected child element '<{child_tag}>' inside surfacematerial '{mat_name}'"
                ),
                position: child_pos,
            });
        }

        let input_name = require_nonempty_attr(doc, child, "name")?;
        if let Some(&first_position) = seen_inputs.get(input_name) {
            return Err(MtlxError::DuplicateName {
                scope: format!("surfacematerial '{mat_name}'"),
                name: input_name.to_owned(),
                position: child_pos,
                first_position,
            });
        }
        seen_inputs.insert(input_name, child_pos);

        let input_type = require_attr(doc, child, "type")?;

        match input_name {
            "surfaceshader" => {
                if input_type != "surfaceshader" {
                    return Err(MtlxError::TypeMismatch {
                        input: "surfaceshader".into(),
                        expected: "surfaceshader",
                        found: input_type.to_owned(),
                        position: child_pos,
                    });
                }
                if let Some(interfacename) = child.attribute("interfacename") {
                    return Err(MtlxError::UnsupportedFeature {
                        feature: "interfacename".into(),
                        detail: format!(
                            "interface connection '{interfacename}' on surfacematerial '{mat_name}' is not supported"
                        ),
                        position: child_pos,
                    });
                }
                if let Some(nodegraph) = child.attribute("nodegraph") {
                    if !top_level_names.contains_key(nodegraph) {
                        return Err(MtlxError::UnresolvedReference {
                            target: nodegraph.to_owned(),
                            position: child_pos,
                        });
                    }
                    return Err(MtlxError::UnsupportedFeature {
                        feature: "nodegraph".into(),
                        detail: format!(
                            "nodegraph binding '{nodegraph}' on surfacematerial '{mat_name}' is not supported"
                        ),
                        position: child_pos,
                    });
                }
                if let Some(output) = child.attribute("output")
                    && output != "out"
                {
                    return Err(MtlxError::UnresolvedReference {
                        target: output.to_owned(),
                        position: child_pos,
                    });
                }
                let target = require_nonempty_attr(doc, child, "nodename")?;
                match top_level_names.get(target) {
                    Some(&("open_pbr_surface", _)) => {
                        surface_shader = Some(target);
                    }
                    Some(&(other_tag, _)) => {
                        return Err(MtlxError::UnsupportedFeature {
                            feature: other_tag.to_owned(),
                            detail: format!(
                                "surfacematerial '{mat_name}' references '<{other_tag}>' node '{target}'; only open_pbr_surface is supported"
                            ),
                            position: child_pos,
                        });
                    }
                    None => {
                        return Err(MtlxError::UnresolvedReference {
                            target: target.to_owned(),
                            position: child_pos,
                        });
                    }
                }
            }
            "displacementshader" | "volumeshader" => {
                if let Some(target) = child
                    .attribute("nodename")
                    .or_else(|| child.attribute("nodegraph"))
                    .filter(|s| !s.is_empty())
                {
                    if !top_level_names.contains_key(target) {
                        return Err(MtlxError::UnresolvedReference {
                            target: target.to_owned(),
                            position: child_pos,
                        });
                    }
                    return Err(MtlxError::UnsupportedFeature {
                        feature: input_name.to_owned(),
                        detail: format!(
                            "'{input_name}' binding on surfacematerial '{mat_name}' is not supported"
                        ),
                        position: child_pos,
                    });
                }
                if let Some(output) = child.attribute("output").filter(|s| !s.is_empty()) {
                    return Err(MtlxError::UnresolvedReference {
                        target: output.to_owned(),
                        position: child_pos,
                    });
                }
                if child.has_attribute("interfacename") {
                    return Err(MtlxError::UnsupportedFeature {
                        feature: input_name.to_owned(),
                        detail: format!(
                            "'{input_name}' interface binding on surfacematerial '{mat_name}' is not supported"
                        ),
                        position: child_pos,
                    });
                }
                warnings.push(MtlxWarning::new(
                    MtlxWarningKind::IgnoredInput,
                    format!(
                        "ignoring unbound '{input_name}' input on surfacematerial '{mat_name}'"
                    ),
                    Some(child_pos),
                ));
            }
            other => {
                warnings.push(MtlxWarning::new(
                    MtlxWarningKind::IgnoredInput,
                    format!(
                        "ignoring unrecognized input '{other}' on surfacematerial '{mat_name}'"
                    ),
                    Some(child_pos),
                ));
            }
        }
    }

    let shader_name = surface_shader.ok_or_else(|| MtlxError::InvalidStructure {
        message: format!("surfacematerial '{mat_name}' is missing a 'surfaceshader' input"),
        position: Some(node_pos),
    })?;

    Ok((shader_name, warnings))
}

fn check_input_connections(
    doc: &Document<'_>,
    input_node: Node<'_, '_>,
    input_name: &str,
    top_level_names: &HashMap<&str, (&str, SourcePos)>,
) -> Result<(), MtlxError> {
    let pos = pos_of(doc, input_node);

    if let Some(iface) = input_node.attribute("interfacename") {
        return Err(MtlxError::UnsupportedFeature {
            feature: "interfacename".into(),
            detail: format!(
                "interface connection '{iface}' on input '{input_name}' is not supported in the uniform OpenPBR subset"
            ),
            position: pos,
        });
    }

    if let Some(nodegraph) = input_node.attribute("nodegraph") {
        if !top_level_names.contains_key(nodegraph) {
            return Err(MtlxError::UnresolvedReference {
                target: nodegraph.to_owned(),
                position: pos,
            });
        }
        return Err(MtlxError::UnsupportedFeature {
            feature: "nodegraph".into(),
            detail: format!(
                "nodegraph connection '{nodegraph}' on input '{input_name}' is not supported in the uniform OpenPBR subset"
            ),
            position: pos,
        });
    }

    if let Some(nodename) = input_node.attribute("nodename") {
        if !top_level_names.contains_key(nodename) {
            return Err(MtlxError::UnresolvedReference {
                target: nodename.to_owned(),
                position: pos,
            });
        }
        return Err(MtlxError::UnsupportedFeature {
            feature: "nodename".into(),
            detail: format!(
                "node connection '{nodename}' on input '{input_name}' is not supported in the uniform OpenPBR subset"
            ),
            position: pos,
        });
    }

    if let Some(output) = input_node.attribute("output") {
        if !top_level_names.contains_key(output) {
            return Err(MtlxError::UnresolvedReference {
                target: output.to_owned(),
                position: pos,
            });
        }
        return Err(MtlxError::UnsupportedFeature {
            feature: "output".into(),
            detail: format!(
                "output connection '{output}' on input '{input_name}' is not supported in the uniform OpenPBR subset"
            ),
            position: pos,
        });
    }

    Ok(())
}

fn validate_unit_attrs(
    input_name: &str,
    kind: UnitKind,
    unit_attr: Option<&str>,
    unittype_attr: Option<&str>,
    pos: SourcePos,
) -> Result<(), MtlxError> {
    match kind {
        UnitKind::None => {
            if let Some(unit) = unit_attr {
                return Err(MtlxError::UnsupportedUnit {
                    input: input_name.to_owned(),
                    unit: unit.to_owned(),
                    position: pos,
                });
            }
            if let Some(unittype) = unittype_attr {
                return Err(MtlxError::UnsupportedUnit {
                    input: input_name.to_owned(),
                    unit: unittype.to_owned(),
                    position: pos,
                });
            }
        }
        UnitKind::DistanceScene | UnitKind::DistanceMicrometer => {
            if let Some(unittype) = unittype_attr
                && unittype.trim() != "distance"
            {
                return Err(MtlxError::UnsupportedUnit {
                    input: input_name.to_owned(),
                    unit: unittype.to_owned(),
                    position: pos,
                });
            }
        }
        UnitKind::LuminanceNit => {
            if let Some(unittype) = unittype_attr
                && unittype.trim() != "luminance"
            {
                return Err(MtlxError::UnsupportedUnit {
                    input: input_name.to_owned(),
                    unit: unittype.to_owned(),
                    position: pos,
                });
            }
        }
    }
    Ok(())
}

fn convert_float_unit(
    value: f32,
    input_name: &str,
    kind: UnitKind,
    unit_attr: Option<&str>,
    meters_per_scene_unit: f64,
    pos: SourcePos,
) -> Result<f32, MtlxError> {
    match kind {
        UnitKind::None => Ok(value),
        UnitKind::DistanceScene => {
            let unit =
                match unit_attr {
                    Some(raw) => Some(DistanceUnit::parse(raw).ok_or_else(|| {
                        MtlxError::UnsupportedUnit {
                            input: input_name.to_owned(),
                            unit: raw.to_owned(),
                            position: pos,
                        }
                    })?),
                    None => None,
                };
            distance_to_scene_units(value, unit, meters_per_scene_unit).ok_or_else(|| {
                MtlxError::OutOfRange {
                    field: input_name.to_owned(),
                    reason: "distance unit conversion overflowed finite f32 range".into(),
                    position: Some(pos),
                }
            })
        }
        UnitKind::DistanceMicrometer => {
            let unit =
                match unit_attr {
                    Some(raw) => Some(DistanceUnit::parse(raw).ok_or_else(|| {
                        MtlxError::UnsupportedUnit {
                            input: input_name.to_owned(),
                            unit: raw.to_owned(),
                            position: pos,
                        }
                    })?),
                    None => None,
                };
            distance_to_micrometers(value, unit).ok_or_else(|| MtlxError::OutOfRange {
                field: input_name.to_owned(),
                reason: "distance unit conversion overflowed finite f32 range".into(),
                position: Some(pos),
            })
        }
        UnitKind::LuminanceNit => {
            let unit =
                match unit_attr {
                    Some(raw) => Some(LuminanceUnit::parse(raw).ok_or_else(|| {
                        MtlxError::UnsupportedUnit {
                            input: input_name.to_owned(),
                            unit: raw.to_owned(),
                            position: pos,
                        }
                    })?),
                    None => None,
                };
            luminance_to_nits(value, unit).ok_or_else(|| MtlxError::OutOfRange {
                field: input_name.to_owned(),
                reason: "luminance unit conversion overflowed finite f32 range".into(),
                position: Some(pos),
            })
        }
    }
}

fn convert_color(
    rgb: [f32; 3],
    space: ColorSpace,
    input_name: &str,
    pos: SourcePos,
) -> Result<[f32; 3], MtlxError> {
    let converted = to_lin_rec709(rgb, space);
    if converted
        .into_iter()
        .any(|component| !component.is_finite())
    {
        return Err(MtlxError::OutOfRange {
            field: input_name.to_owned(),
            reason: format!("{space} color conversion overflowed finite f32 range"),
            position: Some(pos),
        });
    }
    Ok(converted)
}

fn parse_colorspace(raw: &str, pos: SourcePos) -> Result<ColorSpace, MtlxError> {
    ColorSpace::from_mtlx_name(raw).ok_or_else(|| MtlxError::UnsupportedColorspace {
        colorspace: raw.to_owned(),
        position: pos,
    })
}

fn parse_mtlx_f32(raw: &str, field: &str, pos: SourcePos) -> Result<f32, MtlxError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(MtlxError::InvalidValue {
            field: field.to_owned(),
            value: raw.to_owned(),
            reason: "expected a finite floating-point number".into(),
            position: pos,
        });
    }
    let val_f64: f64 = trimmed.parse().map_err(|_| MtlxError::InvalidValue {
        field: field.to_owned(),
        value: raw.to_owned(),
        reason: "expected a valid floating-point number".into(),
        position: pos,
    })?;
    if !val_f64.is_finite() {
        return Err(MtlxError::InvalidValue {
            field: field.to_owned(),
            value: raw.to_owned(),
            reason: "non-finite floating-point values (NaN/inf) are forbidden".into(),
            position: pos,
        });
    }
    if val_f64 == 0.0 {
        return Ok(0.0);
    }
    if val_f64.is_subnormal() || val_f64.abs() < f64::from(f32::MIN_POSITIVE) {
        return Err(MtlxError::InvalidValue {
            field: field.to_owned(),
            value: raw.to_owned(),
            reason: "subnormal floating-point values are forbidden".into(),
            position: pos,
        });
    }
    let val_f32 = val_f64 as f32;
    if !val_f32.is_finite() {
        return Err(MtlxError::InvalidValue {
            field: field.to_owned(),
            value: raw.to_owned(),
            reason: "floating-point value overflows finite f32 range".into(),
            position: pos,
        });
    }
    if val_f32.is_subnormal() {
        return Err(MtlxError::InvalidValue {
            field: field.to_owned(),
            value: raw.to_owned(),
            reason: "subnormal floating-point values are forbidden".into(),
            position: pos,
        });
    }
    Ok(val_f32)
}

fn parse_mtlx_color3(raw: &str, field: &str, pos: SourcePos) -> Result<[f32; 3], MtlxError> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.len() != 3 {
        return Err(MtlxError::InvalidValue {
            field: field.to_owned(),
            value: raw.to_owned(),
            reason: format!("expected 3 comma-separated floats, found {}", parts.len()),
            position: pos,
        });
    }
    Ok([
        parse_mtlx_f32(parts[0], field, pos)?,
        parse_mtlx_f32(parts[1], field, pos)?,
        parse_mtlx_f32(parts[2], field, pos)?,
    ])
}

fn parse_mtlx_bool(raw: &str, field: &str, pos: SourcePos) -> Result<bool, MtlxError> {
    match raw.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(MtlxError::InvalidValue {
            field: field.to_owned(),
            value: raw.to_owned(),
            reason: "expected MaterialX boolean 'true' or 'false'".into(),
            position: pos,
        }),
    }
}

fn is_supported_version(version: &str) -> bool {
    let trimmed = version.trim();
    if trimmed == "1.39" {
        return true;
    }
    if let Some(patch) = trimmed.strip_prefix("1.39.") {
        return !patch.is_empty() && patch.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

fn register_unique_name<'a>(
    map: &mut HashMap<&'a str, (&'a str, SourcePos)>,
    scope: &str,
    name: &'a str,
    tag: &'a str,
    pos: SourcePos,
) -> Result<(), MtlxError> {
    if let Some(&(_, first_position)) = map.get(name) {
        return Err(MtlxError::DuplicateName {
            scope: scope.to_owned(),
            name: name.to_owned(),
            position: pos,
            first_position,
        });
    }
    map.insert(name, (tag, pos));
    Ok(())
}

fn require_attr<'a>(
    doc: &Document<'a>,
    node: Node<'a, '_>,
    attr: &str,
) -> Result<&'a str, MtlxError> {
    node.attribute(attr)
        .ok_or_else(|| MtlxError::MissingAttribute {
            element: node.tag_name().name().to_owned(),
            attribute: attr.to_owned(),
            position: pos_of(doc, node),
        })
}

fn require_nonempty_attr<'a>(
    doc: &Document<'a>,
    node: Node<'a, '_>,
    attr: &str,
) -> Result<&'a str, MtlxError> {
    let val = require_attr(doc, node, attr)?;
    if val.trim().is_empty() {
        return Err(MtlxError::InvalidValue {
            field: attr.to_owned(),
            value: val.to_owned(),
            reason: "attribute must not be empty".into(),
            position: pos_of(doc, node),
        });
    }
    Ok(val)
}

fn pos_of(doc: &Document<'_>, node: Node<'_, '_>) -> SourcePos {
    doc.text_pos_at(node.range().start).into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parse_openpbr, parse_openpbr_with_options};

    #[test]
    fn surface_material_accepts_only_the_default_shader_output() {
        let source = r#"<materialx version="1.39">
  <open_pbr_surface name="S" type="surfaceshader" />
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="S" output="out" />
  </surfacematerial>
</materialx>"#;
        let material = parse_openpbr_with_options(source, &ParseOptions::default()).unwrap();
        assert_eq!(material.material_name.as_deref(), Some("M"));
        assert_eq!(material.shader_name, "S");
        assert!(material.warnings.is_empty());

        for output in ["missing", ""] {
            let invalid = source.replace("output=\"out\"", &format!("output=\"{output}\""));
            assert!(matches!(
                parse_openpbr(&invalid),
                Err(MtlxError::UnresolvedReference {
                    target,
                    position: SourcePos { line: 4, column: 5 },
                }) if target == output
            ));
        }
    }

    #[test]
    fn emission_conversion_overflow_reports_input_position() {
        for space in ["srgb_texture", "acescg"] {
            let source = format!(
                r#"<materialx version="1.39">
  <open_pbr_surface name="S" type="surfaceshader">
    <input name="emission_color" type="color3" value="3e38, 0, 0" colorspace="{space}" />
  </open_pbr_surface>
</materialx>"#
            );
            assert!(matches!(
                parse_openpbr(&source),
                Err(MtlxError::OutOfRange {
                    field,
                    reason,
                    position: Some(SourcePos { line: 3, column: 5 }),
                }) if field == "emission_color" && reason.contains(space)
            ));
        }
    }
}
