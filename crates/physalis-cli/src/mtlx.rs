//! MaterialX CLI subcommands (`validate`, `inspect`, `convert`) and shared material loaders.

use std::{
    fs::{self, File},
    io::{BufWriter, Read},
    path::{Path, PathBuf},
};

use clap::{Args, Subcommand};
use physalis_bsdf::OpenPbrParams;
use physalis_mtlx::{
    ExportOptions, MAX_DOCUMENT_BYTES, MaterialSelection, MtlxError, MtlxMaterial, ParseOptions,
    export_openpbr_with_options, parse_document, parse_openpbr_with_options,
};
use physalis_scene::Scene;
use serde_json::{Value, json};

use crate::{CliResult, write_json, write_json_to};

#[derive(Args)]
pub(crate) struct Mtlx {
    #[command(subcommand)]
    command: MtlxCommand,
}

#[derive(Subcommand)]
enum MtlxCommand {
    /// Parse and validate a MaterialX 1.39 OpenPBR document.
    Validate {
        /// Path to the .mtlx file.
        input: PathBuf,
        /// Verify that a specific material or shader name exists.
        #[arg(long)]
        material: Option<String>,
        /// Physical length of one scene unit in meters when converting distance units.
        #[arg(long, default_value_t = 1.0, value_parser = positive_finite)]
        meters_per_scene_unit: f64,
        /// Print structured JSON.
        #[arg(long)]
        json: bool,
    },
    /// Inspect parsed MaterialX metadata, OpenPBR parameters, and warnings.
    Inspect {
        /// Path to the .mtlx file.
        input: PathBuf,
        /// Select a single material or shader by name instead of inspecting all materials.
        #[arg(long)]
        material: Option<String>,
        /// Physical length of one scene unit in meters when converting distance units.
        #[arg(long, default_value_t = 1.0, value_parser = positive_finite)]
        meters_per_scene_unit: f64,
        /// Print structured JSON.
        #[arg(long)]
        json: bool,
    },
    /// Convert bidirectionally between .mtlx and JSON/.physalis.json material files.
    Convert {
        /// Input .mtlx, standalone OpenPBR .json, or .physalis.json file.
        input: PathBuf,
        /// Output .mtlx, standalone OpenPBR .json, or .physalis.json file.
        #[arg(short, long)]
        output: PathBuf,
        /// Named material or shader to select when converting from a multi-material .mtlx file.
        #[arg(long)]
        material: Option<String>,
        /// Material index to select when converting from a .physalis.json scene file.
        #[arg(long, default_value_t = 0)]
        material_index: usize,
        /// Physical length of one scene unit in meters when converting distance units.
        #[arg(long, default_value_t = 1.0, value_parser = positive_finite)]
        meters_per_scene_unit: f64,
        /// Override the exported `<surfacematerial>` name when writing .mtlx.
        #[arg(long)]
        material_name: Option<String>,
        /// Override exported <open_pbr_surface> name when writing .mtlx.
        #[arg(long)]
        shader_name: Option<String>,
        /// Omit inputs matching OpenPBR 1.1.1 defaults when writing .mtlx.
        #[arg(long)]
        omit_defaults: bool,
    },
}

pub(crate) fn positive_finite(value: &str) -> Result<f64, &'static str> {
    match value.parse::<f64>() {
        Ok(value) if value.is_finite() && !value.is_subnormal() && value > 0.0 => Ok(value),
        _ => Err("expected a finite, positive number"),
    }
}

pub(crate) fn is_mtlx_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mtlx"))
}

pub(crate) fn is_json_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
}

pub(crate) fn is_physalis_scene_json(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.to_ascii_lowercase().ends_with(".physalis.json"))
}

pub(crate) fn read_mtlx_file(path: &Path) -> CliResult<String> {
    File::open(path)
        .map_err(Into::into)
        .and_then(read_mtlx)
        .map_err(|error| format!("cannot read MaterialX file {}: {error}", path.display()).into())
}

fn read_mtlx(reader: impl Read) -> CliResult<String> {
    let mut bytes = Vec::new();
    reader
        .take(MAX_DOCUMENT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    let size = bytes.len();
    if size > MAX_DOCUMENT_BYTES {
        return Err(MtlxError::DocumentTooLarge {
            size,
            limit: MAX_DOCUMENT_BYTES,
        }
        .into());
    }
    Ok(String::from_utf8(bytes)?)
}

pub(crate) fn load_mtlx_material(
    path: &Path,
    material_name: Option<&str>,
    meters_per_scene_unit: f64,
    selection_flag: &str,
) -> CliResult<MtlxMaterial> {
    let source = read_mtlx_file(path)?;
    let options = ParseOptions {
        meters_per_scene_unit,
        selection: match material_name {
            Some(name) => MaterialSelection::Named(name.to_owned()),
            None => MaterialSelection::Single,
        },
        ..ParseOptions::default()
    };
    let material = parse_openpbr_with_options(&source, &options).map_err(|error| {
        let message = format!("invalid MaterialX {}: {error}", path.display());
        if matches!(error, MtlxError::AmbiguousMaterial { .. }) {
            format!("{message}. Use {selection_flag} to select a material")
        } else {
            message
        }
    })?;
    for warning in &material.warnings {
        eprintln!("warning ({}): {warning}", path.display());
    }
    Ok(material)
}

/// Loads a single OpenPBR material from a `.mtlx`, standalone `.json`, or `.physalis.json` file.
pub(crate) fn load_material_file(
    path: &Path,
    mtlx_material: Option<&str>,
    material_index: usize,
    meters_per_scene_unit: f64,
    selection_flag: &str,
) -> CliResult<OpenPbrParams> {
    if is_mtlx_path(path) {
        return Ok(
            load_mtlx_material(path, mtlx_material, meters_per_scene_unit, selection_flag)?.params,
        );
    }
    if mtlx_material.is_some() {
        return Err(format!("{selection_flag} can only be used with .mtlx files").into());
    }
    let source = fs::read_to_string(path)
        .map_err(|error| format!("cannot read material {}: {error}", path.display()))?;
    let value: Value = serde_json::from_str(&source)
        .map_err(|error| format!("invalid JSON material {}: {error}", path.display()))?;
    if value
        .as_object()
        .is_some_and(|obj| obj.get("materials").is_some_and(Value::is_array))
    {
        let scene = Scene::from_json(&source)
            .map_err(|error| format!("invalid scene {}: {error}", path.display()))?;
        let material = scene.materials.get(material_index).ok_or_else(|| {
            format!(
                "material index {material_index} is out of bounds for {} (contains {} material(s))",
                path.display(),
                scene.materials.len()
            )
        })?;
        Ok(material.clone())
    } else {
        if material_index != 0 {
            return Err(format!(
                "material index {material_index} is out of bounds for standalone material {}",
                path.display()
            )
            .into());
        }
        serde_json::from_value(value)
            .map_err(|error| format!("invalid OpenPBR material {}: {error}", path.display()).into())
    }
}

impl Mtlx {
    pub(crate) fn run(self) -> CliResult<()> {
        match self.command {
            MtlxCommand::Validate {
                input,
                material,
                meters_per_scene_unit,
                json,
            } => run_validate(&input, material.as_deref(), meters_per_scene_unit, json),
            MtlxCommand::Inspect {
                input,
                material,
                meters_per_scene_unit,
                json,
            } => run_inspect(&input, material.as_deref(), meters_per_scene_unit, json),
            MtlxCommand::Convert {
                input,
                output,
                material,
                material_index,
                meters_per_scene_unit,
                material_name,
                shader_name,
                omit_defaults,
            } => run_convert(
                &input,
                &output,
                material.as_deref(),
                material_index,
                meters_per_scene_unit,
                material_name,
                shader_name,
                omit_defaults,
            ),
        }
    }
}

fn run_validate(
    input: &Path,
    material: Option<&str>,
    meters_per_scene_unit: f64,
    as_json: bool,
) -> CliResult<()> {
    let source = match read_mtlx_file(input) {
        Ok(source) => source,
        Err(error) => {
            if as_json {
                write_json(
                    None,
                    &json!({
                        "valid": false,
                        "error": error.to_string(),
                        "position": Value::Null,
                    }),
                )?;
            }
            return Err(error);
        }
    };
    let options = ParseOptions {
        meters_per_scene_unit,
        ..ParseOptions::default()
    };
    let parsed = parse_document(&source, &options).and_then(|doc| {
        if let Some(name) = material {
            doc.select_material(&MaterialSelection::Named(name.to_owned()))?;
        }
        Ok(doc)
    });

    match parsed {
        Ok(doc) => {
            let mut all_warnings = doc.warnings.clone();
            for mat in &doc.materials {
                all_warnings.extend(mat.warnings.iter().cloned());
            }
            if as_json {
                write_json(
                    None,
                    &json!({
                        "valid": true,
                        "version": doc.version,
                        "colorspace": doc.colorspace.as_mtlx_name(),
                        "materials": doc.material_names(),
                        "warnings": all_warnings,
                    }),
                )?;
            } else {
                println!(
                    "Valid MaterialX {} document ({} material(s), colorspace {})",
                    doc.version,
                    doc.materials.len(),
                    doc.colorspace
                );
                for warning in &all_warnings {
                    eprintln!("warning: {warning}");
                }
            }
            Ok(())
        }
        Err(error) => {
            if as_json {
                write_json(
                    None,
                    &json!({
                        "valid": false,
                        "error": error.to_string(),
                        "position": error.position(),
                    }),
                )?;
            }
            Err(error.into())
        }
    }
}

fn run_inspect(
    input: &Path,
    material: Option<&str>,
    meters_per_scene_unit: f64,
    as_json: bool,
) -> CliResult<()> {
    let source = read_mtlx_file(input)?;
    let options = ParseOptions {
        meters_per_scene_unit,
        ..ParseOptions::default()
    };
    let doc = parse_document(&source, &options)
        .map_err(|error| format!("invalid MaterialX {}: {error}", input.display()))?;

    let selected: Vec<&MtlxMaterial> = if let Some(name) = material {
        vec![doc.select_material(&MaterialSelection::Named(name.to_owned()))?]
    } else {
        doc.materials.iter().collect()
    };

    if as_json {
        write_json(
            None,
            &json!({
                "version": doc.version,
                "colorspace": doc.colorspace.as_mtlx_name(),
                "warnings": doc.warnings,
                "materials": selected,
            }),
        )?;
    } else {
        println!("MaterialX version: {}", doc.version);
        println!("Document colorspace: {}", doc.colorspace);
        for warning in &doc.warnings {
            println!("Document warning: {warning}");
        }
        for mat in selected {
            println!();
            match &mat.material_name {
                Some(name) => println!("Material: {name} (shader: {})", mat.shader_name),
                None => println!("Shader: {} (standalone)", mat.shader_name),
            }
            for warning in &mat.warnings {
                println!("  warning: {warning}");
            }
            print_openpbr_params(&mat.params);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_convert(
    input: &Path,
    output: &Path,
    material: Option<&str>,
    material_index: usize,
    meters_per_scene_unit: f64,
    material_name: Option<String>,
    shader_name: Option<String>,
    omit_defaults: bool,
) -> CliResult<()> {
    let input_is_mtlx = is_mtlx_path(input);
    let input_is_json = is_json_path(input);
    let output_is_mtlx = is_mtlx_path(output);
    let output_is_json = is_json_path(output);

    if !input_is_mtlx && !input_is_json {
        return Err(format!(
            "unsupported input format for {} (expected .mtlx or .json)",
            input.display()
        )
        .into());
    }
    if !output_is_mtlx && !output_is_json {
        return Err(format!(
            "unsupported output format for {} (expected .mtlx or .json)",
            output.display()
        )
        .into());
    }

    let (params, inferred_mat_name, inferred_shader_name) = if input_is_mtlx {
        let loaded = load_mtlx_material(input, material, meters_per_scene_unit, "--material")?;
        (
            loaded.params,
            loaded.material_name,
            Some(loaded.shader_name),
        )
    } else {
        let params = load_material_file(
            input,
            material,
            material_index,
            meters_per_scene_unit,
            "--material",
        )?;
        (params, None, None)
    };

    if output_is_mtlx {
        let defaults = ExportOptions::default();
        let resolved_mat = material_name
            .or(inferred_mat_name)
            .unwrap_or(defaults.material_name);
        let resolved_shader = shader_name
            .or(inferred_shader_name.filter(|s| s != &resolved_mat))
            .unwrap_or_else(|| format!("SR_{resolved_mat}"));
        let options = ExportOptions {
            material_name: resolved_mat,
            shader_name: resolved_shader,
            meters_per_scene_unit,
            omit_defaults,
        };
        let xml = export_openpbr_with_options(&params, &options)?;
        fs::write(output, xml)
            .map_err(|error| format!("cannot write {}: {error}", output.display()))?;
    } else if is_physalis_scene_json(output) {
        let payload = json!({ "materials": [params] });
        write_json_to(BufWriter::new(File::create(output)?), &payload)?;
    } else {
        write_json_to(BufWriter::new(File::create(output)?), &params)?;
    }

    Ok(())
}

fn print_openpbr_params(p: &OpenPbrParams) {
    println!("  base_weight: {}", p.base_weight);
    println!("  base_color: {:?}", p.base_color);
    println!("  base_diffuse_roughness: {}", p.base_diffuse_roughness);
    println!("  base_metalness: {}", p.base_metalness);
    println!("  specular_weight: {}", p.specular_weight);
    println!("  specular_color: {:?}", p.specular_color);
    println!("  specular_roughness: {}", p.specular_roughness);
    println!(
        "  specular_roughness_anisotropy: {}",
        p.specular_roughness_anisotropy
    );
    println!("  specular_ior: {}", p.specular_ior);
    println!("  transmission_weight: {}", p.transmission_weight);
    println!("  transmission_color: {:?}", p.transmission_color);
    println!("  transmission_depth: {}", p.transmission_depth);
    println!("  transmission_scatter: {:?}", p.transmission_scatter);
    println!(
        "  transmission_scatter_anisotropy: {}",
        p.transmission_scatter_anisotropy
    );
    println!(
        "  transmission_dispersion_scale: {}",
        p.transmission_dispersion_scale
    );
    println!(
        "  transmission_dispersion_abbe_number: {}",
        p.transmission_dispersion_abbe_number
    );
    println!("  subsurface_weight: {}", p.subsurface_weight);
    println!("  subsurface_color: {:?}", p.subsurface_color);
    println!("  subsurface_radius: {}", p.subsurface_radius);
    println!("  subsurface_radius_scale: {:?}", p.subsurface_radius_scale);
    println!(
        "  subsurface_scatter_anisotropy: {}",
        p.subsurface_scatter_anisotropy
    );
    println!("  coat_weight: {}", p.coat_weight);
    println!("  coat_color: {:?}", p.coat_color);
    println!("  coat_roughness: {}", p.coat_roughness);
    println!(
        "  coat_roughness_anisotropy: {}",
        p.coat_roughness_anisotropy
    );
    println!("  coat_ior: {}", p.coat_ior);
    println!("  coat_darkening: {}", p.coat_darkening);
    println!("  fuzz_weight: {}", p.fuzz_weight);
    println!("  fuzz_color: {:?}", p.fuzz_color);
    println!("  fuzz_roughness: {}", p.fuzz_roughness);
    println!("  thin_film_weight: {}", p.thin_film_weight);
    println!("  thin_film_thickness: {} um", p.thin_film_thickness);
    println!("  thin_film_ior: {}", p.thin_film_ior);
    println!("  emission_luminance: {} nit", p.emission_luminance);
    println!("  emission_color: {:?}", p.emission_color);
    println!("  geometry_opacity: {}", p.geometry_opacity);
    println!("  geometry_thin_walled: {}", p.geometry_thin_walled);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn materialx_stream_accepts_the_exact_limit_and_stops_at_the_next_byte() {
        let exact = std::io::repeat(b' ').take(MAX_DOCUMENT_BYTES as u64);
        assert_eq!(read_mtlx(exact).unwrap().len(), MAX_DOCUMENT_BYTES);

        let oversized = std::io::repeat(0xff).take(MAX_DOCUMENT_BYTES as u64 + 2);
        let error = read_mtlx(oversized).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<MtlxError>(),
            Some(MtlxError::DocumentTooLarge { size, limit: MAX_DOCUMENT_BYTES })
                if *size == MAX_DOCUMENT_BYTES + 1
        ));
    }

    #[test]
    fn materialx_stream_rejects_invalid_utf8() {
        let error = read_mtlx(&[0xff][..]).unwrap_err();
        assert!(error.downcast_ref::<std::string::FromUtf8Error>().is_some());
    }
}
