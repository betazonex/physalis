//! Command-line entry point for Physalis.

mod furnace;
mod mtlx;

use std::{
    error::Error,
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::{
    Args, Parser, Subcommand,
    builder::{PossibleValue, PossibleValuesParser, TypedValueParser},
};
use physalis_render::{CompiledScene, ImageDiff, RenderConfig, render, render_pixel_trace};
use physalis_scene::{
    Scene,
    presets::{self, Preset},
};
use serde::Serialize;

type CliResult<T> = Result<T, Box<dyn Error>>;

#[derive(Parser)]
#[command(version, about = "Physalis OpenPBR material lab and CPU path tracer")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Render a native or built-in scene to linear EXR or an sRGB PNG preview.
    Render {
        #[command(flatten)]
        scene: SceneSource,
        #[command(flatten)]
        settings: RenderSettings,
        /// Output path ending in .exr or .png.
        #[arg(short, long)]
        output: PathBuf,
        /// Preview exposure in stops for PNG output.
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        exposure: f32,
    },
    /// Estimate directional albedo under a unit environment.
    Furnace(furnace::Furnace),
    /// Re-trace a pixel and write its sample paths as JSON, including emission and opacity.
    InspectPixel {
        #[command(flatten)]
        scene: SceneSource,
        #[command(flatten)]
        settings: RenderSettings,
        /// Horizontal pixel coordinate counting from the left.
        #[arg(long)]
        x: u32,
        /// Vertical pixel coordinate counting from the top.
        #[arg(long)]
        y: u32,
        /// JSON output path. Defaults to stdout.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Validate, inspect, and convert MaterialX 1.39 OpenPBR material files.
    Mtlx(mtlx::Mtlx),
    /// Compare the linear RGB pixels of two OpenEXR files.
    Diff {
        first: PathBuf,
        second: PathBuf,
        /// Fail if the aggregate root mean square error exceeds this threshold.
        #[arg(long, value_parser = nonnegative)]
        max_rmse: Option<f64>,
        /// Fail if the aggregate mean absolute error exceeds this threshold.
        #[arg(long, value_parser = nonnegative)]
        max_mae: Option<f64>,
        /// Print structured JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args)]
struct SceneSource {
    /// Native .physalis.json scene file or standalone .mtlx material file.
    #[arg(required_unless_present = "builtin", conflicts_with = "builtin")]
    scene: Option<PathBuf>,
    /// Built-in scene.
    #[arg(long, value_parser = preset_parser())]
    builtin: Option<Preset>,
    /// Override a scene material from a .mtlx, standalone JSON, or .physalis.json material file.
    #[arg(long)]
    material: Option<PathBuf>,
    /// Target scene material slot index to override with --material.
    #[arg(long, default_value_t = 0)]
    material_index: usize,
    /// Named material or shader to select when loading a multi-material .mtlx file.
    #[arg(long)]
    mtlx_material: Option<String>,
    /// Physical length of one scene unit in meters when converting MaterialX distance units.
    #[arg(long, default_value_t = 1.0, value_parser = mtlx::positive_finite)]
    meters_per_scene_unit: f64,
}

fn preset_parser() -> impl TypedValueParser<Value = Preset> {
    let names = [
        PossibleValue::new("furnace-diffuse").alias("diffuse"),
        PossibleValue::new("furnace-conductor").alias("conductor"),
        PossibleValue::new("furnace-glass").alias("glass"),
        PossibleValue::new("material-ball"),
        PossibleValue::new("m3-verification"),
    ];
    PossibleValuesParser::new(names).map(|name| match name.as_str() {
        "furnace-diffuse" | "diffuse" => Preset::FurnaceDiffuse,
        "furnace-conductor" | "conductor" => Preset::FurnaceConductor,
        "furnace-glass" | "glass" => Preset::FurnaceGlass,
        "material-ball" => Preset::MaterialBall,
        "m3-verification" => Preset::M3Verification,
        _ => unreachable!("the value parser accepts only known preset names"),
    })
}

impl SceneSource {
    fn compile(self, config: &RenderConfig) -> CliResult<CompiledScene> {
        let aspect = config.width as f32 / config.height as f32;
        let mut scene = if let Some(preset) = self.builtin {
            presets::scene(preset, aspect)?
        } else {
            let path = self
                .scene
                .ok_or("a scene file or built-in scene is required")?;
            if mtlx::is_mtlx_path(&path) {
                if self.material.is_some() {
                    return Err(
                        "cannot specify both a positional .mtlx material and --material".into(),
                    );
                }
                let loaded = mtlx::load_mtlx_material(
                    &path,
                    self.mtlx_material.as_deref(),
                    self.meters_per_scene_unit,
                    "--mtlx-material",
                )?;
                let mut preview = presets::scene(Preset::MaterialBall, aspect)?;
                preview.materials[0] = loaded.params;
                preview
            } else {
                let source = fs::read_to_string(&path)
                    .map_err(|error| format!("cannot read scene {}: {error}", path.display()))?;
                Scene::from_json(&source)
                    .map_err(|error| format!("invalid scene {}: {error}", path.display()))?
            }
        };
        if let Some(material_path) = &self.material {
            let loaded = mtlx::load_material_file(
                material_path,
                self.mtlx_material.as_deref(),
                0,
                self.meters_per_scene_unit,
                "--mtlx-material",
            )?;
            let material_count = scene.materials.len();
            let slot = scene.materials.get_mut(self.material_index).ok_or_else(|| {
                format!(
                    "material index {} is out of bounds for scene with {material_count} material(s)",
                    self.material_index
                )
            })?;
            *slot = loaded;
        }
        Ok(CompiledScene::new(scene)?)
    }
}

#[derive(Args)]
struct RenderSettings {
    /// Raster width in pixels.
    #[arg(long, default_value_t = RenderConfig::default().width, value_parser = clap::value_parser!(u32).range(1..))]
    width: u32,
    /// Raster height in pixels.
    #[arg(long, default_value_t = RenderConfig::default().height, value_parser = clap::value_parser!(u32).range(1..))]
    height: u32,
    /// Primary samples per pixel.
    #[arg(long, default_value_t = RenderConfig::default().spp, value_parser = clap::value_parser!(u32).range(1..))]
    spp: u32,
    /// Maximum number of surface scattering events.
    #[arg(long, default_value_t = RenderConfig::default().max_bounces)]
    max_bounces: u32,
    /// Enable Dwivedi guiding for solid subsurface random walks.
    #[arg(long)]
    sss_guiding: bool,
    /// Sampling seed.
    #[arg(long, default_value_t = RenderConfig::default().seed)]
    seed: u64,
    /// Disable next-event estimation for area lights and the environment. Point and directional lights are still sampled.
    #[arg(long)]
    no_nee: bool,
    /// Use light-only direct estimation when next-event estimation is enabled.
    #[arg(long)]
    no_mis: bool,
}

impl From<RenderSettings> for RenderConfig {
    fn from(args: RenderSettings) -> Self {
        Self {
            width: args.width,
            height: args.height,
            spp: args.spp,
            max_bounces: args.max_bounces,
            enable_sss_guiding: args.sss_guiding,
            seed: args.seed,
            enable_nee: !args.no_nee,
            enable_mis: !args.no_mis,
            ..Self::default()
        }
    }
}

fn nonnegative(value: &str) -> Result<f64, &'static str> {
    match value.parse::<f64>() {
        Ok(value) if value.is_finite() && value >= 0.0 => Ok(value),
        _ => Err("expected a finite, nonnegative number"),
    }
}

fn main() -> ExitCode {
    match run(Cli::parse().command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(command: Command) -> CliResult<()> {
    match command {
        Command::Render {
            scene,
            settings,
            output,
            exposure,
        } => {
            let extension = output
                .extension()
                .and_then(|ext| ext.to_str())
                .unwrap_or_default();
            let png = extension.eq_ignore_ascii_case("png");
            if !png && !extension.eq_ignore_ascii_case("exr") {
                return Err("output filename must end in .exr or .png".into());
            }
            if png && !exposure.is_finite() {
                return Err("preview exposure must be finite".into());
            }
            let config = settings.into();
            let frame = render(&scene.compile(&config)?, &config)?;
            if png {
                frame.write_png(output, exposure)?;
            } else {
                frame.write_exr(output)?;
            }
        }
        Command::Furnace(args) => args.run()?,
        Command::Mtlx(args) => args.run()?,
        Command::InspectPixel {
            scene,
            settings,
            x,
            y,
            output,
        } => {
            let config = settings.into();
            let trace = render_pixel_trace(&scene.compile(&config)?, x, y, &config)?;
            write_json(output.as_deref(), &trace)?;
        }
        Command::Diff {
            first,
            second,
            max_rmse,
            max_mae,
            json,
        } => {
            let diff = ImageDiff::compare_exr(first, second)?;
            if json {
                write_json(None, &diff)?;
            } else {
                println!(
                    "RMSE {:.9}  MAE {:.9}  Max absolute error {:.9}",
                    diff.rmse, diff.mae, diff.max_abs_error
                );
            }
            if max_rmse.is_some_and(|limit| diff.rmse > limit)
                || max_mae.is_some_and(|limit| diff.mae > limit)
            {
                return Err("image difference exceeded a requested threshold".into());
            }
        }
    }
    Ok(())
}

fn write_json(path: Option<&Path>, value: &impl Serialize) -> CliResult<()> {
    match path {
        Some(path) => write_json_to(BufWriter::new(File::create(path)?), value),
        None => write_json_to(io::stdout().lock(), value),
    }
}

fn write_json_to(mut writer: impl Write, value: &impl Serialize) -> CliResult<()> {
    serde_json::to_writer_pretty(&mut writer, value)?;
    writeln!(writer)?;
    writer.flush()?;
    Ok(())
}
